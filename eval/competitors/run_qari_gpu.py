"""Exact BF16 GPU benchmark runner for Qari-OCR-0.4.0-VL-4B-Instruct.

Strictly follows eval/competitors.lock.json ("qari-0.4.0") and gpu_weights_sha256.json:
  - Enforces ``HF_HUB_OFFLINE=1`` by default so cached Hub kernels & snapshots cannot drift.
  - Uses canonical ``eval.run_waraqa.iter_locked_samples`` (upfront full digest verification).
  - Verifies exact base + LoRA safetensors byte sizes AND SHA-256 digests against manifest.
  - Processor loaded from pinned adapter repo per Qari's official model card.
  - Exact ``torch.bfloat16``, strict GPU-only placement ``device_map={"": 0}`` (0 CPU offload).
  - Logs & freezes ``kernels``/``triton``/``torch``/``transformers``/``peft``/``cuda``/``gpu_name``
    and resolved ``hf_cache/hub/kernels--*/refs/*`` commits in ``immutable_keys``.
  - Wraps model load, warmup, and generation in a unified CUDA/Triton/driver hardware-error
    handler that aborts cleanly (``status="aborted_oom"`` / ``"aborted_cuda_error"``) without
    writing any scored OCR error row.
  - Validates full ID coverage and 0 errors across EVERY dataset in ``requested_datasets``
    before setting ``status="complete"``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import huggingface_hub
import peft
import torch
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

TOOLS_DIR = Path(os.environ["WARAQA_EVAL_ROOT"]) / "tools"
WARAQA_REPO = Path(os.environ.get("WARAQA_EVAL_ROOT", "/nonexistent")) / "waraqa"
WEIGHTS_MANIFEST_PATH = TOOLS_DIR / "gpu_weights_sha256.json"
for p in (str(WARAQA_REPO), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.run_waraqa import (  # noqa: E402
    atomic_write_json,
    expand_dataset_names,
    iter_jsonl_strict,
    iter_locked_samples,
    load_lock,
    sha256_file,
)
from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402
from run_nuqta_gpu import (  # noqa: E402
    UPSTREAM_NUQTA_COMMIT,
    _canonical_json_sha256,
    _git_info,
    _is_cuda_hardware_error,
    _nuqta_upstream_hashes,
    _optional_pkg_version,
    _record_abort,
    _scan_resolved_hub_kernels,
    _verify_all_target_datasets_upfront,
    audit_requested_datasets_completion,
    recover_done_ids_checked,
    validate_or_init_run_config,
)


def _verify_qari_weights(
    base_repo: str,
    base_rev: str,
    adapter_repo: str,
    adapter_rev: str,
    expected: dict[str, int],
    manifest_path: Path = WEIGHTS_MANIFEST_PATH,
    *,
    local_files_only: bool = True,
) -> tuple[dict[str, dict[str, Any]], str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing pinned weight SHA-256 manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned_files = manifest["qari-0.4.0"]["files"]

    base_dir = Path(
        snapshot_download(
            base_repo,
            revision=base_rev,
            allow_patterns=["*.safetensors"],
            local_files_only=local_files_only,
        )
    )
    base_files = sorted(base_dir.glob("*.safetensors"))
    if not base_files:
        raise FileNotFoundError(f"no safetensors found in {base_dir}")
    verified: dict[str, dict[str, Any]] = {}
    base_total = 0
    for bf in base_files:
        key = f"base/{bf.name}"
        if key not in pinned_files:
            raise RuntimeError(f"{manifest_path}: unexpected base safetensors file {key!r}")
        sz = bf.stat().st_size
        if sz != int(pinned_files[key]["size_bytes"]):
            raise RuntimeError(f"size mismatch for {key}: {sz} != {pinned_files[key]['size_bytes']}")
        actual_sha = sha256_file(bf).lower()
        exp_sha = str(pinned_files[key]["sha256"]).strip().lower()
        if actual_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {key}: {actual_sha} != {exp_sha}")
        base_total += sz
        verified[key] = {"size_bytes": sz, "sha256": actual_sha}
    if base_total != int(expected["base_safetensors_total"]):
        raise RuntimeError(f"base safetensors total mismatch: {base_total} != {expected['base_safetensors_total']}")

    adapter_file = Path(
        hf_hub_download(adapter_repo, "adapter_model.safetensors", revision=adapter_rev, local_files_only=local_files_only)
    )
    akey = "adapter/adapter_model.safetensors"
    adapter_sz = adapter_file.stat().st_size
    if adapter_sz != int(expected["adapter_model.safetensors"]):
        raise RuntimeError(f"adapter_model.safetensors size mismatch: {adapter_sz} != {expected['adapter_model.safetensors']}")
    adapter_sha = sha256_file(adapter_file).lower()
    exp_adapter_sha = str(pinned_files[akey]["sha256"]).strip().lower()
    if adapter_sha != exp_adapter_sha:
        raise RuntimeError(f"SHA-256 mismatch for {akey}: {adapter_sha} != {exp_adapter_sha}")
    verified[akey] = {"size_bytes": adapter_sz, "sha256": adapter_sha}
    if set(verified) != set(pinned_files):
        raise RuntimeError(f"verified Qari files {sorted(verified)} != manifest {sorted(pinned_files)}")
    return verified, manifest_sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Optional per-dataset limit (smoke only; never status=complete)")
    ap.add_argument("--weights-manifest", type=Path, default=WEIGHTS_MANIFEST_PATH)
    ap.add_argument("--allow-online", action="store_true", help="Disable strict HF_HUB_OFFLINE=1 guard (not for Step 3 runs)")
    ap.add_argument("--simulate-oom-after", type=int, default=None, help="Smoke-test hook: trigger synthetic CUDA OOM after N items (0 = during load)")
    ap.add_argument("--simulate-cuda-driver-error", action="store_true", help="Smoke-test hook: inject synthetic CUDA driver illegal memory access")
    args = ap.parse_args()

    hf_offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    if not hf_offline and not args.allow_online:
        raise RuntimeError(
            "refusing to run without HF_HUB_OFFLINE=1 (prevents moving Hub kernel branches from drifting mid-run)"
        )

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock_path = WARAQA_REPO / "eval" / "competitors.lock.json"
    lock = load_lock(lock_path)
    comp_lock = json.loads(comp_lock_path.read_text(encoding="utf-8"))
    comp = comp_lock["competitors"]["qari-0.4.0"]
    lock_sha = sha256_file(lock_path)
    comp_lock_sha = sha256_file(comp_lock_path)
    runner_path = Path(__file__).resolve()
    runner_sha = sha256_file(runner_path)
    helper_runner_sha = sha256_file(TOOLS_DIR / "run_nuqta_gpu.py")
    upstream_hashes = _nuqta_upstream_hashes()
    datasets = expand_dataset_names(args.sets, lock)

    # 1. Verify EVERY target dataset's canonical locked digests BEFORE GPU load.
    print(f"[qari-0.4.0] verifying canonical locked digests for {len(datasets)} datasets...", flush=True)
    _verify_all_target_datasets_upfront(datasets, lock)

    base_repo = comp["base_hf_repo"]
    base_rev = comp["base_commit_sha"]
    adapter_repo = comp["adapter_hf_repo"]
    adapter_rev = comp["adapter_commit_sha"]
    prompt = comp["prompt"]
    max_new_tokens = int(comp["decoding"]["max_tokens"])

    # 2. Verify pinned base + LoRA safetensors sizes AND SHA-256 digests against manifest.
    weights_verified, weights_manifest_sha = _verify_qari_weights(
        base_repo,
        base_rev,
        adapter_repo,
        adapter_rev,
        comp["weight_files"],
        manifest_path=args.weights_manifest,
        local_files_only=hf_offline,
    )
    if sum(v["size_bytes"] for v in weights_verified.values()) != int(comp["total_model_bytes"]):
        raise RuntimeError("total verified weight bytes != competitors.lock.json total_model_bytes")

    # 3. Initialize CUDA device and build/validate immutable config BEFORE model load.
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    decoding_cfg = {
        "prompt": prompt,
        "temperature": 0.0,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "max_new_tokens": max_new_tokens,
        "clean_up_tokenization_spaces": False,
        "loop_killer": False,
        "max_image_pixels": 2400000,
    }
    decoding_sha = _canonical_json_sha256(decoding_cfg)
    git_sha, git_dirty = _git_info(WARAQA_REPO)
    kernels_ver = _optional_pkg_version("kernels")
    triton_ver = _optional_pkg_version("triton")
    use_hub_kernels = os.environ.get("USE_HUB_KERNELS", "1" if kernels_ver else "0")
    hub_kernels_resolved = _scan_resolved_hub_kernels()
    gpu_name = torch.cuda.get_device_name(0)

    args.out.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out / "run_config.json"
    is_partial_limit = args.limit is not None
    session_start = datetime.now(timezone.utc).isoformat()

    base_cfg: dict[str, Any] = {
        "provenance_kind": "fresh_run",
        "model_family": "qari",
        "competitor_key": "qari-0.4.0",
        "variant": "native_cap_2.4mp",
        "status": "in_progress",
        "diagnostic_override": bool(is_partial_limit),
        "partial_limit": args.limit,
        "base_hf_repo": base_repo,
        "base_commit_sha": base_rev,
        "adapter_hf_repo": adapter_repo,
        "adapter_commit_sha": adapter_rev,
        "processor_hf_repo": adapter_repo,
        "processor_commit_sha": adapter_rev,
        "total_model_bytes": int(comp["total_model_bytes"]),
        "weights_manifest_sha256": weights_manifest_sha,
        "weight_files_verified": weights_verified,
        "backend": "transformers+peft",
        "exact_bf16_gpu_only": True,
        "hf_hub_offline": hf_offline,
        "use_hub_kernels": use_hub_kernels,
        "kernels_version": kernels_ver,
        "triton_version": triton_ver,
        "hub_kernels_resolved": hub_kernels_resolved,
        "gpu_name": gpu_name,
        "gpu_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "python_version": platform.python_version(),
        "runner_file": runner_path.name,
        "runner_sha256": runner_sha,
        "helper_runner_sha256": helper_runner_sha,
        "nuqta_upstream_commit": UPSTREAM_NUQTA_COMMIT,
        "nuqta_upstream_sha256": upstream_hashes,
        "prompt": prompt,
        "max_image_pixels": 2400000,
        "decoding": decoding_cfg,
        "decoding_sha256": decoding_sha,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "lock_sha256": lock_sha,
        "competitors_lock_sha256": comp_lock_sha,
        "requested_datasets": datasets,
        "started_utc": session_start,
        "sessions": [],
    }
    immutable_keys = (
        "competitor_key",
        "base_hf_repo",
        "base_commit_sha",
        "adapter_hf_repo",
        "adapter_commit_sha",
        "processor_hf_repo",
        "processor_commit_sha",
        "variant",
        "decoding_sha256",
        "lock_sha256",
        "competitors_lock_sha256",
        "weights_manifest_sha256",
        "weight_files_verified",
        "runner_sha256",
        "helper_runner_sha256",
        "nuqta_upstream_sha256",
        "git_sha",
        "partial_limit",
        "gpu_name",
        "torch_version",
        "cuda_version",
        "transformers_version",
        "peft_version",
        "huggingface_hub_version",
        "kernels_version",
        "triton_version",
        "use_hub_kernels",
        "hf_hub_offline",
        "hub_kernels_resolved",
    )
    cfg = validate_or_init_run_config(cfg_path, base_cfg, immutable_keys)

    row_bindings = {
        "competitor_key": "qari-0.4.0",
        "model_commit_sha": adapter_rev,
        "base_commit_sha": base_rev,
        "variant": "native_cap_2.4mp",
        "decoding_sha256": decoding_sha,
        "runner_sha256": runner_sha,
        "git_sha": git_sha,
    }

    session_rec: dict[str, Any] = {
        "started_utc": session_start,
        "gpu_name": gpu_name,
        "items_written": 0,
        "truncated_tails_repaired": 0,
        "outcome": "in_progress",
    }
    cfg["sessions"].append(session_rec)
    atomic_write_json(cfg_path, cfg)

    total_written_session = 0
    try:
        if args.simulate_oom_after == 0:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA out of memory during model load")

        t_load0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(adapter_repo, revision=adapter_rev, local_files_only=hf_offline)
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_repo,
            revision=base_rev,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=hf_offline,
        )
        model = PeftModel.from_pretrained(
            base_model,
            adapter_repo,
            revision=adapter_rev,
            torch_dtype=torch.bfloat16,
            local_files_only=hf_offline,
        )
        model = model.to(device="cuda:0", dtype=torch.bfloat16)
        model.eval()
        torch.cuda.synchronize(0)
        load_s = time.perf_counter() - t_load0

        dtypes: dict[str, int] = {}
        devices: dict[str, int] = {}
        for p in model.parameters():
            dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
            devices[str(p.device)] = devices.get(str(p.device), 0) + p.numel()
        cpu_params = sum(v for k, v in devices.items() if not k.startswith("cuda"))
        non_bf16_params = sum(v for k, v in dtypes.items() if k != "torch.bfloat16")
        if cpu_params > 0 or non_bf16_params > 0:
            raise RuntimeError(f"violated exact BF16 GPU-only invariant: cpu={cpu_params}, non_bf16={non_bf16_params}")

        cfg["cpu_offload_params"] = cpu_params
        cfg["non_bf16_params"] = non_bf16_params
        cfg["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
        cfg["load_s"] = round(load_s, 3)
        cfg["load_alloc_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        atomic_write_json(cfg_path, cfg)

        # 1-image synthetic warmup before per-sample timing.
        warm_im = Image.new("RGB", (256, 64), (255, 255, 255))
        warm_msgs = [{"role": "user", "content": [{"type": "image", "image": warm_im}, {"type": "text", "text": prompt}]}]
        warm_in = processor.apply_chat_template(
            warm_msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to("cuda:0")
        with torch.inference_mode():
            _ = model.generate(**warm_in, max_new_tokens=8, do_sample=False, repetition_penalty=1.0, no_repeat_ngram_size=0)
        del warm_in
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()

        for ds_name in datasets:
            out_path = args.out / f"{ds_name}.jsonl"
            spec = lock["datasets"][ds_name]
            done_ids, trunc = recover_done_ids_checked(
                out_path,
                dataset_name=ds_name,
                expected_commit_sha=spec["commit_sha"],
                expected_bindings=row_bindings,
            )
            session_rec["truncated_tails_repaired"] += trunc

            target = min(int(spec["row_count"]), args.limit) if args.limit is not None else int(spec["row_count"])
            print(
                f"[qari-0.4.0] [{ds_name}] {len(done_ids)} done, "
                f"{max(0, target - len(done_ids))} to run (limit={args.limit})",
                flush=True,
            )
            t_ds0 = time.perf_counter()
            n_run = 0
            with out_path.open("a", encoding="utf-8") as out_fh:
                for sample in iter_locked_samples(
                    ds_name,
                    lock,
                    verify_digests=(args.limit is None),
                    limit=args.limit,
                ):
                    if sample.id in done_ids:
                        continue
                    if args.simulate_cuda_driver_error:
                        raise RuntimeError("CUDA driver error: an illegal memory access was encountered")
                    if args.simulate_oom_after is not None and total_written_session >= args.simulate_oom_after:
                        raise torch.cuda.OutOfMemoryError("Simulated CUDA out of memory for hardware-gate smoke test")

                    t0 = time.perf_counter()
                    err_msg = None
                    hyp = ""
                    orig_w = orig_h = prep_w = prep_h = 0
                    in_len = out_len = 0
                    hit_max = False
                    try:
                        im = nuqta_prep.load_image(sample.image_bytes)
                        orig_w, orig_h = im.size
                        prep_im = nuqta_prep.plain(im)
                        prep_w, prep_h = prep_im.size
                        msgs = [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": prep_im},
                                    {"type": "text", "text": prompt},
                                ],
                            }
                        ]
                        inputs = processor.apply_chat_template(
                            msgs,
                            add_generation_prompt=True,
                            tokenize=True,
                            return_dict=True,
                            return_tensors="pt",
                        ).to("cuda:0")
                        in_len = int(inputs["input_ids"].shape[1])
                        with torch.inference_mode():
                            out_ids = model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                repetition_penalty=1.0,
                                no_repeat_ngram_size=0,
                            )
                        torch.cuda.synchronize(0)
                        gen_tokens = out_ids[0, in_len:]
                        out_len = int(gen_tokens.shape[0])
                        hit_max = out_len >= max_new_tokens
                        hyp = processor.decode(
                            gen_tokens,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        ).strip()
                        del inputs, out_ids
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)) or _is_cuda_hardware_error(exc):
                            raise
                        err_msg = f"{type(exc).__name__}: {exc}"
                        hyp = f"<<ERROR: {err_msg}>>"
                    dt = time.perf_counter() - t0
                    rec = {
                        "id": sample.id,
                        "dataset": ds_name,
                        "dataset_commit_sha": sample.commit_sha,
                        "image_sha256": sample.image_sha256,
                        **row_bindings,
                        "width": orig_w,
                        "height": orig_h,
                        "prep_width": prep_w,
                        "prep_height": prep_h,
                        "input_tokens": in_len,
                        "output_tokens": out_len,
                        "hit_max_tokens": hit_max,
                        "elapsed_s": round(dt, 4),
                        "hyp": hyp,
                        "error": err_msg,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    n_run += 1
                    total_written_session += 1
                    session_rec["items_written"] = total_written_session
                    if n_run % 25 == 0 or (len(done_ids) + n_run) == target:
                        rate = n_run / max(time.perf_counter() - t_ds0, 1e-6)
                        peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                        print(
                            f"  [{ds_name}] {len(done_ids) + n_run}/{target} "
                            f"({rate:.2f} items/s, peak_vram={peak_alloc}MB)",
                            flush=True,
                        )
    except BaseException as exc:
        _record_abort(cfg_path, cfg, session_rec, exc)
        raise

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1)
    session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    session_rec["peak_vram_alloc_mb"] = peak_alloc
    session_rec["peak_vram_reserved_mb"] = peak_res
    session_rec["outcome"] = "ok"

    all_req_complete, error_rows_total, timings = audit_requested_datasets_completion(
        args.out,
        cfg["requested_datasets"],
        lock,
        expected_bindings=row_bindings,
    )

    hit_max_summary: dict[str, dict[str, Any]] = {}
    for ds_name in cfg["requested_datasets"]:
        jp = args.out / f"{ds_name}.jsonl"
        if jp.is_file():
            rows = list(iter_jsonl_strict(jp))
            hits = sum(1 for r in rows if r.get("hit_max_tokens"))
            hit_max_summary[ds_name] = {
                "hit_max_tokens": hits,
                "items": len(rows),
                "rate": round(hits / max(len(rows), 1), 4),
            }

    cfg["peak_vram_alloc_mb"] = max(float(s.get("peak_vram_alloc_mb") or 0.0) for s in cfg["sessions"])
    cfg["peak_vram_reserved_mb"] = max(float(s.get("peak_vram_reserved_mb") or 0.0) for s in cfg["sessions"])
    cfg["error_rows_total"] = error_rows_total
    cfg["all_requested_complete"] = all_req_complete
    cfg["hit_max_tokens_summary"] = hit_max_summary
    cfg["timings"] = timings
    cfg["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if is_partial_limit:
        cfg["status"] = "partial_acceptance_only"
    elif error_rows_total > 0:
        cfg["status"] = "partial_with_errors"
    elif not all_req_complete:
        cfg["status"] = "partial"
    else:
        cfg["status"] = "complete"

    atomic_write_json(cfg_path, cfg)
    atomic_write_json(args.out / "timings.json", timings)
    print(
        f"[qari-0.4.0] DONE (status={cfg['status']}, "
        f"all_req_complete={all_req_complete}, errors={error_rows_total}) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
