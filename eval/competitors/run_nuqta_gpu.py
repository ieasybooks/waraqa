"""Exact BF16 GPU benchmark runner for Nuqta-0.8B and Nuqta-4B (transformers backend).

Strictly follows eval/competitors.lock.json, runs/eval_v1/gpu_weights_sha256.json, and
upstream SalahALHaismawi/nuqta-ocr@9274f2a9:
  - Enforces ``HF_HUB_OFFLINE=1`` by default so cached Hub kernels & snapshots cannot drift.
  - Uses canonical ``eval.run_waraqa.iter_locked_samples`` (verifying parquet SHA-256 plus
    full-stream ``ids_sha256``, ``refs_sha256``, and ``images_sha256`` up front).
  - Verifies exact safetensors byte sizes AND SHA-256 digests against ``gpu_weights_sha256.json``.
  - Exact ``torch.bfloat16``, strict GPU-only placement ``device_map={"": 0}`` (0 CPU offload).
  - Logs & freezes ``kernels``/``triton``/``torch``/``transformers``/``cuda``/``gpu_name`` and
    exact resolved ``hf_cache/hub/kernels--*/refs/*`` commits in ``immutable_keys``.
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
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import huggingface_hub
import torch
import transformers
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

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
    sha256_bytes,
    sha256_file,
)
from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402
from nuqta_upstream import text as nuqta_text  # noqa: E402

UPSTREAM_NUQTA_COMMIT = "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6"


def _git_info(repo: Path) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
    return sha, dirty


def _canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _is_cuda_hardware_error(exc: BaseException) -> bool:
    if _is_oom_error(exc):
        return True
    accel_err = getattr(torch, "AcceleratorError", None)
    if accel_err is not None and isinstance(exc, accel_err):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "out of memory",
            "cuda",
            "cublas",
            "cudnn",
            "device-side assert",
            "illegal memory access",
            "out of resource",
            "internal assert",
            "triton",
        )
    )


def _optional_pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def _scan_resolved_hub_kernels() -> dict[str, dict[str, str]]:
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub"
    out: dict[str, dict[str, str]] = {}
    if not hub_dir.is_dir():
        return out
    for kdir in sorted(hub_dir.glob("kernels--*")):
        refs_dir = kdir / "refs"
        if refs_dir.is_dir():
            refs = {r.name: r.read_text(encoding="utf-8").strip() for r in sorted(refs_dir.iterdir()) if r.is_file()}
            if refs:
                out[kdir.name] = refs
    return out


def _nuqta_upstream_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("text.py", "preprocess.py"):
        p = TOOLS_DIR / "nuqta_upstream" / name
        if not p.is_file():
            raise FileNotFoundError(f"missing pinned upstream helper: {p}")
        out[name] = sha256_file(p)
    return out


def _verify_locked_weight_files(
    model_key: str,
    repo: str,
    rev: str,
    expected_sizes: dict[str, int],
    manifest_path: Path = WEIGHTS_MANIFEST_PATH,
    *,
    local_files_only: bool = True,
) -> tuple[dict[str, dict[str, Any]], str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing pinned weight SHA-256 manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned_files = manifest[model_key]["files"]

    verified: dict[str, dict[str, Any]] = {}
    for fname, exp_bytes in expected_sizes.items():
        if fname not in pinned_files:
            raise RuntimeError(f"{manifest_path}: missing pinned digest entry for {model_key}:{fname}")
        exp_sha = str(pinned_files[fname]["sha256"]).strip().lower()
        if int(pinned_files[fname]["size_bytes"]) != int(exp_bytes):
            raise RuntimeError(f"manifest vs lock size mismatch for {model_key}:{fname}")
        local_path = Path(hf_hub_download(repo, fname, revision=rev, local_files_only=local_files_only))
        actual_bytes = local_path.stat().st_size
        if actual_bytes != int(exp_bytes):
            raise RuntimeError(f"weight size mismatch for {repo}@{rev}:{fname}: {actual_bytes} != {exp_bytes}")
        actual_sha = sha256_file(local_path).lower()
        if actual_sha != exp_sha:
            raise RuntimeError(f"weight SHA-256 mismatch for {repo}@{rev}:{fname}: {actual_sha} != {exp_sha}")
        verified[fname] = {
            "size_bytes": actual_bytes,
            "sha256": actual_sha,
        }
    return verified, manifest_sha


def _verify_all_target_datasets_upfront(datasets: list[str], lock: dict[str, Any]) -> None:
    for ds_name in datasets:
        count = 0
        for _ in iter_locked_samples(ds_name, lock, verify_digests=True):
            count += 1
        expected = int(lock["datasets"][ds_name]["row_count"])
        if count != expected:
            raise RuntimeError(f"{ds_name}: canonical stream yielded {count} != {expected}")


def recover_done_ids_checked(
    path: Path,
    *,
    dataset_name: str,
    expected_commit_sha: str,
    expected_bindings: dict[str, Any],
) -> tuple[set[str], int]:
    if not path.exists():
        return set(), 0

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return set(), 0

    raw_lines = raw_bytes.split(b"\n")
    had_trailing_nl = raw_bytes.endswith(b"\n")
    if had_trailing_nl:
        raw_lines = raw_lines[:-1]

    done_ids: set[str] = set()
    valid_byte_end = 0
    truncated_tail = 0

    for idx, line_bytes in enumerate(raw_lines):
        is_last = idx == len(raw_lines) - 1
        line_no = idx + 1
        if not line_bytes.strip():
            valid_byte_end += len(line_bytes) + 1
            continue
        try:
            rec = json.loads(line_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if is_last and not had_trailing_nl:
                truncated_tail = 1
                with path.open("r+b") as fh:
                    fh.truncate(valid_byte_end)
                    fh.flush()
                    os.fsync(fh.fileno())
                break
            raise RuntimeError(f"corrupt JSONL line {line_no} in {path}: {exc}") from exc

        sid = str(rec["id"])
        if sid in done_ids:
            raise RuntimeError(f"{path}:{line_no}: duplicate id {sid!r}")
        if rec.get("dataset") != dataset_name:
            raise RuntimeError(f"{path}:{line_no}: dataset mismatch ({rec.get('dataset')!r} != {dataset_name!r})")
        if rec.get("dataset_commit_sha") != expected_commit_sha:
            raise RuntimeError(
                f"{path}:{line_no}: dataset_commit_sha mismatch "
                f"({rec.get('dataset_commit_sha')!r} != {expected_commit_sha!r})"
            )
        for k, exp_v in expected_bindings.items():
            if rec.get(k) != exp_v:
                raise RuntimeError(
                    f"{path}:{line_no}: incompatible resume row binding for {k!r}: "
                    f"got {rec.get(k)!r} != expected {exp_v!r}"
                )
        done_ids.add(sid)
        valid_byte_end += len(line_bytes) + 1

    if not had_trailing_nl and not truncated_tail:
        with path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    return done_ids, truncated_tail


def validate_or_init_run_config(
    cfg_path: Path,
    new_cfg: dict[str, Any],
    immutable_keys: tuple[str, ...],
) -> dict[str, Any]:
    if not cfg_path.is_file():
        return new_cfg
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    clashes: list[str] = []
    for k in immutable_keys:
        if old_cfg.get(k) != new_cfg.get(k):
            clashes.append(f"{k}: existing={old_cfg.get(k)!r} != current={new_cfg.get(k)!r}")
    if clashes:
        raise RuntimeError(f"refusing incompatible resume into {cfg_path.parent}: " + "; ".join(clashes))
    merged = dict(old_cfg)
    merged["status"] = "in_progress"
    merged["requested_datasets"] = sorted(
        set(old_cfg.get("requested_datasets") or []) | set(new_cfg.get("requested_datasets") or [])
    )
    merged["sessions"] = list(old_cfg.get("sessions") or [])
    return merged


def audit_requested_datasets_completion(
    out_dir: Path,
    requested_datasets: list[str],
    lock: dict[str, Any],
    *,
    expected_bindings: dict[str, Any],
) -> tuple[bool, int, dict[str, Any]]:
    """Verify EVERY dataset in ``requested_datasets`` exists, is complete, matches bindings, and has 0 errors."""
    all_complete = True
    total_errors = 0
    timings: dict[str, Any] = {}
    for ds_name in requested_datasets:
        spec = lock["datasets"][ds_name]
        jp = out_dir / f"{ds_name}.jsonl"
        if not jp.is_file():
            all_complete = False
            continue
        rows = list(iter_jsonl_strict(jp))
        seen: set[str] = set()
        ds_errs = 0
        for r in rows:
            sid = str(r["id"])
            if sid in seen:
                raise RuntimeError(f"{jp}: duplicate id {sid!r}")
            seen.add(sid)
            if r.get("dataset") != ds_name or r.get("dataset_commit_sha") != spec["commit_sha"]:
                raise RuntimeError(f"{jp}: provenance mismatch on row {sid!r}")
            for k, exp_v in expected_bindings.items():
                if r.get(k) != exp_v:
                    raise RuntimeError(f"{jp}: binding mismatch {k!r} on row {sid!r}")
            if r.get("error") or str(r.get("hyp") or "").startswith("<<ERROR"):
                ds_errs += 1
        total_errors += ds_errs
        if len(rows) != int(spec["row_count"]):
            all_complete = False
        if rows:
            lats = [float(r["elapsed_s"]) for r in rows]
            s_lats = sorted(lats)
            timings[ds_name] = {
                "items": len(lats),
                "expected_items": int(spec["row_count"]),
                "complete": len(lats) == int(spec["row_count"]),
                "errors": ds_errs,
                "total_s": round(sum(lats), 3),
                "mean_s": round(statistics.mean(lats), 4),
                "median_s": round(statistics.median(lats), 4),
                "p90_s": round(s_lats[int(0.90 * (len(s_lats) - 1))], 4),
                "p95_s": round(s_lats[int(0.95 * (len(s_lats) - 1))], 4),
            }
    return all_complete, total_errors, timings


def _record_abort(cfg_path: Path, cfg: dict[str, Any], session_rec: dict[str, Any], exc: BaseException) -> None:
    peak_alloc = 0.0
    peak_res = 0.0
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        peak_res = round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1)
    session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    session_rec["peak_vram_alloc_mb"] = peak_alloc
    session_rec["peak_vram_reserved_mb"] = peak_res
    if _is_oom_error(exc):
        status = "aborted_oom"
    elif _is_cuda_hardware_error(exc):
        status = "aborted_cuda_error"
    else:
        status = "aborted"
    session_rec["outcome"] = f"{status}: {type(exc).__name__}: {exc}"
    cfg["status"] = status
    cfg["abort_reason"] = f"{type(exc).__name__}: {exc}"
    cfg["peak_vram_alloc_mb"] = max([float(s.get("peak_vram_alloc_mb") or 0.0) for s in cfg["sessions"]] + [peak_alloc])
    cfg["peak_vram_reserved_mb"] = max(
        [float(s.get("peak_vram_reserved_mb") or 0.0) for s in cfg["sessions"]] + [peak_res]
    )
    atomic_write_json(cfg_path, cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nuqta-0.8b", "nuqta-4b"], required=True)
    ap.add_argument("--variant", choices=["as-given", "recommended"], required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="Optional per-dataset limit (acceptance/smoke only; never status=complete)")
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
    comp = comp_lock["competitors"][args.model]
    lock_sha = sha256_file(lock_path)
    comp_lock_sha = sha256_file(comp_lock_path)
    runner_path = Path(__file__).resolve()
    runner_sha = sha256_file(runner_path)
    upstream_hashes = _nuqta_upstream_hashes()
    datasets = expand_dataset_names(args.sets, lock)

    # 1. Verify EVERY target dataset's canonical locked digests BEFORE GPU work.
    print(f"[{args.model}:{args.variant}] verifying canonical locked digests for {len(datasets)} datasets...", flush=True)
    _verify_all_target_datasets_upfront(datasets, lock)

    repo = comp["hf_repo"]
    rev = comp["commit_sha"]
    max_new_tokens = int(comp["decoding"]["max_tokens"])

    # 2. Verify pinned model weight sizes AND SHA-256 digests against manifest.
    weights_verified, weights_manifest_sha = _verify_locked_weight_files(
        args.model,
        repo,
        rev,
        comp["weight_files"],
        manifest_path=args.weights_manifest,
        local_files_only=hf_offline,
    )
    if sum(v["size_bytes"] for v in weights_verified.values()) != int(comp["total_model_bytes"]):
        raise RuntimeError("total verified weight bytes != competitors.lock.json total_model_bytes")

    # 3. Initialize CUDA device and load tokenizer/processor metadata to build & validate immutable config BEFORE model load!
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    processor = AutoProcessor.from_pretrained(repo, revision=rev, local_files_only=hf_offline)
    tok = processor.tokenizer
    eos_ids = sorted(
        {
            i
            for i in (
                tok.convert_tokens_to_ids("<|im_end|>"),
                tok.eos_token_id,
                tok.convert_tokens_to_ids("<|endoftext|>"),
            )
            if isinstance(i, int) and i >= 0
        }
    )

    decoding_cfg = {
        "temperature": 0.0,
        "do_sample": False,
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "enable_thinking": False,
        "max_new_tokens": max_new_tokens,
        "eos_token_id": eos_ids,
        "clean_up_tokenization_spaces": False,
        "loop_killer": False,
        "max_image_pixels": 2400000,
        "prompts": {
            "kitab": nuqta_text.PROMPTS["as-written"],
            "misraj": nuqta_text.PROMPTS["markdown"],
        },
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
        "model_family": "nuqta",
        "competitor_key": args.model,
        "variant": args.variant,
        "status": "in_progress",
        "diagnostic_override": bool(is_partial_limit),
        "partial_limit": args.limit,
        "hf_repo": repo,
        "hf_commit_sha": rev,
        "total_model_bytes": int(comp["total_model_bytes"]),
        "weights_manifest_sha256": weights_manifest_sha,
        "weight_files_verified": weights_verified,
        "backend": "transformers",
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
        "huggingface_hub_version": huggingface_hub.__version__,
        "python_version": platform.python_version(),
        "runner_file": runner_path.name,
        "runner_sha256": runner_sha,
        "nuqta_upstream_commit": UPSTREAM_NUQTA_COMMIT,
        "nuqta_upstream_sha256": upstream_hashes,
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
        "hf_repo",
        "hf_commit_sha",
        "variant",
        "decoding_sha256",
        "lock_sha256",
        "competitors_lock_sha256",
        "weights_manifest_sha256",
        "weight_files_verified",
        "runner_sha256",
        "nuqta_upstream_sha256",
        "git_sha",
        "partial_limit",
        "gpu_name",
        "torch_version",
        "cuda_version",
        "transformers_version",
        "huggingface_hub_version",
        "kernels_version",
        "triton_version",
        "use_hub_kernels",
        "hf_hub_offline",
        "hub_kernels_resolved",
    )
    cfg = validate_or_init_run_config(cfg_path, base_cfg, immutable_keys)

    row_bindings = {
        "competitor_key": args.model,
        "model_commit_sha": rev,
        "variant": args.variant,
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
        model = AutoModelForImageTextToText.from_pretrained(
            repo,
            revision=rev,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=hf_offline,
        )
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

        # 1-image synthetic warmup before recording per-sample timings.
        warm_im = Image.new("RGB", (256, 64), (255, 255, 255))
        warm_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": warm_im},
                    {"type": "text", "text": nuqta_text.PROMPTS["as-written"]},
                ],
            }
        ]
        warm_in = processor.apply_chat_template(
            warm_msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to("cuda:0")
        with torch.inference_mode():
            _ = model.generate(
                **warm_in,
                max_new_tokens=8,
                do_sample=False,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                eos_token_id=eos_ids,
                pad_token_id=eos_ids[0],
            )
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
                f"[{args.model}:{args.variant}] [{ds_name}] {len(done_ids)} done, "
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

                    prompt = (
                        nuqta_text.PROMPTS["markdown"]
                        if sample.recipe == "misraj"
                        else nuqta_text.PROMPTS["as-written"]
                    )
                    t0 = time.perf_counter()
                    err_msg = None
                    hyp = ""
                    orig_w = orig_h = prep_w = prep_h = 0
                    in_len = out_len = 0
                    hit_max = False
                    had_think = False
                    try:
                        im = nuqta_prep.load_image(sample.image_bytes)
                        orig_w, orig_h = im.size
                        prep_im = (
                            nuqta_prep.prepare(im, enlarge_pages=True)
                            if args.variant == "recommended"
                            else nuqta_prep.plain(im)
                        )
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
                            enable_thinking=False,
                        ).to("cuda:0")
                        in_len = int(inputs["input_ids"].shape[1])
                        with torch.inference_mode():
                            out_ids = model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                repetition_penalty=1.0,
                                no_repeat_ngram_size=0,
                                eos_token_id=eos_ids,
                                pad_token_id=eos_ids[0],
                            )
                        torch.cuda.synchronize(0)
                        gen_tokens = out_ids[0, in_len:]
                        out_len = int(gen_tokens.shape[0])
                        hit_max = out_len >= max_new_tokens
                        raw_text = processor.decode(
                            gen_tokens,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        had_think = "<think>" in raw_text
                        hyp = nuqta_text.clean(raw_text)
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
                        "had_think_tag": had_think,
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

    cfg["peak_vram_alloc_mb"] = max(float(s.get("peak_vram_alloc_mb") or 0.0) for s in cfg["sessions"])
    cfg["peak_vram_reserved_mb"] = max(float(s.get("peak_vram_reserved_mb") or 0.0) for s in cfg["sessions"])
    cfg["error_rows_total"] = error_rows_total
    cfg["all_requested_complete"] = all_req_complete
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
        f"[{args.model}:{args.variant}] DONE (status={cfg['status']}, "
        f"all_req_complete={all_req_complete}, errors={error_rows_total}) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
