"""5-page 2.4 MP exact BF16 GPU VRAM pilot on main-pc RTX 4070 (12 GB).

Strict fairness invariants:
  - Runs each model (Nuqta-0.8B, Nuqta-4B, Qari-0.4.0) in a separate child subprocess so CUDA
    allocators and peak memory stats are 100% isolated.
  - Strict exact BF16 GPU-only placement: ``dtype=torch.bfloat16, device_map={"": 0}`` (NEVER
    ``device_map="auto"`` and NEVER 4-bit/8-bit quantization). Verifies 0 CPU parameters.
  - Selects the 5 largest raw-pixel full-page (``is_page``) images from locked ``misraj_dococr``
    and enlarges/caps to exact 2.4 MP via verbatim upstream ``nuqta.preprocess.prepare``.
  - Uses verbatim upstream prompts and EOS token lists (including ``<|im_end|>`` for Nuqta from
    ``nuqta/backends.py``) and NO mid-generation loop-killer.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

TOOLS_DIR = Path(os.environ["WARAQA_EVAL_ROOT"]) / "tools"
WARAQA_REPO = Path(os.environ.get("WARAQA_EVAL_ROOT", "/nonexistent")) / "waraqa"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402
from nuqta_upstream import text as nuqta_text  # noqa: E402


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nvidia_smi_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def _select_pilot_pages(n: int = 5) -> list[dict[str, Any]]:
    lock = json.loads((WARAQA_REPO / "eval" / "datasets.lock.json").read_text(encoding="utf-8"))
    spec = lock["datasets"]["misraj_dococr"]
    repo = spec["hf_repo"]
    rev = spec["commit_sha"]
    candidates: list[tuple[int, str, bytes, tuple[int, int]]] = []
    global_idx = 0
    for rel_file in spec["parquet_files"]:
        p = Path(hf_hub_download(repo, rel_file, repo_type="dataset", revision=rev))
        actual = _sha256_file(p)
        expected = spec["parquet_sha256"][rel_file]
        if actual != expected:
            raise RuntimeError(f"parquet SHA-256 mismatch for {rel_file}: {actual} != {expected}")
        pf = pq.ParquetFile(p)
        stem = Path(rel_file).stem
        text_cols = spec["text_cols"]
        for batch in pf.iter_batches(batch_size=32, columns=["image", *text_cols]):
            img_list = batch.column("image").to_pylist()
            text_lists = [batch.column(c).to_pylist() for c in text_cols]
            for offset in range(len(img_list)):
                img = img_list[offset]
                data = img.get("bytes") if isinstance(img, dict) else img
                ref = text_lists[0][offset] if len(text_cols) == 1 else "\n".join(
                    (tl[offset] or "").strip() for tl in text_lists if (tl[offset] or "").strip()
                )
                if data is None or ref is None:
                    continue
                sid = f"{stem}:{global_idx}"
                global_idx += 1
                im = nuqta_prep.load_image(data)
                if not nuqta_prep.is_page(im):
                    continue
                candidates.append((im.width * im.height, sid, data, im.size))
    assert global_idx == spec["row_count"]
    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen = candidates[:n]
    pages = []
    for area, sid, raw_bytes, (w, h) in chosen:
        im = nuqta_prep.load_image(raw_bytes)
        prep_im = nuqta_prep.prepare(im, enlarge_pages=True)
        pages.append(
            {
                "id": sid,
                "orig_size": [w, h],
                "orig_pixels": area,
                "prep_size": [prep_im.width, prep_im.height],
                "prep_pixels": prep_im.width * prep_im.height,
                "image": prep_im,
            }
        )
    return pages


def _run_one_model(model_key: str, n_pages: int) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    comp_lock = json.loads((WARAQA_REPO / "eval" / "competitors.lock.json").read_text(encoding="utf-8"))
    comp = comp_lock["competitors"][model_key]
    pages = _select_pilot_pages(n=n_pages)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
    result: dict[str, Any] = {
        "model_key": model_key,
        "gpu_name": gpu_name,
        "gpu_total_mb": gpu_total_mb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "exact_bf16_gpu_only": True,
        "fits_12gb_exact_bf16": False,
        "load_ok": False,
        "oom": False,
        "error": None,
        "pages": [],
    }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    t_load0 = time.perf_counter()

    try:
        if model_key in ("nuqta-0.8b", "nuqta-4b"):
            repo = comp["hf_repo"]
            rev = comp["commit_sha"]
            result["hf_repo"] = repo
            result["commit_sha"] = rev
            processor = AutoProcessor.from_pretrained(repo, revision=rev)
            model = AutoModelForImageTextToText.from_pretrained(
                repo,
                revision=rev,
                dtype=torch.bfloat16,
                device_map={"": 0},
            )
            model.eval()
            tok = processor.tokenizer
            eos_ids = [
                i
                for i in {
                    tok.convert_tokens_to_ids("<|im_end|>"),
                    tok.eos_token_id,
                    tok.convert_tokens_to_ids("<|endoftext|>"),
                }
                if isinstance(i, int) and i >= 0
            ]
            prompt = nuqta_text.PROMPTS["markdown"]
            max_new_tokens = int(comp["decoding"]["max_tokens"])
            is_nuqta = True
        elif model_key == "qari-0.4.0":
            from peft import PeftModel
            from transformers import Qwen3VLForConditionalGeneration

            base_repo = comp["base_hf_repo"]
            base_rev = comp["base_commit_sha"]
            adapter_repo = comp["adapter_hf_repo"]
            adapter_rev = comp["adapter_commit_sha"]
            result["base_hf_repo"] = base_repo
            result["base_commit_sha"] = base_rev
            result["adapter_hf_repo"] = adapter_repo
            result["adapter_commit_sha"] = adapter_rev

            processor = AutoProcessor.from_pretrained(base_repo, revision=base_rev)
            base_model = Qwen3VLForConditionalGeneration.from_pretrained(
                base_repo,
                revision=base_rev,
                dtype=torch.bfloat16,
                device_map={"": 0},
            )
            model = PeftModel.from_pretrained(
                base_model,
                adapter_repo,
                revision=adapter_rev,
                torch_dtype=torch.bfloat16,
            )
            model = model.to(device="cuda:0", dtype=torch.bfloat16)
            model.eval()
            eos_ids = None
            prompt = comp["prompt"]
            max_new_tokens = int(comp["decoding"]["max_tokens"])
            is_nuqta = False
        else:
            raise ValueError(f"unsupported pilot model_key: {model_key}")

        torch.cuda.synchronize(0)
        load_s = time.perf_counter() - t_load0

        # Strictly verify 0 CPU offload and 100% BF16 parameters.
        dtypes: dict[str, int] = {}
        devices: dict[str, int] = {}
        for p in model.parameters():
            dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
            devices[str(p.device)] = devices.get(str(p.device), 0) + p.numel()
        cpu_params = sum(v for k, v in devices.items() if not k.startswith("cuda"))
        non_bf16_params = sum(v for k, v in dtypes.items() if k != "torch.bfloat16")

        result["load_ok"] = True
        result["load_s"] = round(load_s, 3)
        result["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
        result["param_dtypes"] = dtypes
        result["param_devices"] = devices
        result["cpu_offload_params"] = cpu_params
        result["non_bf16_params"] = non_bf16_params
        result["load_alloc_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        result["load_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
        result["load_nvidia_smi_mb"] = _nvidia_smi_used_mb()

        if cpu_params > 0 or non_bf16_params > 0:
            result["exact_bf16_gpu_only"] = False
            result["error"] = f"violated exact BF16 GPU-only invariant: cpu={cpu_params}, non_bf16={non_bf16_params}"
            return result

        all_pages_ok = True
        max_alloc_overall = result["load_alloc_mb"]
        max_reserved_overall = result["load_reserved_mb"]

        for pg in pages:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            t0 = time.perf_counter()
            pg_rec: dict[str, Any] = {
                "id": pg["id"],
                "orig_size": pg["orig_size"],
                "prep_size": pg["prep_size"],
                "prep_pixels": pg["prep_pixels"],
                "oom": False,
                "error": None,
            }
            try:
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pg["image"]},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                tpl_kw: dict[str, Any] = {
                    "add_generation_prompt": True,
                    "tokenize": True,
                    "return_dict": True,
                    "return_tensors": "pt",
                }
                if is_nuqta:
                    tpl_kw["enable_thinking"] = False
                inputs = processor.apply_chat_template(msgs, **tpl_kw).to("cuda:0")
                in_len = int(inputs["input_ids"].shape[1])

                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                    "no_repeat_ngram_size": 0,
                }
                if eos_ids:
                    gen_kw["eos_token_id"] = eos_ids
                    gen_kw["pad_token_id"] = eos_ids[0]

                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kw)
                torch.cuda.synchronize(0)
                dt = time.perf_counter() - t0
                gen_tokens = out_ids[0, in_len:]
                out_len = int(gen_tokens.shape[0])
                raw_text = processor.decode(gen_tokens, skip_special_tokens=True)
                cleaned = nuqta_text.clean(raw_text) if is_nuqta else raw_text.strip()
                peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                peak_res = round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1)
                max_alloc_overall = max(max_alloc_overall, peak_alloc)
                max_reserved_overall = max(max_reserved_overall, peak_res)

                pg_rec.update(
                    {
                        "ok": True,
                        "input_tokens": in_len,
                        "output_tokens": out_len,
                        "hit_max_tokens": out_len >= max_new_tokens,
                        "elapsed_s": round(dt, 3),
                        "peak_alloc_mb": peak_alloc,
                        "peak_reserved_mb": peak_res,
                        "nvidia_smi_used_mb": _nvidia_smi_used_mb(),
                        "had_think_tag": "<think>" in raw_text,
                        "hyp_chars": len(cleaned),
                        "hyp_preview": cleaned[:160],
                    }
                )
                del inputs, out_ids
                gc.collect()
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError as exc:
                all_pages_ok = False
                result["oom"] = True
                pg_rec["ok"] = False
                pg_rec["oom"] = True
                pg_rec["error"] = f"CUDA OOM: {exc}"
                pg_rec["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
                pg_rec["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1)
                pg_rec["nvidia_smi_used_mb"] = _nvidia_smi_used_mb()
                result["pages"].append(pg_rec)
                break
            except Exception as exc:
                all_pages_ok = False
                pg_rec["ok"] = False
                pg_rec["oom"] = "out of memory" in str(exc).lower()
                if pg_rec["oom"]:
                    result["oom"] = True
                pg_rec["error"] = f"{type(exc).__name__}: {exc}"
                result["pages"].append(pg_rec)
                break
            result["pages"].append(pg_rec)

        result["max_peak_alloc_mb"] = max_alloc_overall
        result["max_peak_reserved_mb"] = max_reserved_overall
        result["fits_12gb_exact_bf16"] = bool(
            all_pages_ok and len(result["pages"]) == n_pages and not result["oom"] and result["exact_bf16_gpu_only"]
        )
    except torch.cuda.OutOfMemoryError as exc:
        result["oom"] = True
        result["error"] = f"CUDA OOM during load: {exc}"
        result["load_alloc_mb"] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        result["load_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
        result["load_nvidia_smi_mb"] = _nvidia_smi_used_mb()
    except Exception as exc:
        result["oom"] = "out of memory" in str(exc).lower()
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nuqta-0.8b", "nuqta-4b", "qari-0.4.0", "all"], default="all")
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.model != "all":
        res = _run_one_model(args.model, args.pages)
        atomic_write_json(args.out, res)
        print(
            f"[{args.model}] fits={res['fits_12gb_exact_bf16']} oom={res['oom']} "
            f"max_alloc={res.get('max_peak_alloc_mb')}MB max_res={res.get('max_peak_reserved_mb')}MB "
            f"err={res.get('error')}",
            flush=True,
        )
        return

    summary: dict[str, Any] = {
        "pilot": "5-page_2.4mp_exact_bf16_vram",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pages_per_model": args.pages,
        "models": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for mkey in ("nuqta-0.8b", "nuqta-4b", "qari-0.4.0"):
        fd, tmp_name = tempfile.mkstemp(dir=args.out.parent, prefix=f".pilot_{mkey}_", suffix=".json")
        os.close(fd)
        sub_out = Path(tmp_name)
        sub_out.unlink(missing_ok=True)
        cmd = [sys.executable, __file__, "--model", mkey, "--pages", str(args.pages), "--out", str(sub_out)]
        print(f"=== Running isolated BF16 pilot subprocess for {mkey} ===", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and sub_out.is_file():
            summary["models"][mkey] = json.loads(sub_out.read_text(encoding="utf-8"))
        else:
            summary["models"][mkey] = {
                "model_key": mkey,
                "fits_12gb_exact_bf16": False,
                "oom": True,
                "error": f"subprocess exited with code {proc.returncode}",
            }
        sub_out.unlink(missing_ok=True)
        atomic_write_json(args.out, summary)
    print(f"Pilot summary written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
