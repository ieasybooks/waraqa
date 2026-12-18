"""Exact script used to produce runs/eval_v1/gpu_bf16_pilot_8192.json.

Forces min_new_tokens=8192, max_new_tokens=8192 on Nuqta-4B (exact torch.bfloat16,
device_map={"": 0}, 0 CPU offload) on the largest 2.4 MP Misraj page
(train-00000-of-00002:106, prepared to 1341x1788 = 2,397,708 px, 2,395 input tokens).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE = Path(os.environ["WARAQA_EVAL_ROOT"])
for p in (str(BASE / "waraqa"), str(BASE / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.run_waraqa import atomic_write_json, iter_locked_samples, load_lock  # noqa: E402
from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402
from nuqta_upstream import text as nuqta_text  # noqa: E402


def main() -> None:
    lock = load_lock(BASE / "waraqa/eval/datasets.lock.json")
    comp = json.loads((BASE / "waraqa/eval/competitors.lock.json").read_text(encoding="utf-8"))["competitors"]["nuqta-4b"]
    target_id = "train-00000-of-00002:106"
    sample = next(s for s in iter_locked_samples("misraj_dococr", lock, verify_digests=False) if s.id == target_id)
    im = nuqta_prep.prepare(nuqta_prep.load_image(sample.image_bytes), enlarge_pages=True)

    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    processor = AutoProcessor.from_pretrained(comp["hf_repo"], revision=comp["commit_sha"], local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        comp["hf_repo"], revision=comp["commit_sha"], dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    model.eval()
    msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": nuqta_text.PROMPTS["markdown"]}]}]
    inputs = processor.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False
    ).to("cuda:0")
    in_len = int(inputs["input_ids"].shape[1])

    res = {
        "test": "nuqta-4b_forced_8192_tokens_2.4mp_exact_bf16",
        "id": target_id,
        "prep_size": list(im.size),
        "prep_pixels": im.width * im.height,
        "input_tokens": in_len,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1),
        "fits_8192_exact_bf16": False,
        "oom": False,
        "error": None,
    }
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                min_new_tokens=8192,
                max_new_tokens=8192,
                do_sample=False,
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
            )
        torch.cuda.synchronize(0)
        dt = time.perf_counter() - t0
        smi = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
            ).strip().splitlines()[0]
        )
        res.update(
            {
                "fits_8192_exact_bf16": True,
                "output_tokens": int(out_ids.shape[1] - in_len),
                "elapsed_s": round(dt, 2),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1),
                "nvidia_smi_used_mb": smi,
            }
        )
    except torch.cuda.OutOfMemoryError as exc:
        res["oom"] = True
        res["error"] = f"CUDA OOM: {exc}"
        res["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
        res["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(0) / (1024 * 1024), 1)

    atomic_write_json(BASE / "runs/gpu_bf16_pilot_8192.json", res)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
