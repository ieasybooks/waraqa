#!/usr/bin/env python
"""Gate 3 diagnostic wrapper around the frozen Step 3 GPU runners (no runner file is modified).

Imports ``run_nuqta_gpu.py`` / ``run_qari_gpu.py`` from the tools dir and, before calling the
runner's own ``main()``, can apply three run-time overrides used only for sensitivity runs:

  --ids-file FILE    keep only samples listed as ``<dataset>\t<id>`` lines (others are skipped);
                     the full locked stream is still read, so the canonical digest checks still run
  --sort-by-area     process the kept samples smallest image first (an OOM then stops at the largest)
  --prep MODE        unchanged (default) | identity (drop the external 2.4 MP cap in ``plain()``)
                     | enlarge (``plain()`` becomes Nuqta's ``prepare(enlarge_pages=True)``)
  --generation-config FILE
                     sample with the decoding fields of a model's ``generation_config.json`` (do_sample,
                     temperature, top_p, top_k, repetition_penalty) instead of the runner's greedy decoding,
                     seeding torch before every generate() call from SHA-256(--seed, dataset, item id)

Writes ``<out>/diag_meta.json`` (wrapper SHA-256, overrides, id-list SHA-256) next to the runner's
own ``run_config.json``. Rows keep the runner's own provenance fields; ``diag_meta.json`` is what
marks the directory as a diagnostic. Never used for headline results.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(os.environ["WARAQA_EVAL_ROOT"]) / "tools"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True, choices=["run_nuqta_gpu.py", "run_qari_gpu.py"])
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--sort-by-area", action="store_true")
    ap.add_argument("--prep", choices=["unchanged", "identity", "enlarge"], default="unchanged")
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--generation-config", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    out = Path(rest[rest.index("--out") + 1])

    keep: set[tuple[str, str]] | None = None
    if a.ids_file:
        keep = set()
        for line in a.ids_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ds, sid = line.split("\t")
                keep.add((ds, sid))

    sys.path.insert(0, str(TOOLS))
    mod = importlib.import_module(Path(a.runner).stem)
    from nuqta_upstream import preprocess as P  # same module object the runners use

    orig_iter = mod.iter_locked_samples
    current = {"key": "warmup"}

    def _area(sample) -> int:
        from PIL import Image

        with Image.open(io.BytesIO(sample.image_bytes)) as im:
            return im.width * im.height

    def filtered(dataset_name, lock=None, **kw):
        it = orig_iter(dataset_name, lock, **kw)
        # Only the runner's main loop passes ``limit=``; its up-front full-stream check must see every item.
        if "limit" not in kw:
            yield from it
            return
        if keep is None and not a.sort_by_area:
            kept = it
        else:
            kept = [s for s in it if keep is None or (dataset_name, s.id) in keep]  # consumes full stream
            if a.sort_by_area:
                kept.sort(key=_area)
        for s in kept:
            current["key"] = f"{dataset_name}/{s.id}"
            yield s

    mod.iter_locked_samples = filtered

    if a.prep == "identity":
        P.plain = lambda im: im
    elif a.prep == "enlarge":
        orig_prepare = P.prepare
        P.plain = lambda im: orig_prepare(im, enlarge_pages=True)

    sampling = None
    if a.generation_config:
        import torch

        gcfg = json.loads(a.generation_config.read_text(encoding="utf-8"))
        fields = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")
        sampling = {k: gcfg[k] for k in fields if k in gcfg}
        model_cls = next(
            getattr(mod, n) for n in ("Qwen3VLForConditionalGeneration", "AutoModelForImageTextToText") if hasattr(mod, n)
        )
        orig_generate = model_cls.generate

        def generate(self, *g_args, **g_kw):
            g_kw.update(sampling)
            digest = hashlib.sha256(f"{a.seed}/{current['key']}".encode()).hexdigest()
            torch.manual_seed(int(digest[:15], 16))
            return orig_generate(self, *g_args, **g_kw)

        model_cls.generate = generate

    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "kind": "gate3_diagnostic",
        "purpose": a.purpose,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wrapper_sha256": _sha256(Path(__file__).resolve()),
        "runner": a.runner,
        "runner_sha256": _sha256(TOOLS / a.runner),
        "runner_args": rest,
        "prep_override": a.prep,
        "sort_by_area": a.sort_by_area,
        "ids_file_sha256": _sha256(a.ids_file) if a.ids_file else None,
        "n_ids": len(keep) if keep is not None else None,
        "generation_override": sampling,
        "generation_config_sha256": _sha256(a.generation_config) if a.generation_config else None,
        "seed_rule": "torch.manual_seed(int(sha256(f'{seed}/{dataset}/{id}')[:15], 16)) before each generate()"
        if sampling
        else None,
        "seed": a.seed if sampling else None,
        "note": "run_config.json decoding.max_image_pixels reflects the runner default; prep_override above is what actually ran",
    }
    (out / "diag_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sys.argv = [str(TOOLS / a.runner), *rest]
    mod.main()


if __name__ == "__main__":
    main()
