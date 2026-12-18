"""Import Salah's 4 SHA-256-verified archival Misraj-DocOCR prediction files with strict provenance.

Each imported directory contains:
  - ``misraj_dococr.jsonl`` (byte-for-byte identical to upstream pinned blob)
  - ``run_config.json`` with ``provenance_kind="verified_archival"``, pinned ``competitor_key``,
    explicit ``upstream_file``, ``source_files_sha256``, ``total_model_bytes``, ``lock_sha256``,
    ``status="complete"``, and ``diagnostic_override=False``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
WARAQA_REPO_CANDIDATES = [
    Path(__file__).resolve().parents[2],
    Path(os.environ.get("WARAQA_EVAL_ROOT", "/nonexistent")) / "waraqa",
]
for cand in WARAQA_REPO_CANDIDATES:
    if (cand / "eval" / "run_waraqa.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        WARAQA_REPO = cand
        break
else:
    raise RuntimeError("Could not locate waraqa repo")

from eval.run_waraqa import atomic_write_json, sha256_file  # noqa: E402

UPSTREAM_COMMIT = "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6"
UPSTREAM_BASE = (
    f"https://raw.githubusercontent.com/SalahALHaismawi/nuqta-ocr/{UPSTREAM_COMMIT}/benchmarks/predictions/misraj_dococr"
)

IMPORTS: list[tuple[str, str, str, str]] = [
    ("nuqta_08b_as_given_archival", "nuqta-0.8b", "as-given", "nuqta-ocr-0.8b_as-given.jsonl"),
    ("nuqta_08b_recommended_archival", "nuqta-0.8b", "recommended", "nuqta-ocr-0.8b_recommended.jsonl"),
    ("nuqta_4b_as_given_archival", "nuqta-4b", "as-given", "nuqta-ocr-4b_as-given.jsonl"),
    ("nuqta_4b_recommended_archival", "nuqta-4b", "recommended", "nuqta-ocr-4b_recommended.jsonl"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock = json.loads((WARAQA_REPO / "eval" / "competitors.lock.json").read_text(encoding="utf-8"))
    lock_sha = sha256_file(lock_path)

    for dir_name, comp_key, variant, upstream_file in IMPORTS:
        comp = comp_lock["competitors"][comp_key]
        expected_sha = str(comp["misraj_archival_reuse"]["file_sha256"][upstream_file]).lower()
        out_dir = args.out_root / dir_name
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "misraj_dococr.jsonl"

        if not dest.is_file() or sha256_file(dest).lower() != expected_sha:
            url = f"{UPSTREAM_BASE}/{upstream_file}"
            print(f"[import] downloading {url} -> {dest}", flush=True)
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            dest.write_bytes(data)

        actual_sha = sha256_file(dest).lower()
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {upstream_file}: got {actual_sha} != {expected_sha}")

        cfg: dict[str, Any] = {
            "provenance_kind": "verified_archival",
            "model_family": "nuqta",
            "competitor_key": comp_key,
            "variant": variant,
            "status": "complete",
            "diagnostic_override": False,
            "upstream_repo": "SalahALHaismawi/nuqta-ocr",
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_file": upstream_file,
            "source_files_sha256": {
                "misraj_dococr.jsonl": {
                    "sha256": actual_sha,
                    "upstream_file": upstream_file,
                }
            },
            "total_model_bytes": int(comp["total_model_bytes"]),
            "lock_sha256": lock_sha,
            "imported_utc": datetime.now(timezone.utc).isoformat(),
            "speed_note": "Archival predictions reused for Misraj-DocOCR accuracy only; never infer speed from archival files.",
        }
        atomic_write_json(out_dir / "run_config.json", cfg)
        print(f"[import] VERIFIED {dir_name}: {actual_sha}", flush=True)


if __name__ == "__main__":
    main()
