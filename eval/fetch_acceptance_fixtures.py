"""Reproducible, SHA-256-verified fetcher for the 5 published-score acceptance test fixtures.

Downloads Salah's 4 published Misraj-DocOCR JSONLs from ``SalahALHaismawi/nuqta-ocr@9274f2a9``
and ``waraqa-v1/`` from ``SalahALHaismawi/Arabic-OCR-benchmark-predictions@85f60922``, verifying
every file against pinned SHA-256 digests before tests run.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

NUQTA_COMMIT = "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6"
NUQTA_MISRAJ_BASE = (
    f"https://raw.githubusercontent.com/SalahALHaismawi/nuqta-ocr/{NUQTA_COMMIT}/benchmarks/predictions/misraj_dococr"
)
MISRAJ_CACHE_DIR = Path.home() / ".cache/review-nuqta/misraj_dococr"
HF_PRED_REPO = "SalahALHaismawi/Arabic-OCR-benchmark-predictions"
HF_PRED_COMMIT = "85f609220fdbd4e843b509730622f153d4d63a59"

PINNED_MISRAJ_SHA256: dict[str, str] = {
    "nuqta-ocr-4b_recommended.jsonl": "0f4c5fb1222c6b2c32d4b4389ee85d3a5c3b89cf7dea1a8d0519a669c43a89a8",
    "nuqta-ocr-4b_as-given.jsonl": "6485908aaa7e00b3fede113937555babc13bdaf15653ebd44737b8b7741253be",
    "nuqta-ocr-0.8b_recommended.jsonl": "92007afdd3b9cbf051eb384e518aec6701e6cec435625ccdfb6d7f5379853104",
    "nuqta-ocr-0.8b_as-given.jsonl": "5bf72fdd86391d3e26f3a5838c2714bd88c0d168e9fb79694e7b5d1fe7061f46",
}

PINNED_WARAQA_V1_SHA256: dict[str, str] = {
    "scores_page.misraj.json": "bc42bf2e6a8fbe52c46ee1badd89d2b87f8919fd57e57cabfebc41680fbcb090",
    "scores_page.kitab.json": "a9b278b04130e7ff091265640fe3e2395ad1f8783f9dbd0f28db8ab7510a25b2",
    "scores_line.kitab.json": "23a4daf16dda9c7863ce7c830f805cdeb82a12066a1a590cf43d28f55acb3590",
    "scores_line-nosplit.kitab.json": "92b9d46070b8520ae2d9903d1601e0f5edd72ee27a8244b244b258508f4d20ad",
    "page/misraj_dococr.jsonl": "e00b262c1e7dc2b2523b20449548a812dad22f790533fb8c4c09f318a49c7057",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {label}: expected {expected}, got {actual}")
    return actual


def fetch_all() -> dict[str, str]:
    MISRAJ_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for fname, expected in PINNED_MISRAJ_SHA256.items():
        dest = MISRAJ_CACHE_DIR / fname
        if not dest.is_file():
            urllib.request.urlretrieve(f"{NUQTA_MISRAJ_BASE}/{fname}", dest)
        digests[fname] = _verify(dest, expected, fname)

    snap = Path(
        snapshot_download(
            HF_PRED_REPO,
            repo_type="dataset",
            revision=HF_PRED_COMMIT,
            allow_patterns=["waraqa-v1/*"],
        )
    )
    w_dir = snap / "waraqa-v1"
    for rel, expected in PINNED_WARAQA_V1_SHA256.items():
        digests[f"waraqa-v1/{rel}"] = _verify(w_dir / rel, expected, f"waraqa-v1/{rel}")
    return digests


if __name__ == "__main__":
    for k, v in fetch_all().items():
        print(f"{k}: {v}")
