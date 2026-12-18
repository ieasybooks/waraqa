# Vendored Scorer Provenance

The files in this directory are copied **byte-for-byte unchanged** from upstream repositories so that
Waraqa's evaluation harness reproduces the exact published KITAB-Bench, Misraj-DocOCR / Baseer, and
Nuqta OCR metrics with zero metric drift.

## Source & Pinned Revisions

- **Upstream repository:** `https://github.com/SalahALHaismawi/nuqta-ocr`
- **Pinned commit:** `9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6`
- **Transitive KITAB-Bench upstream (inside `kitab_official.py`):**
  `https://github.com/mbzuai-oryx/KITAB-Bench` @ `06183ebe3c675d93c7974b2fcf12082888a98961` (MIT License;
  TEDS adapted from IBM PubTabNet, Apache-2.0 License).

## Pinned SHA-256 Digests

| Local file | Upstream path | SHA-256 |
|---|---|---|
| `kitab_official.py` | `benchmarks/kitab_official.py` | `0b8b3bc815b3484a90fdb62538e44ec6ba2bd8d6084919afbb3fadb8545de05d` |
| `nuqta_score.py` | `benchmarks/score.py` | `ff7199d05b58e63c6f39cae69ba059cca14d981180f2606274265f16d9b9338e` |
| `nuqta_excluded_ids.json` | `benchmarks/excluded_ids.json` | `ffdfa55a63736db30f2d4f153935755630ffdc89e82e7a29e44342b330043698` |

`tests/test_eval_harness.py` verifies these SHA-256 digests and runs exact acceptance tests against
published prediction files before any new benchmark numbers are accepted.
