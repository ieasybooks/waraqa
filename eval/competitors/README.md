# Competitor runners (as used for `BENCHMARKS.md`)

These are the scripts that produced the competitor, latency and sensitivity runs reported in
[`BENCHMARKS.md`](../../BENCHMARKS.md). Each file is the exact script that ran, except that
machine-specific paths now come from an environment variable or the repository location
([`as_run_path_changes.diff`](as_run_path_changes.diff) shows every changed line, with the old paths
replaced by `<EVAL_ROOT>` / `<REPO>`). [`MANIFEST.md`](MANIFEST.md) lists the SHA-256 of each file as it
ran, which is the `runner_sha256` recorded in every output row and `run_config.json`, and of the
published copy. The byte-identical as-run copies, the per-item outputs and every score file are in the
`benchmarks-2026-12-18` release asset.

| Script | Produced |
|---|---|
| `run_nuqta_gpu.py` | Nuqta-0.8B / 4B, as-given and recommended (transformers BF16, RTX 4070) |
| `run_qari_gpu.py` | Qari-0.4.0 (Qwen3-VL-4B + LoRA, BF16) |
| `run_gemini.py` | Gemini 3.8 Flash (Google AI REST API) |
| `run_tahweel.py` | Tahweel v0.2.0 (Google Drive OCR) |
| `run_tesseract.py`, `bench_libtesseract.py` | Tesseract 5 CLI runs and in-process timing |
| `run_nuqta_gguf_cpu.py` | Nuqta-0.8B-GGUF on CPU (`llama.cpp`) |
| `import_nuqta_archival.py` | Imports Salah's archived vLLM Misraj outputs |
| `pilot_bf16_vram.py`, `stress_8192_nuqta4b.py` | GPU memory pilot and 8,192-token stress test |
| `diag_wrap_v1.py`, `diag_wrap_v2.py`, `diag_wrap_v3.py` | Sensitivity overrides around the frozen runners (versions recorded in each run's `diag_meta.json`) |
| `stage3b_resume.sh`, `gate3_*.sh`, `gate4_qari_sampling.sh` | Detached launchers with idle-host checks and a host-load sidecar |
| `nuqta_upstream/` | `preprocess.py` and `text.py` from `SalahALHaismawi/nuqta-ocr@9274f2a9`, used as is |

## Running

The GPU and CPU runners expect `WARAQA_EVAL_ROOT` to point at a working directory containing `tools/`
(these files), `waraqa/` (a checkout of this repository at the benchmarked commit), `hf_cache/` (used as
`HF_HOME`) and the run output folders, and refuse to run without `HF_HUB_OFFLINE=1` unless told
otherwise. `run_gemini.py` and `run_tahweel.py` run from this repository and take credentials from a
private file or the Tahweel CLI's own sign-in. Pinned model revisions, weight digests and decoding
settings are in [`eval/competitors.lock.json`](../competitors.lock.json).
