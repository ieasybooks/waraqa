# Competitor runners (as used for `BENCHMARKS.md`)

These are the scripts that produced the competitor, latency and sensitivity runs reported in
[`BENCHMARKS.md`](../../BENCHMARKS.md). Each file is the exact script that ran, except that machine-specific
paths now come from an environment variable or the repository location
([`as_run_path_changes.diff`](as_run_path_changes.diff) shows every changed line, with the old paths
replaced by `<EVAL_ROOT>` / `<REPO>`). [`MANIFEST.md`](MANIFEST.md) lists the SHA-256 of each file as it ran
and of the published copy. Runs of `run_nuqta_gpu.py`, `run_qari_gpu.py`, `run_gemini.py` and
`run_tahweel.py` record that as-run hash as `runner_sha256` in their output rows and `run_config.json`, and
the Gate 3 `run_tesseract.py` runs record it in `run_config.json` only; the GGUF and Step 2 Tesseract runs
record only the repository commit (`git_sha`). Sensitivity runs also record the hash of the wrapper or
script that made them in `diag_meta.json`. The byte-identical as-run copies, the per-item outputs and every
score file are in `waraqa-benchmarks-2026-12-18.tar.gz`, attached to the
[`v0.1.2` release](https://github.com/ieasybooks/waraqa/releases/tag/v0.1.2).

Two groups of early runs used earlier script versions that are not included:

- The four 50-page Nuqta acceptance runs (`acceptance_misraj_50/`) used an earlier `run_nuqta_gpu.py`
  (`runner_sha256` `a47f2bdd…`). All 200 of their outputs are identical to the same pages in the full runs
  made with the published version.
- The Step 2 Tesseract router and fixed-PSM runs predate the recorded runner hash. The published
  `run_tesseract.py` reproduced the router run's outputs byte for byte on all 600 KITAB Hindawi and
  Misraj-DocOCR pages it re-ran for the latency track.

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
| `tesseract.Dockerfile` | Rebuilds the `waraqa-tesseract:5` image (written afterwards from the image's layers; not an as-run file) |

## Running

[`eval/REPRODUCE.md`](../REPRODUCE.md) walks through every step, from setup to a re-run of each system.

Each runner resumes from whatever its `--out` folder already holds. The Nuqta, Qari, Gemini and Tahweel runners
refuse a folder whose recorded settings differ; the Tesseract and GGUF runners do not check, so give every run a
new, empty folder.

The GPU and CPU runners expect `WARAQA_EVAL_ROOT` to point at a working directory containing `tools/` (these
files), `waraqa/` (a checkout of this repository at the benchmarked commit), `hf_cache/` (used as `HF_HOME`)
and the run output folders, and refuse to run without `HF_HUB_OFFLINE=1` unless told otherwise. The GPU runs
used the packages in [`eval/env/gpu.txt`](../env/gpu.txt). `run_gemini.py` and `run_tahweel.py` run from
this repository and take credentials from a private file or the Tahweel CLI's own sign-in. Pinned model
revisions, weight digests and decoding settings are in
[`eval/competitors.lock.json`](../competitors.lock.json).

The launchers call the sensitivity wrapper as `tools/diag_wrap.py`: copy the version a run used (recorded as
`wrapper_sha256` in its `diag_meta.json`) to that name. They also expect the GPU weight manifest
(`gpu_weights_sha256.json`) and the ID lists (`ids_*.tsv`, under `sens_v1/` in the release asset) in `tools/`.
The archived Nuqta files in the release asset have reference text removed, so they fail the scorer's
SHA-256 check; to rescore them, re-import Salah's original files with `import_nuqta_archival.py`.
