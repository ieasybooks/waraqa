# Reproducing the benchmarks

This guide re-scores the published outputs, rebuilds [BENCHMARKS.md](../BENCHMARKS.md), and re-runs each system.
Every dataset and model it uses is public on Hugging Face and needs no sign-in. The commands assume Linux x86-64,
[uv](https://docs.astral.sh/uv/), the `gh` CLI and `jq`; re-running Tesseract also needs Docker.

| Part | Needs | Same result as published? |
|---|---|---|
| Re-score every system from the published outputs | CPU | Yes, every number |
| Rebuild BENCHMARKS.md, the chart and the README section | CPU | Yes, byte for byte |
| Re-run Waraqa | CPU | Yes, byte for byte; INT8 only on a CPU with AVX-VNNI (see step 5) |
| Re-run Tesseract | Docker | Yes, byte for byte |
| Re-run Nuqta and Qari | NVIDIA GPU with 12 GB, CUDA 12.6 | Same models and settings; a different GPU or driver can change some outputs |
| Re-run Nuqta-0.8B-GGUF | CPU, llama.cpp `b13382` | Same models and settings; timing only (100 pages) |
| Re-run Gemini 3.8 Flash | Paid Gemini API key (about $13 for 2,262 pages at the December 2026 price) | No, the cloud model can change |
| Re-run Tahweel | Google account for Google Drive OCR | No, the cloud service can change |
| Speed | The same CPU and GPU | Method only |
| Training-data overlap screen ([CONTAMINATION.md](../CONTAMINATION.md)) | Waraqa's training data, which is not public | No |

## 1. Set up

Every run used commit `03920c5`. Scoring and the report use the current code, so keep both checkouts:

```bash
git clone https://github.com/ieasybooks/waraqa.git
cd waraqa
git worktree add ../waraqa-03920c5 03920c57bfd9389d5ac5b9d358204af5ccfe4758
uv venv --python 3.12
uv pip install -e ".[dev,data,bench]" -c eval/env/cpu.txt
```

[`eval/env/cpu.txt`](env/cpu.txt) and [`eval/env/gpu.txt`](env/gpu.txt) list the exact package versions of the
environments that made the runs. The 16 datasets and the Waraqa models download on first use, about 1.5 GB in all,
to the Hugging Face cache (`HF_HOME`, by default `~/.cache/huggingface`).

## 2. Get the published outputs

The benchmark bundle is attached to the [`v0.1.2` release](https://github.com/ieasybooks/waraqa/releases/tag/v0.1.2).
It holds every output (reference text removed), run record, score file and the scripts that built the report.
Unpack it as `runs/eval_v1`; copy it there rather than linking it, because the README script finds the
repository from its own path.

```bash
mkdir -p runs && cd runs
gh release download v0.1.2 --repo ieasybooks/waraqa --pattern 'waraqa-benchmarks-2026-12-18.*'
tar xzf waraqa-benchmarks-2026-12-18.tar.gz
(cd waraqa-benchmarks-2026-12-18 && sha256sum -c --quiet ../waraqa-benchmarks-2026-12-18.SHA256SUMS)
mv waraqa-benchmarks-2026-12-18 eval_v1
cd ..
```

## 3. Re-score

`runs/eval_v1/step4/scores.log` records the command that made the headline `scores.json`. It takes about
25 minutes on a 6-core Intel i5-8500:

```bash
R=runs/eval_v1
.venv/bin/python eval/score_suite.py $R/waraqa_v1_fp16 $R/nuqta_4b_recommended $R/nuqta_08b_recommended \
  $R/qari_040 $R/tesseract_5_router $R/tahweel $R/gemini_3_8_flash \
  $R/tesseract_5_enlarged_24mp_router $R/tesseract_5_enlarged_24mp_psm6 \
  --headline-models waraqa_v1_fp16 nuqta_4b_recommended nuqta_08b_recommended qari_040 tesseract_5_router \
  tahweel gemini_3_8_flash \
  --contamination $R/contamination_audit.json --teds-jobs 5 --bootstrap 10000 --seed 0 \
  --json $R/step4/scores.json
.venv/bin/python eval/gate3_sensitivity.py --config $R/step4/sensitivity_config.json --out $R/sensitivity_runs.json
.venv/bin/python eval/latency_track.py --config $R/step4/latency_config.json --out $R/latency_track.json
```

The rebuilt files hold the same numbers as the published ones. `scores.json` also records the absolute path
of `eval/cluster_maps.json`, so that one field shows your own path.

Strict scoring checks every row against its run's `run_config.json` and `diag_meta.json`: the runner, model,
decoding settings and fed image size must match, so outputs copied in from another system or setting fail. A
sensitivity run made by wrapping a headline runner (`diag_wrap_v*.py`) writes the same row fields as the
headline run unless it changes the image size, so the scorer cannot tell those rows apart. The bundle's
`SHA256SUMS` file is what ties each published output file to its run.

`bash runs/eval_v1/step4/run_appendix_scoring.sh` re-scores the appendix tables. Its archival step needs Salah's
original Misraj files, because the copies in the release have reference text removed and fail the scorer's
SHA-256 check; re-import the originals with
[`eval/competitors/import_nuqta_archival.py`](competitors/import_nuqta_archival.py) first. The script is kept as
it ran: it prints `exit <code>` after each step and carries on after a failure, leaving that step's old JSON in
place, so check that every step printed `exit 0`.

## 4. Rebuild the report

```bash
bash runs/eval_v1/step4/render_final.sh
cp runs/eval_v1/step4/final/BENCHMARKS.md BENCHMARKS.md
cp runs/eval_v1/step4/final/benchmarks_pareto.svg assets/benchmarks_pareto.svg
.venv/bin/python runs/eval_v1/step4/update_readme.py
git status --short   # prints nothing: BENCHMARKS.md, the chart and README.md are unchanged
```

CONTAMINATION.md is rendered from the saved audit, which needs none of the training sources:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from eval.audit_contamination import count_refusal_finish_reasons, render_contamination_markdown
R = Path("runs/eval_v1")
audit = json.loads((R / "contamination_audit.json").read_text(encoding="utf-8"))
recitation = {"model": "Gemini 3.8 Flash", "datasets": count_refusal_finish_reasons(R / "gemini_3_8_flash")}
Path("CONTAMINATION.md").write_text(render_contamination_markdown(audit, recitation), encoding="utf-8")
PY
git status --short CONTAMINATION.md   # prints nothing
```

## 5. Re-run Waraqa

Run from the `03920c5` worktree, which holds the Waraqa code that made the published runs. The full headline run
took 28 minutes on an Intel i7-14700F:

```bash
cd ../waraqa-03920c5
uv venv --python 3.12
uv pip install -e ".[dev,data,bench]" -c ../waraqa/eval/env/cpu.txt
.venv/bin/python eval/run_waraqa.py --sets all --out runs/eval_v1/waraqa_v1_fp16
.venv/bin/python eval/run_waraqa.py --sets kitab_printed mixed turath --variant int8 --out runs/eval_v1/waraqa_v1_int8
.venv/bin/python eval/run_waraqa.py --sets kitab_printed mixed turath --force-mode page \
  --out runs/eval_v1/waraqa_v1_fixed_page
for mode in line-split line-nosplit; do
  .venv/bin/python eval/run_waraqa.py --sets kitab_printed --force-mode $mode --out runs/eval_v1/waraqa_v1_fixed_${mode//-/_}
done
```

The published runs used an Intel i7-14700F, which has AVX-VNNI. ONNX Runtime computes the INT8 reader differently on
CPUs without it: on an Intel i5-8500 (AVX2 only), 4 of 24 INT8 test items changed by 1 to 150 characters, while
the FP16 and fixed-mode runs matched byte for byte.

`--limit 5` runs only the first five items of each set. To compare a run with the published one:

```bash
.venv/bin/python - runs/eval_v1/waraqa_v1_fp16 ../waraqa/runs/eval_v1/waraqa_v1_fp16 <<'EOF'
import json, pathlib, sys
new, old = map(pathlib.Path, sys.argv[1:])
load = lambda p: {r["id"]: r for r in map(json.loads, p.open(encoding="utf-8"))}
for f in sorted(new.glob("*.jsonl")):
    a, b = load(f), load(old / f.name)
    diff = [i for i, r in a.items() if any(r[k] != b[i].get(k) for k in r if k.startswith("hyp"))]
    print(f.stem, len(a), "items,", len(diff), "different")
EOF
```

## 6. Re-run the other systems

[`eval/competitors/`](competitors/) holds the scripts that ran each system, and
[`eval/competitors/README.md`](competitors/README.md) explains them. Each runner resumes from whatever its `--out`
folder already holds, and the Tesseract and GGUF runners do not check that folder's settings, so give every run a
new, empty folder. Run the commands below from the folder that holds both checkouts (`waraqa` and
`waraqa-03920c5`). The GPU and local CPU runners read from one working folder:

```bash
export WARAQA_EVAL_ROOT=$PWD/eval_root HF_HOME=$PWD/eval_root/hf_cache
mkdir -p $WARAQA_EVAL_ROOT/tools $WARAQA_EVAL_ROOT/runs
ln -s $PWD/waraqa-03920c5 $WARAQA_EVAL_ROOT/waraqa
cp -r waraqa/eval/competitors/. $WARAQA_EVAL_ROOT/tools/
cp waraqa/runs/eval_v1/gpu_weights_sha256.json $WARAQA_EVAL_ROOT/tools/
T=$WARAQA_EVAL_ROOT/tools O=$WARAQA_EVAL_ROOT/runs CPY=$PWD/waraqa-03920c5/.venv/bin/python
```

**Nuqta and Qari** (GPU). Install the GPU environment:

```bash
uv venv --python 3.12 $WARAQA_EVAL_ROOT/venv_gpu
VIRTUAL_ENV=$WARAQA_EVAL_ROOT/venv_gpu uv pip install -r waraqa/eval/env/gpu.txt \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu126
VIRTUAL_ENV=$WARAQA_EVAL_ROOT/venv_gpu uv pip install --no-deps -e $WARAQA_EVAL_ROOT/waraqa
PY=$WARAQA_EVAL_ROOT/venv_gpu/bin/python
```

The runners refuse to download anything while they run (`HF_HUB_OFFLINE=1`), so fill the cache first. Running
`$CPY waraqa-03920c5/eval/run_waraqa.py --sets all --limit 1 --out $O/cache_fill` with this `HF_HOME` caches
every dataset. Then download the models at their pinned revisions, and the six Hub kernels the GPU runs loaded at
the commits recorded as `hub_kernels_resolved` in each GPU `run_config.json`:

```bash
HF=waraqa/.venv/bin/hf
$HF download SalahALHaismawi/Nuqta-Arabic-OCR-0.8B --revision a82bd43ace70f6bc3139a65e671541b6245a7ca6
$HF download SalahALHaismawi/Nuqta-Arabic-OCR-4B --revision fc8aea831e4280bbe6bd34418ad7d4bcd321e516
$HF download NAMAA-Space/Qari-OCR-0.4.0-VL-4B-Instruct --revision aa65b4a46336c6cc608e7da5a015f8e71472a68b
$HF download unsloth/Qwen3-VL-4B-Instruct --revision 252d592b59b0233b226875a44ac135cfa1d3f755
$HF download SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF --revision 65f1372ac46f891145b453606af0659fd87e5913
$PY - waraqa/runs/eval_v1/nuqta_4b_recommended/run_config.json <<'PIN'
import json, os, pathlib, sys
from kernels import install_kernel
pins = json.load(open(sys.argv[1]))["hub_kernels_resolved"]
hub = pathlib.Path(os.environ["HF_HOME"]) / "hub"
for cache_name, refs in pins.items():
    repo_id = cache_name.removeprefix("kernels--").replace("--", "/", 1)
    for ref, commit in refs.items():  # e.g. branch "v2" -> the commit it pointed to during the runs
        install_kernel(repo_id, revision=commit)
        (hub / cache_name / "refs").mkdir(parents=True, exist_ok=True)
        (hub / cache_name / "refs" / ref).write_text(commit)
PIN
export HF_HUB_OFFLINE=1
```

Then run each model on the sets it covered:

```bash
$PY $T/run_nuqta_gpu.py --model nuqta-4b --variant recommended --sets all --out $O/nuqta_4b_recommended
$PY $T/run_nuqta_gpu.py --model nuqta-0.8b --variant recommended --sets all --out $O/nuqta_08b_recommended
$PY $T/run_nuqta_gpu.py --model nuqta-4b --variant as-given --sets kitab_printed mixed turath --out $O/nuqta_4b_as_given
$PY $T/run_nuqta_gpu.py --model nuqta-0.8b --variant as-given --sets kitab_printed mixed turath \
  --out $O/nuqta_08b_as_given
$PY $T/run_qari_gpu.py --sets kitab_printed mixed turath --out $O/qari_040
```

Each run records the kernels it found as `hub_kernels_resolved` in its `run_config.json`. Check that they match
the published run:

```bash
diff <(jq -S .hub_kernels_resolved $O/qari_040/run_config.json) \
  <(jq -S .hub_kernels_resolved waraqa/runs/eval_v1/qari_040/run_config.json) && echo "same kernels"
```

**Tesseract** (Docker). [`tesseract.Dockerfile`](competitors/tesseract.Dockerfile) rebuilds the image the runs
used. The Arabic model comes from `tesseract-ocr/tessdata_best` at the pinned commit:

```bash
docker build -t waraqa-tesseract:5 -f waraqa/eval/competitors/tesseract.Dockerfile waraqa
mkdir -p $WARAQA_EVAL_ROOT/tools/tessdata
curl -L -o $WARAQA_EVAL_ROOT/tools/tessdata/ara.traineddata \
  https://github.com/tesseract-ocr/tessdata_best/raw/9ddc24e750eec0994223a9edc3fcb434a2244f3b/ara.traineddata
echo "ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896  $WARAQA_EVAL_ROOT/tools/tessdata/ara.traineddata" \
  | sha256sum -c
$CPY $T/run_tesseract.py --sets kitab_printed mixed turath --out $O/tesseract_5_router
$CPY $T/run_tesseract.py --mode psm6 --sets kitab_printed mixed turath --out $O/tesseract_5_fixed_psm6
$CPY $T/run_tesseract.py --mode psm7 --sets kitab_synthesizear kitab_patsocr kitab_isippt --out $O/tesseract_5_fixed_psm7
$CPY $T/run_tesseract.py --enlarge-24mp --sets kitab_printed mixed turath --out $O/tesseract_5_enlarged_24mp_router
$CPY $T/run_tesseract.py --enlarge-24mp --mode psm6 --sets kitab_printed mixed turath \
  --out $O/tesseract_5_enlarged_24mp_psm6
```

**Nuqta-0.8B-GGUF** (CPU timing on 100 pages). Unpack the Ubuntu x64 CPU build of
[llama.cpp `b13382`](https://github.com/ggml-org/llama.cpp/releases/tag/b13382) into
`$WARAQA_EVAL_ROOT/tools/llama_b13382/llama-b13382/`, then run each variant into its own folder:

```bash
$CPY $T/run_nuqta_gguf_cpu.py --variant recommended --out $O/nuqta_08b_gguf_cpu_recommended
$CPY $T/run_nuqta_gguf_cpu.py --variant as-given --out $O/nuqta_08b_gguf_cpu_as_given
```

**Gemini 3.8 Flash and Tahweel** run from the main checkout and need your own credentials. The key file holds
only the Gemini API key. Tahweel uses the
[`tahweel-rs` v0.2.0](https://github.com/ieasybooks/tahweel-rs/releases/tag/v0.2.0) Linux x86-64 binary unpacked
into `runs/eval_v1/tools_tahweel_v020/`, and signs in to Google Drive on first use:

```bash
cd waraqa
.venv/bin/python eval/competitors/run_gemini.py --sets kitab_printed mixed turath \
  --api-key-file /path/to/private_key_file --out $O/gemini_3_8_flash
.venv/bin/python eval/competitors/run_tahweel.py --sets kitab_printed mixed turath --out $O/tahweel
```

Score a new run with the step 3 command, giving its folder in place of the published one.

## What stays local

- **Training-data overlap.** [`eval/audit_contamination.py`](audit_contamination.py) compares every test item
  with Waraqa's training sources, which are not published. CONTAMINATION.md lists the SHA-256 of each source it read;
  re-rendering it from the saved audit (step 4) needs none of them.
- **Speed.** [`eval/latency_track.py`](latency_track.py) rebuilds the published speed table from the timed runs.
  New timings depend on your hardware and on other load on the machine.
