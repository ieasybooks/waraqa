<div align="center">

# Waraqa

**Fast, offline Arabic OCR for modern and classical (*turath*) printed books — in 24 MB on CPU.**

[![License](https://img.shields.io/badge/License-Apache_2.0-0f766e.svg)](https://github.com/ieasybooks/waraqa/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://github.com/ieasybooks/waraqa/blob/main/pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/waraqa.svg)](https://pypi.org/project/waraqa/)
[![ONNX CPU](https://img.shields.io/badge/Reader-24_MB_ONNX_CPU-18181b.svg)](#models)
[![Hugging Face](https://img.shields.io/badge/Models-ieasybooks--org%2Fwaraqa-f59e0b.svg)](https://huggingface.co/ieasybooks-org/waraqa)

<br />

<img src="https://raw.githubusercontent.com/ieasybooks/waraqa/main/assets/example.png" alt="Classical Arabic book scan converted by Waraqa v1" width="100%" />

</div>

<br />

Waraqa turns scanned Arabic PDFs and text-line images into clean **EPUB**, **Word (`.docx`)**, **Markdown**, **HTML**, **per-page JSONL / TXT**, and **searchable PDF** — running locally on a normal CPU with no GPU, no PyTorch, and no API keys.

- **Tiny & CPU-only:** `24 MB` ONNX line reader (`14 MB` INT8 option; `~224 MB` total when auto-downloading the full-book layout & table models on first PDF run).
- **Fast on normal hardware:** `~80 ms/line` single-thread, or `~2–3 s/page` end-to-end PDF book conversion with `--workers 4`.
- **Faithful to the page:** Keeps printed *tashkeel*, `ي`/`ى`, `ة`/`ه`, `٠-٩`/`0-9`, and Quranic glyphs (`﴾ ﴿ ﷺ`).
- **Whole-book aware:** Understands headings, *matn*, *sharh*, *marginalia*, footnotes, poetry couplets, tables, and rotated pages.
- **Zero refusals or loops:** 100% offline — no cloud `RECITATION`/`SAFETY` blocks and no VLM hallucination loops.

---

## Install

```bash
pip install waraqa
```

<details>
<summary>Install from source with <code>uv</code></summary>

```bash
git clone https://github.com/ieasybooks/waraqa.git
cd waraqa
uv venv && source .venv/bin/activate
uv pip install -e .
```

</details>

---

## Quick Start

### Command Line

```bash
# Convert a scanned PDF -> EPUB, DOCX, Markdown, HTML, JSONL, TXT, searchable PDF
waraqa book.pdf -o out/

# Use multiple CPU cores and keep strict page breaks across DOCX/MD/HTML/EPUB
waraqa book.pdf -o out/ --workers 4 --page-breaks

# Read single text-line images (or add --page for full-page images)
waraqa line.png
```

Useful flags: `--pages 1-20`, `--title "عنوان الكتاب"`, `--page-breaks`, `--page-separator "--- ص {page} ---"`, `--version v1-int8` (14 MB edge model).

### Python

```python
from waraqa import Waraqa

ocr = Waraqa.from_hub("v1")
print(ocr.read("line.png"))
```

```python
from waraqa.book import convert

result = convert("book.pdf", "out/", workers=4, page_breaks=True)
for page in result.pages:
    print(page.page_number, page.parts()["footnotes"])
```

---

## Benchmarks

Evaluated live across **7 real printed Arabic datasets (140 items)** using identical source images and scoring (**Base CER ↓**, lower is better) — [browse side-by-side visual outputs](https://y22knepl7dg8ocif1z4kr5mliq20ghqo.pastehtml.dev/):

| Dataset | Waraqa v1<br>(`24 MB` CPU) | Gemini 3.8 Flash<br>(Cloud API) | Nuqta-0.8B<br>(`1.8 GB` GPU) | Qari-0.4.0<br>(`4B` GPU) | Tahweel<br>(GDrive API) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Al-Ghayah** *(classical, heavy tashkeel)* | **0.48%** | 6.49%<sup>†</sup> | **0.48%** | 1.26% | 1.10% |
| **Hindawi Blind** *(modern books)* | **0.94%** | 58.00%<sup>†</sup> | 2.13% | 18.81% | 1.21% |
| **Seemorg Blind** *(held-out classical)* | 1.94% | 1.61% | **1.27%** | — | — |
| **Misraj-DocOCR** *(mixed real scans)* | **5.35%** | 21.72%<sup>†</sup> | 9.89% | 8.33% | 6.79% |
| **KITAB-PDF** *(complex tables & PDFs)* | 8.80% | **2.79%** | 3.17% | 18.03% | 14.17% |
| **ArabicOCR** *(news text blocks)* | **0.04%** | 0.11% | 2.54% | 9.46% | 0.63% |
| **ISI-PPT** *(presentation slides)* | 1.92% | 34.44%<sup>†</sup> | **1.70%** | 4.88% | 2.29% |

<sub><sup>†</sup> Gemini 3.8 Flash returned empty <code>RECITATION</code> or <code>SAFETY</code> refusals on 15/140 items (1/20 Al-Ghayah, 8/15 Hindawi, 1/15 Misraj, 5/30 ISI-PPT). Excluding refusals: 0.62%, 0.21%, 5.36%, and 17.49% respectively.</sub>

<details>
<summary>Full metrics: Strict CER (with tashkeel), extra blind splits &amp; quantization benchmarks</summary>

#### Strict CER (preserving exact printed *tashkeel* & punctuation)

| Dataset | Waraqa v1 | Gemini 3.8 Flash *(no refusals)* | Nuqta-0.8B | Qari-0.4.0 | Tahweel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Al-Ghayah** (`20p`) | 2.13% | 3.96% *(9.27% all)* | **1.88%** | 4.50% | 8.14% |
| **Hindawi Blind** (`15p`) | **2.41%** | 2.88% *(58.66% all)* | 3.61% | 22.23% | 4.39% |
| **Seemorg Blind** (`20p`) | 7.86% | 15.96% | **7.29%** | — | — |
| **Misraj-DocOCR** (`15p`) | **13.39%** | 15.39% *(28.16% all)* | 18.07% | 16.27% | 15.65% |
| **KITAB-PDF** (`15p`) | 11.17% | **4.76%** | 4.99% | 19.73% | 16.25% |
| **ArabicOCR** (`25`) | **0.05%** | 0.13% | 2.73% | 13.49% | 0.69% |
| **ISI-PPT** (`30`) | 3.79% | 18.71% *(35.29% all)* | **3.58%** | 6.87% | 4.88% |

#### Extra zero-touch blind splits (Waraqa v1 vs Tahweel)

- **Hindawi 45–59** (`15p`, verified 0 corpus overlap): `0.22%` base / `1.63%` strict *(Tahweel `0.46%`)*
- **Hindawi full clean** (`196p`, excluding 4 pages `0002`/`0012`/`0115`/`0158` overlapping the default Stage-1 `corpus.txt`): `1.15%` base / `3.31%` strict *(all `200p`: `1.14%` base / `3.27%` strict)*
- **KITAB-PDF 15–39** (`25p`): `8.53%` base / `2.16%` median *(Tahweel `10.72%`)*
- **Misraj-DocOCR 15–49** (`35p`): `19.23%` base / `7.67%` median *(Tahweel `22.16%`)*
- **PATS-A01** (`500` lines, 8 fonts): `1.48%` base / `1.82%` strict — strictly zero-5-gram-overlap clean subset (`192` lines, excluding shared Hadith passages from Stage-1/real-line splits): `1.52%` base / `1.85%` strict

> **Leakage audit note:** A normalized 5-gram audit across `data/corpus.txt` and all real-line training splits confirmed **0 book overlap** across all 7 main-table datasets (`Al-Ghayah`, `Hindawi Blind 30–44`, `Seemorg Blind`, `Misraj-DocOCR`, `KITAB-PDF`, `ArabicOCR`, `ISI-PPT`) and `Hindawi 45–59` (only standard Quranic/Basmala/Hadith-chain formulas appear in `Seemorg Blind` and `Misraj-DocOCR`). `data/build_corpus.py` now excludes held-out benchmark books and 5-grams automatically and records an `.exclusions.json` manifest.

#### Quantization & Models <a id="models"></a>

| Checkpoint | Size | Al-Ghayah | Hindawi | Seemorg | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `models/v1.onnx` *(FP16 weights, default)* | **24.3 MB** | **0.48%** | **0.94%** | **1.94%** | `0.000%` delta vs FP32, full desktop CPU speed |
| `models/v1-int8.onnx` *(per-tensor QInt8)* | **14.4 MB** | 0.48% | 0.95% | 1.94% | `≤0.01%` delta, `1.06–1.15×` faster single-thread |
| `pytorch/v1.safetensors` *(FP32)* | 47.1 MB | 0.48% | 0.94% | 1.94% | For fine-tuning & research |

</details>

---

## Known Limitations

Waraqa v1 is specialized for **printed Arabic books**. It is currently weaker on:
- **Complex multi-column tables** (`KITAB-PDF`)
- **Heavily watermarked bilingual forms** (e.g., Arabic + French certificates)
- **Handwriting & manuscripts** (trained on printed typography only)

---

## Architecture & Reproducibility

<details>
<summary>How the pipeline works</summary>

- **Line reader (`11.78M` params, `H=64`):** Asymmetric CNN (`8×` vertical, `4×` horizontal) + depthwise Conv1d positional encoding + 6-layer Pre-Norm Transformer (`d=384`, `6` heads) + visual-order CTC (`224` classes) + UAX #9 BiDi reconstruction.
- **Whole-book ONNX models:** PaddleOCR PP-OCRv5 line detector (`lines.onnx`), 20-class Docling Heron *turath* layout detector (`layout.onnx`), SLANet+ table grid (`tables.onnx`), couplet pairing transformer (`couplets.onnx`), and confidence-gated Latin fallback (`english.onnx`).

</details>

<details>
<summary>Reproduce data preparation, training, quantization &amp; evaluation</summary>

```bash
uv pip install -e ".[dev,data,train]"

# 1. Fonts & Arabic text corpus
python data/fetch_fonts.py --out data/fonts --core-only
python data/build_corpus.py --out-corpus data/corpus.txt

# 2. Real-book line alignment (forced alignment + optional PDF/EPUB consensus)
python data/build_real_lines.py seemorg --checkpoint runs/seed.safetensors --pages 1600 --out data/real_seemorg
python data/align_books.py prepare --pdf book.pdf --epub book.epub --reader runs/seed.onnx --work-dir data/work/book1

# 3. Train reader & export compact ONNX checkpoints
python train/reader.py \
  --base v9 --data data/real_seemorg --synth-corpus data/corpus.txt --fonts-dir data/fonts \
  --synth-ratio 0.35 --val-data data/val_lines --d 384 --heads 6 --line-height 64 --amp \
  --out runs/v1/waraqa-fp32.onnx --name v1

python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1.onnx --mode fp16w --version v1
python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1-int8.onnx --mode int8 --version v1-int8

# 4. Evaluate & test
python eval/benchmark.py lines --model runs/v1/v1.onnx --data data/test_lines
ruff check . && ruff format --check . && pytest -q
```

</details>

---

## Credits & License

Apache-2.0 — see [LICENSE](https://github.com/ieasybooks/waraqa/blob/main/LICENSE) and [NOTICE](https://github.com/ieasybooks/waraqa/blob/main/NOTICE).

Built on the architecture and book pipeline of [Ketab OCR](https://github.com/iw4p/ketab-ocr) (Apache-2.0), with [Docling Heron](https://huggingface.co/ds4sd/docling-layout-heron) (Apache-2.0), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0), and [seemorg/books-ocr](https://huggingface.co/datasets/seemorg/books-ocr) (MIT).
