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

For densely printed Arabic prose, try `waraqa book.pdf --dense-lines` or `waraqa --page page.png --dense-lines`. When the usual crop is squeezed between nearby lines, padding can leave the text too small for the reader. This option retries uncertain body, matn and sharh lines between two aligned neighbors, using the vertical midpoints without extra padding. It keeps only more confident Arabic readings with at least as many Arabic letters and skips potential running headers at column edges and protected regions. It can retry Arabic prose containing a short number or footnote reference only if the reading preserves the numbers and punctuation in both logical and visual order. The English fallback and initial page layout stay in place. Book-wide rules still use the resulting text, which can affect headings and other roles across pages. The retry also skips honorific ligatures and areas initially flagged as assets, even if a later layout check dismisses the flag.

The gains measured so far were on vocalized hadith editions. This adds recognition work and can still introduce errors, including in individual words on an improved line. Compare a few pages of the edition before processing a book.

For missing lines, try `waraqa book.pdf --recover-lines`. It can restore one or two weak detections between regularly spaced Arabic rows of the same role (body, matn or sharh). If the detector missed a row entirely, it can also read one strip in a gap close to twice the usual spacing. This needs supporting rows in the same column and ink across the strip. Recovery checks for competing detections, conflicting regions and print showing through the paper. The clearest gains so far were on vocalized hadith editions.

Check the result against the scan. Recovery cannot split merged rows and can misread them as one line. It can miss rows near paragraph breaks, margin notes or block edges. Short references and entry numbers are allowed in substantial Arabic prose. Check the digits, especially in footnotes. OCR can miss a marker, and dark show-through can still look like text.

Use `--recover-lines --dense-lines` together when nearby lines also read poorly. The dense retry can use the recovered neighbors to correct the spacing of those crops. Recovery alone leaves existing readings and paragraph starts in place. An inferred row uses the strip as its saved box. For weak detections the saved contours may overlap adjacent lines in PDF selection. Book-wide rules see the resulting text.

For sloping print, try `waraqa book.pdf --deskew-lines`. If at least five broad lines agree on a tilt of roughly 0.8° to 9°, Waraqa rereads eligible Arabic prose and footnotes on a leveled copy. It skips numbered footnotes, number-heavy lines, Latin text, special signs, code and detected assets. As with dense lines, retries must preserve any short references. A replacement needs higher confidence and at least as many Arabic letters. With `--dense-lines`, dense crops take priority below 1.5° and leveled crops take priority on steeper pages. The other retry can still help unchanged lines. `--recover-lines` looks for missing rows in the original page geometry.

The largest measured gains were on artificially rotated print. Small tilts often show little benefit. Handwriting, curved rows and missing detections can still give poor results. Check the output against the scan. Deskewing adds recognition work and can introduce errors. The visible page, line boxes and initial reading order stay in place. PDF selection still uses horizontal rectangles and can reach adjacent rows. Later book-wide rules can respond to the new text.

Use `waraqa --page scan.png --max-image-side 2200` to analyze large scans at a common maximum size. PDF rendering also limits the long side to 2,200 pixels and applies a separate DPI limit. Waraqa makes a grayscale thumbnail before orientation, detection and recognition. The detector also resizes internally, so changing the input scale can change which rows it finds. Shrinking can save time on large crops but can also erase dots and vowels, change reading order or lose whole lines. Check a few pages, especially for tall scans or two-page spreads.

Waraqa still decodes the original image in full. Saved dimensions, boxes and asset crops use the original resolution after orientation. Line boxes are rounded on the analysis grid before enlargement, so a tight limit can shift their edges by several original pixels. Only resized pages use page JSON version 2, which records the analysis grid. Older readers cannot reload these pages. Use `page.layout_page()` for the same geometry used by the renderer when checking whether a line belongs to an asset. Rounding in the original image can change decisions at an edge. Smaller images, PDFs and single-line inputs keep their usual analysis resolution. In mixed books, changed text can affect running headers on other pages.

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

In Python pass `options=PageOptions(dense_lines=True)` to `convert` after importing `PageOptions` from `waraqa.book`. Pass `recover_lines=True` to `PageOptions` to recover missing rows. Use `deskew_lines=True` for the sloping print retry. To limit page image analysis, pass `max_image_side=2200` when constructing `PageOptions`. The cap is off by default.

---

## Benchmarks

Evaluated live across **7 real printed Arabic datasets (140 items)** using identical source images and scoring (**Base CER ↓**, lower is better) — [browse side-by-side visual outputs](https://y22knepl7dg8ocif1z4kr5mliq20ghqo.pastehtml.dev/):

| Dataset | Waraqa v1<br>(`24 MB` CPU) | Gemini 3.8 Flash<br>(Cloud API) | Nuqta-0.8B<br>(`1.8 GB` GPU) | Qari-0.4.0<br>(`4B` GPU) | Tahweel<br>(GDrive API) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Al-Ghayah** *(classical, heavy tashkeel)* | **0.48%** | 6.49%<sup>†</sup> | **0.48%** | 1.26% | 1.10% |
| **Hindawi 30–44** *(modern books)*<sup>‡</sup> | **0.94%** | 58.00%<sup>†</sup> | 2.13% | 18.81% | 1.21% |
| **Seemorg Blind** *(held-out classical)* | 1.94% | 1.61% | **1.27%** | — | — |
| **Misraj-DocOCR** *(mixed real scans)* | **5.35%** | 21.72%<sup>†</sup> | 9.89% | 8.33% | 6.79% |
| **KITAB-PDF** *(complex tables & PDFs)* | 8.80% | **2.79%** | 3.17% | 18.03% | 14.17% |
| **ArabicOCR** *(news text blocks)* | **0.04%** | 0.11% | 2.54% | 9.46% | 0.63% |
| **ISI-PPT** *(presentation slides)* | 1.92% | 34.44%<sup>†</sup> | **1.70%** | 4.88% | 2.29% |

<sub><sup>†</sup> Gemini 3.8 Flash returned empty <code>RECITATION</code> or <code>SAFETY</code> refusals on 15/140 items (1/20 Al-Ghayah, 8/15 Hindawi, 1/15 Misraj, 5/30 ISI-PPT). Excluding refusals: 0.62%, 0.21%, 5.36%, and 17.49% respectively.</sub><br>
<sub><sup>‡</sup> <code>0/15</code> direct 5-gram text overlap with Stage-1 <code>corpus.txt</code>; <code>3/15</code> pages come from other chapters of books sampled in Stage-1 <code>corpus.txt</code>. Removing those <code>3</code> pages gives <code>0.51%</code> base / <code>1.68%</code> strict across <code>12p</code> (<code>4p</code> positively attributed to unsampled books: <code>0.80%</code> / <code>2.70%</code>; <code>8p</code> unattributed in shard 0). See the overlap audit note below.</sub>

<details>
<summary>Full metrics: Strict CER (with tashkeel), extra blind splits &amp; quantization benchmarks</summary>

#### Strict CER (preserving exact printed *tashkeel* & punctuation)

| Dataset | Waraqa v1 | Gemini 3.8 Flash *(no refusals)* | Nuqta-0.8B | Qari-0.4.0 | Tahweel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Al-Ghayah** (`20p`) | 2.13% | 3.96% *(9.27% all)* | **1.88%** | 4.50% | 8.14% |
| **Hindawi 30–44** (`15p`)<sup>‡</sup> | **2.41%** | 2.88% *(58.66% all)* | 3.61% | 22.23% | 4.39% |
| **Seemorg Blind** (`20p`) | 7.86% | 15.96% | **7.29%** | — | — |
| **Misraj-DocOCR** (`15p`) | **13.39%** | 15.39% *(28.16% all)* | 18.07% | 16.27% | 15.65% |
| **KITAB-PDF** (`15p`) | 11.17% | **4.76%** | 4.99% | 19.73% | 16.25% |
| **ArabicOCR** (`25`) | **0.05%** | 0.13% | 2.73% | 13.49% | 0.69% |
| **ISI-PPT** (`30`) | 3.79% | 18.71% *(35.29% all)* | **3.58%** | 6.87% | 4.88% |

#### Extra splits & overlap sensitivity checks (Waraqa v1 vs Tahweel)

- **Hindawi 30–44** (`15p`, `0/15` direct 5-gram matches; `3/15` pages from other chapters of sampled Stage-1 books): `0.94%` base / `2.41%` strict · excl. `3` matched-book pages (`12p` sensitivity check: `4p` positively attributed unsampled books + `8p` unattributed in shard 0): `0.51%` base / `1.68%` strict · positively attributed unsampled-book `4p`: `0.80%` / `2.70%`
- **Hindawi 45–59** (`15p`, `0/15` direct 5-gram matches; `6/15` pages from other chapters of sampled Stage-1 books): `0.22%` base / `1.63%` strict *(Tahweel `0.46%`)* · excl. `6` matched-book pages (`9p` sensitivity check: `5p` positively attributed unsampled books + `4p` unattributed in shard 0): `0.30%` base / `1.78%` strict · positively attributed unsampled-book `5p`: `0.29%` / `2.16%`
- **Hindawi full** (`200p`): `1.14%` base / `3.27%` strict · excl. `4` same-chapter overlapping pages (`196p`): `1.15%` / `3.31%` · zero `base_text` 5-gram matches (`187p`): `1.19%` / `3.36%` · excl. all `50` detected sampled-book pages (incl. short page `0145`) + `5` single-5-gram pages (`145p` sensitivity check): `1.22%` / `3.31%` *(also excl. quotation-match `0096`, `144p`: `1.22%` / `3.31%`)* · **positively attributed unsampled-book `51p` (`0` 5-gram overlap, incl. short page `0008`; `50p` under strict ≥30-9-gram threshold alone): `0.85%` base / `2.81%` strict**
- **KITAB-PDF 15–39** (`25p`): `8.53%` base / `2.16%` median *(Tahweel `10.72%`)*
- **Misraj-DocOCR 15–49** (`35p`): `19.23%` base / `7.67%` median *(Tahweel `22.16%`)*
- **PATS-A01** (`500` lines, 8 fonts): `1.48%` base / `1.82%` strict — **zero `base_text` 5-gram matches across `corpus.txt` and all 20 audited label files (`163` lines): `1.42%` base / `1.75%` strict**

> **Overlap audit note:** Direct text overlap (`base_text` 5-grams), sampled-book provenance overlap, and unresolved upstream attribution are distinct:
> - **Hindawi:** Replaying the original Stage-1 `corpus.txt` (`seed=42`, `354` chapters across `258` books) against upstream Hindawi shard 0 shows `0/15` direct 5-gram matches on `30–44` and `45–59`. Across all `200` pages: `4` pages (`0002`, `0012`, `0115`, `0158`) come from the **exact sampled chapters**; `46` additional pages (`45` via ≥30 9-grams, including `7` ambiguous matches with another candidate upstream book where the exact source edition is uncertain and `3/15` in `30–44` + `6/15` in `45–59`, plus length-aware short page `0145` matching chapter 21 of sampled book `52758494`) match other chapters of sampled books; `5` further pages have a single 5-gram hit (plus quotation-match `0096`). Applying the length-aware short-page rule symmetrically across the remaining `145p` (`1.22%` base / `3.31%` strict) attributes `51p` positively to unsampled Hindawi books (`0.85%` base / `2.81%` strict — including 12-word short page `0008` matching chapter 1 of unsampled book `85864275`, or `50p` at the same rounded `0.85%` / `2.81%` under the strict ≥30-9-gram threshold alone) while `94p` have unresolved upstream book provenance in shard 0 — so `145p` (like `12p` in `30–44` and `9p` in `45–59`) is a sensitivity check rather than a proof of book-level independence for unattributed pages.
> - **Misraj-DocOCR & Seemorg Blind:** Standard Quranic/Basmala/Hadith formulas appear in training; in addition, `misraj_dococr_0000` shares biographical prose overlap with `data/stage3_train/labels.tsv`.
> - **Future builds:** `data/build_corpus.py` ships a tracked compact exclusion digest (`data/benchmark_exclusions.bin.gz`, covering all `444` indexed evaluation files across `data/eval` and `out/vlm_bench`) so clean checkouts enforce exclusion automatically, normalizes Shamela ordinal section prefixes and volume/edition suffixes to exclude entire works across sibling volumes and alternate editions, fails loudly if no exclusion data is available unless `--no-exclude-eval` is passed, and writes an `.exclusions.json` manifest.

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

[Run the synthetic Arabic table benchmark](eval/tables/README.md) to measure table structure, line placement, reading order, recognition and export independently.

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
