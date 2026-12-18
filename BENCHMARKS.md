# Waraqa Reproducible Benchmarks

All numbers below are generated automatically by `eval/score_suite.py` against pinned Hugging Face
revisions in `eval/datasets.lock.json`, using two vendored, unchanged scorers: KITAB-Bench's official
scorer (`eval/vendor/kitab_official.py`) and Nuqta's implementation of the Misraj-DocOCR / Baseer
metrics (`eval/vendor/nuqta_score.py`; Misraj published no scoring code). Plain exact-letter CER is an
extra metric this harness adds.
Waraqa v1 was run as package version `0.1.2` at commit `03920c5`; later versions may score differently.

Per-item outputs (reference text removed), every `run_config.json`, all score files and the
byte-identical as-run scripts are in the [release asset](https://github.com/ieasybooks/waraqa/releases/tag/v0.1.2); the competitor
runners are in [`eval/competitors/`](eval/competitors/). To re-run or re-score any of it, follow
[`eval/REPRODUCE.md`](eval/REPRODUCE.md).

- **Bolding rule:** Only Holm-Bonferroni-adjusted (`alpha = 0.05`) all-competitor row winners across the
  full powered hypothesis family with `>= 20` independent resampling clusters and 10,000-replicate
  paired cluster bootstrap 95% CIs (seed=0) excluding 0 are bolded.
- **`◇` columns:** committed non-ranked companions (pre-registered diagnostic variants or
  archival upstream files). They are scored with the same recipes but are outside the Holm
  row-winner family and are never bolded.
- **`kitab_khattparagraph` split note:** Uses the official 200-row `train` split only (excluding the
  obsolete `old-00000-of-00001.parquet` split).
- **Waraqa invocation & disclosures:** Frozen geometry-only router (`nuqta.preprocess.is_page`, adopted
  2026-12-16; see `eval/datasets.lock.json`), isolated 1 page per call. Output format follows track
  recipe (`plain_text(include_headers=True)` on KITAB; verbatim shipped `export.markdown` on Misraj /
  KITAB-PDF), symmetric with `nuqta-ocr/benchmarks/run.py`. Under the frozen router, 1/400 Misraj
  items (`train-00000-of-00002:198`, 1600×531, aspect 3.01) routes to the line branch; fixed-mode runs
  appear in the Appendix.

## Headline Summary

> On full machine-printed Arabic benchmarks (KITAB printed 5 sets, `n = 1,750`), Waraqa (`224.1 MB` complete CPU pipeline) achieves **2.22% CER** — **0.38 pp ahead of** Nuqta-4B (`2.60%`, `9.75 GB GPU`; 95% CI [-0.67, -0.12] pp). On handwriting, medieval manuscripts, antique print, and street signs (KITAB out-of-scope 8 sets, `n = 2,010`), Nuqta-4B scores lower (Nuqta-4B `26.13%` vs Waraqa `39.93%`) but the gap is **not statistically significant**; Δ = `+13.79 pp`, 95% CI [-3.62, +25.23] pp.

The verdict compares Waraqa with Nuqta-4B only, the pair fixed before the runs (paired bootstrap p = 0.0033). Waraqa has the lowest KITAB Printed-5 error of all seven systems, but with Holm correction across the 21 row tests that lead is not significant (adjusted p = 0.056), so it is not bolded. The official KITAB macro, which rounds each set's CER to a whole percent before averaging, gives 2.40% vs 2.60%. Most of the lead comes from one set: per set, Waraqa minus Nuqta-4B is -2.01 (ArabicOCR), -0.89 (Hindawi), -0.30 (SynthesizeAr), +0.51 (PATS-OCR), +0.78 (ISI-PPT) points, and without ArabicOCR (50 items) the average is 2.77% vs 2.75%. Waraqa's development checks evaluated every item of ArabicOCR, Hindawi and PATS-OCR, plus 100 of 500 SynthesizeAr items (and 9 more with identical references) and 149 of 500 ISI-PPT items, and 50 Hindawi pages come from books sampled into its training corpus; see [CONTAMINATION.md](CONTAMINATION.md). On the items it never saw during development, it scores 3.59% vs 3.84% for Nuqta-4B on SynthesizeAr and 4.28% vs 3.56% on ISI-PPT.

Out of scope, Waraqa (39.93%) is clearly behind Nuqta-0.8B (17.77%; Δ = +22.15 pp, 95% CI [+20.36, +24.31] pp, p = 0.0001). Nuqta-4B's interval is wide because two of its 2,010 outputs (one on KHATT-Para and one on HistoryAr) repeat until its token limit; with the optional clip rule in Nuqta's scorer, its out-of-scope average is 15.73%.

## Track 1A — Machine-Printed Arabic (KITAB Printed, 5 Sets)

| Dataset | Domain | n | Waraqa v1 (CPU) | Nuqta-0.8B (GPU) | Nuqta-4B (GPU) | Qari-0.4.0 (GPU) | Gemini 3.8 Flash (cloud) | Tahweel (cloud) | Tesseract 5 (CPU) | Tesseract 5, 2.4 MP router ◇ | Tesseract 5, 2.4 MP psm 6 ◇ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KITAB ArabicOCR | Printed news blocks | 50 | **0.03%** | 2.81% | 2.04% | 7.59% | 0.26% | 0.53% | 0.21% | 0.21% | 0.21% |
| KITAB Hindawi | Printed modern books | 200 | 2.03% | 3.45% | 2.92% | 30.80% | 49.52% (86 err) | 3.39% | 30.94% | 11.55% | 10.96% |
| KITAB SynthesizeAr | Printed synthetic lines | 500 | 3.51% | 4.00% | 3.82% | 70.32% | 123.21% (59 err) | 3.71% | 30.00% | 30.00% | 30.00% |
| KITAB PATS-OCR | Printed 8-font lines | 500 | 1.57% | 1.35% | **1.06%** | 3.48% | 79.39% (9 err) | 1.58% | 9.74% | 9.74% | 9.74% |
| KITAB ISI-PPT | Printed slide crops | 500 | 3.96% | 3.53% | **3.18%** | 5.04% | 206.97% (58 err) | 5.01% | 12.82% | 12.82% | 12.82% |
| **5-Set Printed Avg (derived subgroup)** | official, sets rounded to whole % (unrounded) | 1750 | 2.40% (2.22%) | 3.00% (3.03%) | 2.60% (2.60%) | 23.40% (23.44%) | 91.80% (91.87%) | 3.00% (2.84%) | 16.80% (16.74%) | 13.00% (12.86%) | 12.80% (12.75%) |

## Track 1B — Out-of-Scope (Handwriting, Manuscripts, Antique Print, Scene Text, 8 Sets)

| Dataset | Domain | n | Waraqa v1 (CPU) | Nuqta-0.8B (GPU) | Nuqta-4B (GPU) |
| --- | --- | ---: | ---: | ---: | ---: |
| KITAB KHATT | Handwriting lines | 200 | 34.48% | 12.53% | **10.65%** |
| KITAB KHATT-Para (`train`) | Handwriting paragraphs | 200 | 58.09% | 8.31% | 46.50% |
| KITAB OnlineKHATT | Online handwriting | 200 | 33.75% | 12.58% | 13.90% |
| KITAB ADAB | Handwritten words | 200 | 37.94% | 24.06% | 22.28% |
| KITAB Muharaf | Historical handwriting | 200 | 48.98% | 26.63% | 28.41% |
| KITAB HistoryAr | Medieval manuscripts | 200 | 30.10% | 18.87% | 62.40% |
| KITAB HistoricalBooks | Antique print | 10 | 47.80% | 23.66% | 11.55% |
| KITAB EvArEST | Scene text | 800 | 28.26% | 15.55% | 13.38% |
| **8-Set Out-of-Scope Avg (derived)** | official, sets rounded to whole % (unrounded) | 2010 | 39.88% (39.93%) | 18.00% (17.77%) | 26.12% (26.13%) |
| **All-13 Official KITAB-Bench Macro** | official, sets rounded to whole % (unrounded) | 3760 | 25.46% (25.42%) | 12.23% (12.10%) | 17.08% (17.08%) |

## Track 2 — Mixed Real Documents & Complex Tables

| Dataset | Model | n | Baseer CER | TEDS | MARS | Plain Exact-Letter CER (w/ cells) | Plain Median CER | Token-Multiset F1 | Runaways | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Misraj-DocOCR | Waraqa v1 (CPU) | 400 | 23.55% | 38.29 | 59.16 | 19.68% | 11.68% | 77.97% | 2 | 0 |
| Misraj-DocOCR | Nuqta-0.8B (GPU) | 400 | 13.53% | 67.31 | 77.11 | 10.34% | 3.77% | 86.45% | 1 | 0 |
| Misraj-DocOCR | Nuqta-4B (GPU) | 400 | 14.99% | 74.40 | 81.78 | 12.18% | 3.11% | 85.76% | 3 | 0 |
| Misraj-DocOCR | Qari-0.4.0 (GPU) | 400 | 59.09% | 0.00 (0 tables output) | 35.66 ‡ | 50.18% | 9.30% | 61.58% | 36 | 0 |
| Misraj-DocOCR | Gemini 3.8 Flash (cloud) | 400 | 14.72% | 67.59 | 78.53 | 10.94% | 2.31% | 92.40% | 3 | 5 |
| Misraj-DocOCR | Tahweel (cloud) | 400 | 27.44% | 1.41 (3 tables output) | 44.42 ‡ | 20.87% | 8.15% | 89.04% | 1 | 0 |
| Misraj-DocOCR | Tesseract 5 (CPU) | 400 | 31.34% | 1.40 (2 tables output) | 35.59 ‡ | 25.82% | 19.07% | 68.69% | 0 | 0 |
| Misraj-DocOCR | Tesseract 5, 2.4 MP router ◇ | 400 | 31.53% | 1.08 (2 tables output) | 35.09 ‡ | 26.86% | 19.09% | 68.13% | 0 | 0 |
| Misraj-DocOCR | Tesseract 5, 2.4 MP psm 6 ◇ | 400 | 42.20% | 2.21 (13 tables output) | 36.42 ‡ | 36.93% | 24.34% | 63.66% | 18 | 0 |
| KITAB-PDF Reviewed | Waraqa v1 (CPU) | 62 | 23.80% | 54.85 | 69.32 | 19.21% | 9.75% | 84.37% | 0 | 0 |
| KITAB-PDF Reviewed | Nuqta-0.8B (GPU) | 62 | 14.09% | 61.02 | 74.18 | 13.49% | 3.78% | 86.66% | 0 | 0 |
| KITAB-PDF Reviewed | Nuqta-4B (GPU) | 62 | 14.38% | 63.07 | 76.26 | 11.19% | 4.55% | 88.60% | 0 | 0 |
| KITAB-PDF Reviewed | Qari-0.4.0 (GPU) | 62 | 62.71% | 0.00 (0 tables output) | 39.61 ‡ | 24.17% | 10.36% | 80.35% | 4 | 0 |
| KITAB-PDF Reviewed | Gemini 3.8 Flash (cloud) | 62 | 15.66% | 66.29 | 78.25 | 12.50% | 4.48% | 90.73% | 0 | 0 |
| KITAB-PDF Reviewed | Tahweel (cloud) | 62 | 32.03% | 0.00 (0 tables output) | 42.19 ‡ | 17.64% | 11.75% | 88.64% | 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5 (CPU) | 62 | 34.14% | 0.00 (0 tables output) | 36.82 ‡ | 24.61% | 20.95% | 71.36% | 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5, 2.4 MP router ◇ | 62 | 35.06% | 0.30 (1 tables output) | 37.01 ‡ | 25.88% | 23.12% | 72.27% | 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5, 2.4 MP psm 6 ◇ | 62 | 37.18% | 0.44 (1 tables output) | 36.93 ‡ | 28.93% | 29.76% | 68.68% | 0 | 0 |

*‡ Plain-text engine: it outputs page text without table markup, so its TEDS is ~0 by construction
and MARS = (chrF + TEDS) / 2 is about half its text score. Compare these engines on Plain
Exact-Letter CER, Plain Median CER and Token-Multiset F1, not on MARS. The Misraj text chrF also
removes reference tables but keeps an engine's table-cell text, which biases plain-text chrF down.*

## Track 3 — Classical Turath Case Study (`Al-Ghayah-50`, 1 Book)

> **Scope note:** Single classical work (`freococo/ocr_arabic_books`, CC BY-NC-ND 4.0 — retrieved by
> deterministic stride `range(30, 1991, 40)`, never redistributed; all 50 pages come from a v1
> development book and count as 1 book-level cluster). References come from a digital Shamela edition
> (~9.5 harakat / 100 letters), so ONLY **KITAB CER** and **Legacy Base CER** are reported here.

| Model | n | KITAB CER | Legacy Base CER | Page Median CER | Runaways | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Waraqa v1 (CPU) | 50 | 1.07% | 0.25% | 0.81% | 0 | 0 |
| Nuqta-0.8B (GPU) | 50 | 0.63% | 0.25% | 0.19% | 0 | 0 |
| Nuqta-4B (GPU) | 50 | 0.49% | 0.22% | 0.10% | 0 | 0 |
| Qari-0.4.0 (GPU) | 50 | 1.53% | 0.70% | 0.97% | 0 | 0 |
| Gemini 3.8 Flash (cloud) | 50 | 4.76% | 2.57% | 2.14% | 0 | 1 |
| Tahweel (cloud) | 50 | 3.80% | 0.99% | 3.33% | 0 | 0 |
| Tesseract 5 (CPU) | 50 | 6.90% | 3.41% | 6.42% | 0 | 0 |
| Tesseract 5, 2.4 MP router ◇ | 50 | 7.52% | 3.98% | 6.51% | 0 | 0 |
| Tesseract 5, 2.4 MP psm 6 ◇ | 50 | 7.62% | 3.68% | 6.92% | 0 | 0 |

## Long Tails — Output Caps, Runaways, Refusals & Clipped Sensitivity

> The tables above score every output in full, as the upstream KITAB and Baseer recipes do: no loop
> trimming and no clipping. One overlong output (often text that repeats until the token limit) can add
> tens of thousands of edits to a set of short lines, so this section shows how much of each score comes
> from such rows. **Runaways** use the upstream `nuqta_score` rule: an output longer than
> `2 × reference length + 20` characters, whatever its content. **Cap Hits** are rows that stopped at the
> model's output-token limit; the two counts overlap but differ. **Page Median** is the median per-item
> CER. **Clipped** re-scores with the optional clip rule in Nuqta's scorer (`--clip-runaways`, marked not
> official there: each output cut at `2 × reference length + 20` characters). **Answered-only** drops
> refusal and error rows.
> These are diagnostics; ranking and bolding use the headline numbers only.

| Dataset | Model | n | CER | Page Median | Clipped CER | Answered-only CER | Cap Hits | Runaways | Refusals / Errors | Blank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KITAB ArabicOCR | Waraqa v1 (CPU) | 50 | 0.03% | 0.00% | 0.03% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Nuqta-0.8B (GPU) | 50 | 2.81% | 2.74% | 2.81% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Nuqta-4B (GPU) | 50 | 2.04% | 1.93% | 2.04% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Qari-0.4.0 (GPU) | 50 | 7.59% | 7.10% | 7.59% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Gemini 3.8 Flash (cloud) | 50 | 0.26% | 0.00% | 0.26% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Tahweel (cloud) | 50 | 0.53% | 0.28% | 0.53% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Tesseract 5 (CPU) | 50 | 0.21% | 0.13% | 0.21% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Tesseract 5, 2.4 MP router ◇ | 50 | 0.21% | 0.13% | 0.21% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ArabicOCR | Tesseract 5, 2.4 MP psm 6 ◇ | 50 | 0.21% | 0.13% | 0.21% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Waraqa v1 (CPU) | 200 | 2.03% | 1.33% | 2.03% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Nuqta-0.8B (GPU) | 200 | 3.45% | 1.45% | 3.45% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Nuqta-4B (GPU) | 200 | 2.92% | 1.15% | 2.92% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Qari-0.4.0 (GPU) | 200 | 30.80% | 13.29% | 25.92% | = | 17 | 12 | 0 / 0 | 0 |
| KITAB Hindawi | Gemini 3.8 Flash (cloud) | 200 | 49.52% | 5.36% | 49.52% | 2.33% | 0 | 0 | 86 / 86 | 0 |
| KITAB Hindawi | Tahweel (cloud) | 200 | 3.39% | 2.00% | 3.39% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Tesseract 5 (CPU) | 200 | 30.94% | 19.78% | 30.94% | = | 0 | 0 | 0 / 0 | 9 |
| KITAB Hindawi | Tesseract 5, 2.4 MP router ◇ | 200 | 11.55% | 6.50% | 11.55% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Hindawi | Tesseract 5, 2.4 MP psm 6 ◇ | 200 | 10.96% | 5.39% | 10.96% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB SynthesizeAr | Waraqa v1 (CPU) | 500 | 3.51% | 0.00% | 3.51% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB SynthesizeAr | Nuqta-0.8B (GPU) | 500 | 4.00% | 0.00% | 4.00% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB SynthesizeAr | Nuqta-4B (GPU) | 500 | 3.82% | 0.00% | 3.82% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB SynthesizeAr | Qari-0.4.0 (GPU) | 500 | 70.32% | 4.44% | 11.33% | = | 6 | 6 | 0 / 0 | 0 |
| KITAB SynthesizeAr | Gemini 3.8 Flash (cloud) | 500 | 123.21% | 0.00% | 31.45% | 126.88% | 24 | 30 | 59 / 59 | 1 |
| KITAB SynthesizeAr | Tahweel (cloud) | 500 | 3.71% | 0.00% | 3.71% | = | 0 | 0 | 0 / 0 | 5 |
| KITAB SynthesizeAr | Tesseract 5 (CPU) | 500 | 30.00% | 14.29% | 30.00% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB SynthesizeAr | Tesseract 5, 2.4 MP router ◇ | 500 | 30.00% | 14.29% | 30.00% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB SynthesizeAr | Tesseract 5, 2.4 MP psm 6 ◇ | 500 | 30.00% | 14.29% | 30.00% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB PATS-OCR | Waraqa v1 (CPU) | 500 | 1.57% | 0.00% | 1.57% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB PATS-OCR | Nuqta-0.8B (GPU) | 500 | 1.35% | 0.00% | 1.35% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB PATS-OCR | Nuqta-4B (GPU) | 500 | 1.06% | 0.00% | 1.06% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB PATS-OCR | Qari-0.4.0 (GPU) | 500 | 3.48% | 1.16% | 3.48% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB PATS-OCR | Gemini 3.8 Flash (cloud) | 500 | 79.39% | 1.19% | 11.37% | 79.05% | 6 | 7 | 9 / 9 | 0 |
| KITAB PATS-OCR | Tahweel (cloud) | 500 | 1.58% | 0.00% | 1.58% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB PATS-OCR | Tesseract 5 (CPU) | 500 | 9.74% | 2.35% | 9.74% | = | 0 | 0 | 0 / 0 | 6 |
| KITAB PATS-OCR | Tesseract 5, 2.4 MP router ◇ | 500 | 9.74% | 2.35% | 9.74% | = | 0 | 0 | 0 / 0 | 6 |
| KITAB PATS-OCR | Tesseract 5, 2.4 MP psm 6 ◇ | 500 | 9.74% | 2.35% | 9.74% | = | 0 | 0 | 0 / 0 | 6 |
| KITAB ISI-PPT | Waraqa v1 (CPU) | 500 | 3.96% | 0.00% | 3.96% | = | 0 | 0 | 0 / 0 | 2 |
| KITAB ISI-PPT | Nuqta-0.8B (GPU) | 500 | 3.53% | 0.00% | 3.53% | = | 0 | 0 | 0 / 0 | 3 |
| KITAB ISI-PPT | Nuqta-4B (GPU) | 500 | 3.18% | 0.00% | 3.18% | = | 0 | 0 | 0 / 0 | 3 |
| KITAB ISI-PPT | Qari-0.4.0 (GPU) | 500 | 5.04% | 1.75% | 5.04% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB ISI-PPT | Gemini 3.8 Flash (cloud) | 500 | 206.97% | 0.00% | 27.42% | 229.48% | 1 | 5 | 58 / 58 | 2 |
| KITAB ISI-PPT | Tahweel (cloud) | 500 | 5.01% | 0.00% | 5.01% | = | 0 | 0 | 0 / 0 | 13 |
| KITAB ISI-PPT | Tesseract 5 (CPU) | 500 | 12.82% | 3.57% | 12.82% | = | 0 | 0 | 0 / 0 | 4 |
| KITAB ISI-PPT | Tesseract 5, 2.4 MP router ◇ | 500 | 12.82% | 3.57% | 12.82% | = | 0 | 0 | 0 / 0 | 4 |
| KITAB ISI-PPT | Tesseract 5, 2.4 MP psm 6 ◇ | 500 | 12.82% | 3.57% | 12.82% | = | 0 | 0 | 0 / 0 | 4 |
| KITAB KHATT | Waraqa v1 (CPU) | 200 | 34.48% | 35.10% | 34.48% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB KHATT | Nuqta-0.8B (GPU) | 200 | 12.53% | 10.00% | 12.53% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB KHATT | Nuqta-4B (GPU) | 200 | 10.65% | 8.58% | 10.65% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB KHATT-Para (`train`) | Waraqa v1 (CPU) | 200 | 58.09% | 54.82% | 58.09% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB KHATT-Para (`train`) | Nuqta-0.8B (GPU) | 200 | 8.31% | 6.65% | 8.31% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB KHATT-Para (`train`) | Nuqta-4B (GPU) | 200 | 46.50% | 5.55% | 7.24% | = | 1 | 1 | 0 / 0 | 0 |
| KITAB OnlineKHATT | Waraqa v1 (CPU) | 200 | 33.75% | 33.33% | 33.75% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB OnlineKHATT | Nuqta-0.8B (GPU) | 200 | 12.58% | 10.23% | 12.58% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB OnlineKHATT | Nuqta-4B (GPU) | 200 | 13.90% | 12.50% | 13.90% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ADAB | Waraqa v1 (CPU) | 200 | 37.94% | 37.50% | 37.94% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ADAB | Nuqta-0.8B (GPU) | 200 | 24.06% | 20.00% | 24.06% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB ADAB | Nuqta-4B (GPU) | 200 | 22.28% | 20.00% | 22.28% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB Muharaf | Waraqa v1 (CPU) | 200 | 48.98% | 50.00% | 48.98% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB Muharaf | Nuqta-0.8B (GPU) | 200 | 26.63% | 21.63% | 26.63% | = | 0 | 0 | 0 / 0 | 1 |
| KITAB Muharaf | Nuqta-4B (GPU) | 200 | 28.41% | 24.21% | 28.41% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB HistoryAr | Waraqa v1 (CPU) | 200 | 30.10% | 27.64% | 30.10% | = | 0 | 0 | 0 / 0 | 7 |
| KITAB HistoryAr | Nuqta-0.8B (GPU) | 200 | 18.87% | 18.25% | 18.87% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB HistoryAr | Nuqta-4B (GPU) | 200 | 62.40% | 16.35% | 18.42% | = | 1 | 1 | 0 / 0 | 0 |
| KITAB HistoricalBooks | Waraqa v1 (CPU) | 10 | 47.80% | 35.11% | 47.80% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB HistoricalBooks | Nuqta-0.8B (GPU) | 10 | 23.66% | 21.87% | 23.66% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB HistoricalBooks | Nuqta-4B (GPU) | 10 | 11.55% | 10.76% | 11.55% | = | 0 | 0 | 0 / 0 | 0 |
| KITAB EvArEST | Waraqa v1 (CPU) | 800 | 28.26% | 0.00% | 28.26% | = | 0 | 0 | 0 / 0 | 10 |
| KITAB EvArEST | Nuqta-0.8B (GPU) | 800 | 15.55% | 0.00% | 15.55% | = | 0 | 0 | 0 / 0 | 2 |
| KITAB EvArEST | Nuqta-4B (GPU) | 800 | 13.38% | 0.00% | 13.38% | = | 0 | 0 | 0 / 0 | 0 |
| Misraj-DocOCR | Waraqa v1 (CPU) | 400 | 23.55% | 14.70% | 23.53% (MARS 59.16) | = | 0 | 2 | 0 / 0 | 1 |
| Misraj-DocOCR | Nuqta-0.8B (GPU) | 400 | 13.53% | 5.00% | 13.46% (MARS 77.11) | = | 0 | 1 | 0 / 0 | 0 |
| Misraj-DocOCR | Nuqta-4B (GPU) | 400 | 14.99% | 4.41% | 11.67% (MARS 82.06) | = | 2 | 3 | 0 / 0 | 0 |
| Misraj-DocOCR | Qari-0.4.0 (GPU) | 400 | 59.09% | 11.71% | 42.68% (MARS 36.81) | = | 56 | 36 | 0 / 0 | 0 |
| Misraj-DocOCR | Gemini 3.8 Flash (cloud) | 400 | 14.72% | 3.84% | 12.98% (MARS 78.71) | 13.48% | 1 | 3 | 5 / 5 | 0 |
| Misraj-DocOCR | Tahweel (cloud) | 400 | 27.44% | 9.63% | 27.44% (MARS 44.42) | = | 0 | 1 | 0 / 0 | 0 |
| Misraj-DocOCR | Tesseract 5 (CPU) | 400 | 31.34% | 21.54% | 31.34% (MARS 35.59) | = | 0 | 0 | 0 / 0 | 6 |
| Misraj-DocOCR | Tesseract 5, 2.4 MP router ◇ | 400 | 31.53% | 21.28% | 31.53% (MARS 35.09) | = | 0 | 0 | 0 / 0 | 7 |
| Misraj-DocOCR | Tesseract 5, 2.4 MP psm 6 ◇ | 400 | 42.20% | 26.53% | 40.15% (MARS 36.50) | = | 0 | 18 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Waraqa v1 (CPU) | 62 | 23.80% | 15.11% | 23.80% (MARS 69.32) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Nuqta-0.8B (GPU) | 62 | 14.09% | 5.60% | 14.09% (MARS 74.18) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Nuqta-4B (GPU) | 62 | 14.38% | 5.99% | 14.38% (MARS 76.26) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Qari-0.4.0 (GPU) | 62 | 62.71% | 18.22% | 44.62% (MARS 40.84) | = | 6 | 4 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Gemini 3.8 Flash (cloud) | 62 | 15.66% | 5.90% | 15.66% (MARS 78.25) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Tahweel (cloud) | 62 | 32.03% | 18.00% | 32.03% (MARS 42.19) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5 (CPU) | 62 | 34.14% | 27.30% | 34.14% (MARS 36.82) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5, 2.4 MP router ◇ | 62 | 35.06% | 28.77% | 35.06% (MARS 37.01) | = | 0 | 0 | 0 / 0 | 0 |
| KITAB-PDF Reviewed | Tesseract 5, 2.4 MP psm 6 ◇ | 62 | 37.18% | 35.16% | 37.18% (MARS 36.93) | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Waraqa v1 (CPU) | 50 | 1.07% | 0.81% | 1.07% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Nuqta-0.8B (GPU) | 50 | 0.63% | 0.19% | 0.63% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Nuqta-4B (GPU) | 50 | 0.49% | 0.10% | 0.49% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Qari-0.4.0 (GPU) | 50 | 1.53% | 0.97% | 1.53% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Gemini 3.8 Flash (cloud) | 50 | 4.76% | 2.14% | 4.76% | 2.48% | 0 | 0 | 1 / 1 | 0 |
| Al-Ghayah-50 (1 book) | Tahweel (cloud) | 50 | 3.80% | 3.33% | 3.80% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Tesseract 5 (CPU) | 50 | 6.90% | 6.42% | 6.90% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Tesseract 5, 2.4 MP router ◇ | 50 | 7.52% | 6.51% | 7.52% | = | 0 | 0 | 0 / 0 | 0 |
| Al-Ghayah-50 (1 book) | Tesseract 5, 2.4 MP psm 6 ◇ | 50 | 7.62% | 6.92% | 7.62% | = | 0 | 0 | 0 / 0 | 0 |

**KITAB macros, official / clipped (unrounded):**

| Model | Printed-5 | Out-of-scope-8 | All-13 |
|---|---:|---:|---:|
| Waraqa v1 (CPU) | 2.22% / 2.22% | 39.93% / 39.93% | 25.42% / 25.42% |
| Nuqta-0.8B (GPU) | 3.03% / 3.03% | 17.77% / 17.77% | 12.10% / 12.10% |
| Nuqta-4B (GPU) | 2.60% / 2.60% | 26.13% / 15.73% | 17.08% / 10.68% |
| Qari-0.4.0 (GPU) | 23.44% / 10.67% | — / — | — / — |
| Gemini 3.8 Flash (cloud) | 91.87% / 24.00% | — / — | — / — |
| Tahweel (cloud) | 2.84% / 2.84% | — / — | — / — |
| Tesseract 5 (CPU) | 16.74% / 16.74% | — / — | — / — |
| Tesseract 5, 2.4 MP router ◇ | 12.86% / 12.86% | — / — | — / — |
| Tesseract 5, 2.4 MP psm 6 ◇ | 12.75% / 12.75% | — / — | — / — |

*`=` no refusal or error rows, so answered-only equals the headline CER.*

## Sensitivity — Nuqta Enlargement Rule (Library-Wide vs Published Hindawi-Only)

> Our pre-registered Nuqta "recommended" runs apply `nuqta.preprocess.prepare(enlarge_pages=True)` to
> every page-shaped image. Salah's published KITAB numbers enlarge KITAB Hindawi pages only. The
> published rule is rebuilt here from the as-given outputs (identical inputs elsewhere), plus a diagnostic
> as-given run on the 31 out-of-scope images the library rule enlarges. Only sets where the two rules
> differ are listed.

| KITAB set | Images treated differently | Nuqta-0.8B: library rule (headline) | Nuqta-0.8B: Hindawi-only (published) | Nuqta-4B: library rule (headline) | Nuqta-4B: Hindawi-only (published) |
|---|---:|---:|---:|---:|---:|
| `kitab_hindawi` | 0 | 3.45% | 3.45% | 2.92% | 2.92% |
| `kitab_khatt` | 8 | 12.53% | 12.60% | 10.65% | 10.70% |
| `kitab_khattparagraph` | 6 | 8.31% | 8.30% | 46.50% | 46.52% |
| `kitab_historyar` | 3 | 18.87% | 18.84% | 62.40% | 18.03% |
| `kitab_historicalbooks` | 10 | 23.66% | 17.35% | 11.55% | 12.38% |
| `kitab_evarest` | 4 | 15.55% | 15.39% | 13.38% | 13.35% |
| **Printed-5 macro** (unrounded) |  | 3.03% | 3.03% | 2.60% | 2.60% |
| **Out-of-scope-8 macro** (unrounded) |  | 17.77% | 16.97% | 26.13% | 20.70% |
| **All-13 macro** (unrounded) |  | 12.10% | 11.61% | 17.08% | 13.74% |

*Headline tables keep the pre-registered library-wide rule. Runaway outputs are counted in full in both columns (see the Long Tails section for clipped scores).*

## Sensitivity — Qari-0.4.0 With Hindawi Page Enlargement

> Headline Qari runs feed images at native size (external 2.4 MP cap only). KITAB Hindawi pages are
> 612×792 renders, below Qari's card advice of 300+ DPI scans. This diagnostic re-runs all 200 Hindawi pages
> with Nuqta's 2.4 MP page enlargement, the same rule the enlarged Tesseract variants received.

| Dataset | Pages compared (done / planned) | CER headline → diagnostic | Page median | Cap hits | MARS (compared pages) | Full-set CER / MARS with diagnostic rows |
|---|---:|---:|---:|---:|---:|---:|
| `kitab_hindawi` | 200 / 200 | 30.80% → 13.15% | 13.29% → 3.59% | 17 → 4 | — | 30.80% → 13.15% |

*Headline tables keep the pre-registered native-size Qari run.*

## Sensitivity — Qari-0.4.0 Without the External 2.4 MP Cap

> The headline harness shrinks pages above 2.4 MP for every GPU model (Nuqta's `plain()` rule). For Qari this
> shrank 202 pages. This diagnostic re-runs exactly those pages at full size, smallest first, on the same 12 GB GPU.

| Dataset | Pages compared (done / planned) | CER headline → diagnostic | Page median | Cap hits | MARS (compared pages) | Full-set CER / MARS with diagnostic rows |
|---|---:|---:|---:|---:|---:|---:|
| `misraj_dococr` | 135 / 145 (+10 failed: image-token mismatch in the transformers processor path at full size; headline output kept) | 62.04% → 60.35% | 12.86% → 12.16% | 22 → 19 | 35.76 → 36.27 | 59.09% → 58.49% / 35.66 → 35.84 |
| `kitab_pdf2md_reviewed` | 57 / 57 | 44.30% → 45.49% | 18.32% → 19.61% | 4 → 3 | 41.17 → 40.54 | 62.71% → 63.83% / 39.61 → 39.04 |

*MARS on the re-run pages uses only those pages' tables; Qari outputs no tables in either run, so TEDS stays 0.*

*10 Misraj pages (5.5–26 MP) fail at full size with an image-token count mismatch in the transformers 5.27.1 Qwen3-VL processing path (the input is truncated at about 5,120 tokens; the source of that limit was not traced, and Qari's tokenizer allows 262,144). The effective full-size limit in this setup is therefore about 5.2 MP. Those pages keep their capped headline output in the full-set column and are excluded from the compared-page columns.*

## Sensitivity — Nuqta-4B on Misraj: One Page Under transformers vs Salah's vLLM Output

> Our Nuqta-4B recommended run (transformers, BF16) repeats text until the 8,192-token limit on Misraj page
> `train-00001-of-00002:325` (19,777 characters); Salah's archived vLLM output for the same page is 2,346
> characters. This table swaps in his output for that one page only; his full archived file is in the Appendix.

| Dataset | Pages compared (done / planned) | CER headline → diagnostic | Page median | Cap hits | MARS (compared pages) | Full-set CER / MARS with diagnostic rows |
|---|---:|---:|---:|---:|---:|---:|
| `misraj_dococr` | 1 / 1 | 746.99% → 24.24% | 746.99% → 24.24% | 1 → unknown | — | 14.99% → 11.59% / 81.78 → 82.07 |

*Headline tables keep our own run. The 50-page acceptance check matched his vLLM outputs closely (see §2 of the pre-registration); this page is outside that subset.*

## Sensitivity — Gemini 3.8 Flash With a 65,536-Token Output Limit on Its Cut-Off Rows

> Gemini's output limit counts its thinking tokens. Its headline run used an 8,192-token limit, which stopped 32
> rows (30 of them mid-thought); one more row (`kitab_synthesizear:136`) ended with finish reason `STOP` and no
> output after 7,862 thinking tokens, for a reason we could not confirm. These 33 requests were re-sent unchanged
> except for a 65,536-token limit (the API default; cost $0.88). Refusals in the re-run are scored as empty
> outputs, exactly as in the headline run.

| Dataset | Pages compared (done / planned) | CER headline → diagnostic | Page median | Cap hits | MARS (compared pages) | Full-set CER / MARS with diagnostic rows |
|---|---:|---:|---:|---:|---:|---:|
| `kitab_isippt` | 1 / 1 | 16440.00% → 60.00% | 16440.00% → 60.00% | 1 → 0 | — | 206.97% → 202.89% |
| `kitab_patsocr` | 6 / 6 | 4706.53% → 10.89% | 949.71% → 4.77% | 6 → 0 | — | 79.39% → 20.82% |
| `kitab_synthesizear` | 25 / 25 | 2129.27% → 6.47% | 2041.46% → 0.00% | 24 → 0 | — | 123.21% → 25.02% |
| `misraj_dococr` | 1 / 1 | 531.43% → 4.63% | 531.43% → 4.63% | 1 → 0 | — | 14.72% → 12.37% / 78.53 → 78.91 |
| **Macro over 5 sets** (unrounded) |  |  |  |  |  | 91.87% → 59.70% |

*Headline tables keep the pre-registered limits: 8,192 tokens for Gemini and Nuqta and 2,048 for Qari (as on its card). Nuqta's and Qari's limits count visible text only.*

## Sensitivity — Qari-0.4.0 With Its Model Card's Sampling Settings

> The headline harness decodes Nuqta and Qari greedily (Gemini uses the API's default sampling). Qari's card calls
> `generate(max_new_tokens=2048)`, which inherits the base model's sampling settings (temperature 0.7, top_p 0.8,
> top_k 20, repetition penalty 1.0). This diagnostic re-runs all 2,262 headline items with those settings and a
> fixed seed per item.

| Dataset | Pages compared (done / planned) | CER headline → diagnostic | Page median | Cap hits | MARS (compared pages) | Full-set CER / MARS with diagnostic rows |
|---|---:|---:|---:|---:|---:|---:|
| `kitab_arabicocr` | 50 / 50 | 7.59% → 7.96% | 7.10% → 7.60% | 0 → 0 | — | 7.59% → 7.96% |
| `kitab_hindawi` | 200 / 200 | 30.80% → 31.41% | 13.29% → 14.42% | 17 → 14 | — | 30.80% → 31.41% |
| `kitab_synthesizear` | 500 / 500 | 70.32% → 51.55% | 4.44% → 4.88% | 6 → 2 | — | 70.32% → 51.55% |
| `kitab_patsocr` | 500 / 500 | 3.48% → 7.81% | 1.16% → 1.16% | 0 → 1 | — | 3.48% → 7.81% |
| `kitab_isippt` | 500 / 500 | 5.04% → 10.26% | 1.75% → 2.06% | 0 → 1 | — | 5.04% → 10.26% |
| `misraj_dococr` | 400 / 400 | 59.09% → 52.94% | 11.71% → 12.09% | 56 → 46 | 35.66 → 36.57 | 59.09% → 52.94% / 35.66 → 36.57 |
| `kitab_pdf2md_reviewed` | 62 / 62 | 62.71% → 59.92% | 18.22% → 18.56% | 6 → 7 | 39.61 → 38.79 | 62.71% → 59.92% / 39.61 → 38.79 |
| `al_ghayah_50` | 50 / 50 | 1.53% → 1.62% | 0.97% → 1.17% | 0 → 0 | — | 1.53% → 1.62% |
| **Macro over 5 sets** (unrounded) |  |  |  |  |  | 23.44% → 21.80% |

*Headline tables keep greedy decoding for Nuqta and Qari, as pre-registered. Sampling makes each output depend on its seed; the run's diag_meta.json records the seed and the rule that derives each item's seed from it. The wrapper overrides decoding inside `generate()`, so this run's run_config.json and each row's decoding_sha256 still describe the runner's greedy settings; the `generation_override` in diag_meta.json is what actually ran.*

## Speed — Controlled Latency Track

> Every local system (except rows marked as Step 2 runs) was re-timed on the same 100 frozen IDs (`kitab_hindawi[:50]`, `misraj_dococr[:50]`) in one idle session on
> `main-pc` (Intel Core i7-14700F + NVIDIA GeForce RTX 4070 12 GB; 2026-12-18T01:36:44Z →
> 2026-12-18T05:19:57Z; max 1-min load 8.13,
> 0 samples with another heavy job running). Each re-timed output
> was compared with the full benchmark run; identical outputs show the timing run measured the same
> computation. Times cover each runner's own image handling and inference at batch size 1, with two
> exceptions: Tesseract rows exclude writing the PNG file the CLI reads, and GGUF rows time only the HTTP
> request to `llama-server` (resizing and encoding excluded). They are not batched-server throughput. CPU
> and GPU rows are different hardware and are not a like-for-like speed race.

| System | Hardware | n | Median s/page `kitab_hindawi` | Median s/page `misraj_dococr` | Median s/page (all) | p90 s/page (all) | Outputs identical to full run | Host load at start / max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Waraqa v1 FP16 | CPU (i7-14700F), 4 ONNX intra-op threads | 100 | 1.013 | 1.477 | 1.211 | 1.802 | 100/100 | 0.05 / 8.13 |
| Waraqa v1 INT8 (appendix) | CPU (i7-14700F), 4 ONNX intra-op threads | 100 | 0.869 | 1.256 | 1.033 | 1.513 | 100/100 | 0.03 / 7.54 |
| Tesseract 5 (router) | CPU (i7-14700F), 4 threads, CLI per image | 100 | 0.373 | 0.677 | 0.400 | 0.985 | 100/100 | 0.19 / 2.12 |
| Tesseract 5 (2.4 MP router) ◇ | CPU (i7-14700F), 4 threads, CLI per image | 100 | 0.612 | 0.799 | 0.627 | 1.148 | 100/100 | 1.62 / 2.36 |
| Nuqta-0.8B-GGUF Q8_0 (as-given) (Step 2 run) | CPU (i7-14700F), 4 threads, llama.cpp | 100 | 15.897 | 25.918 | 18.053 | 31.994 | n/a (timing run is the benchmark run) | 2.78 / 4.08 |
| Nuqta-0.8B-GGUF Q8_0 (recommended) (Step 2 run) | CPU (i7-14700F), 4 threads, llama.cpp | 100 | 34.571 | 38.879 | 35.057 | 43.347 | n/a (timing run is the benchmark run) | 3.86 / 4.10 |
| Nuqta-0.8B (recommended) | GPU (RTX 4070 12 GB), BF16 | 100 | 3.756 | 5.972 | 3.991 | 8.186 | 100/100 | 0.03 / 1.28 |
| Nuqta-0.8B (as-given) | GPU (RTX 4070 12 GB), BF16 | 100 | 3.883 | 5.852 | 4.442 | 8.220 | 100/100 | 1.06 / 2.29 |
| Nuqta-4B (recommended) | GPU (RTX 4070 12 GB), BF16 | 100 | 7.555 | 11.641 | 8.144 | 16.202 | 100/100 | 1.03 / 1.66 |
| Nuqta-4B (as-given) | GPU (RTX 4070 12 GB), BF16 | 100 | 7.025 | 10.961 | 7.446 | 16.369 | 100/100 | 1.07 / 1.47 |
| Qari-0.4.0 | GPU (RTX 4070 12 GB), BF16 | 100 | 8.578 | 11.938 | 9.446 | 31.424 | 100/100 | 1.00 / 1.21 |

*Host load is the 1-minute load average from a 15-second sidecar (Step 2 GGUF rows: per-row). Each timed job started on an idle host; the maximum includes the timed job's own threads (Waraqa runs several ONNX/OpenCV thread pools).*

*GPU rows run transformers 5.27.1 in exact BF16 at batch size 1 with the pinned Hub kernels; Nuqta's own published speed figures use batched vLLM serving and are not comparable to these.*

*The Nuqta-0.8B-GGUF rows are the Step 2 CPU timing run on the same 100 IDs (per-row host load, logged after each request, so its "at start" value is the load after the first page). They were not re-timed in this session and have no separate full run to compare against.*

*Per-row times stored in the full benchmark runs are not used for speed anywhere: the as-given Nuqta runs and part of the Nuqta-4B recommended run overlapped another heavy job on the host (see EVAL_DEVIATIONS_AND_PREREG.md).*

### Cloud services (not comparable to local latency)

| Service | Items | Median s/item (as logged) | What the time measures | Est. cost / 1k items | Pricing source |
|---|---:|---:|---|---:|---|
| Gemini 3.8 Flash (thinking LOW) | 2262 | 5.303 | wall time per request with 8 requests in flight, including network, queueing, thinking and any retry back-off | $5.71 (intro until 2026-12-31) / $11.42 (standard from 2027-01-01) | [Gemini API pricing](https://aistudio.google.com/docs/pricing), read 2026-12-18; RECITATION rows unbilled per the [billing FAQ](https://aistudio.google.com/docs/billing#am-i-charged-for-failed-requests) |
| Tahweel v0.2.0 (Google Drive OCR) | 2262 | 0.637 | throughput, not latency: each chunk's wall time divided by its image count (chunks of up to 40 images run one after another, 8 concurrent Drive operations inside a chunk) | $0 (Drive API quota) | Google Drive API (no per-request charge within quota) |

*Cloud times depend on the network, the provider's load and the concurrency used, so they are not comparable to the local rows or to each other.*

*Tahweel's lock lists a service-account recognizer first; this run used its `drive-oauth` fallback because only an OAuth token was configured on the benchmark host. Both call the same Drive OCR.*

## Sensitivity Checks (Never-Seen & Unflagged-by-Available-Screens Subsets)

> Note: `dev_ids.json` applies to Waraqa v1 only (`exact_normalized_reference_duplicates` grouping).
> `kitab_arabicocr`, `kitab_hindawi`, `kitab_patsocr`, `kitab_historicalbooks`, and `al_ghayah_50`
> have 0 never-seen items, so a Printed-5 never-seen aggregate is not applicable. `*` denotes
> datasets with unresolved training-source provenance (for Nuqta or Waraqa); `†` denotes disclosed
> Nuqta dev-panel / checkpoint-selection exposure (see `CONTAMINATION.md`). "Available screens"
> are Waraqa's training-text and same-book screens, Nuqta's published exclusions and whole-set
> disclosures, and the Qari Seemorg text screen; no screen exists for Gemini or Tahweel training data.

| Dataset | Slice | Waraqa v1 (CPU) | Nuqta-0.8B (GPU) | Nuqta-4B (GPU) | Qari-0.4.0 (GPU) | Gemini 3.8 Flash (cloud) | Tahweel (cloud) | Tesseract 5 (CPU) | Tesseract 5, 2.4 MP router ◇ | Tesseract 5, 2.4 MP psm 6 ◇ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kitab_arabicocr` | Never-seen (`dev_ids.json`) (n=0) | *0 unseen items (all 50 items previously evaluated or cluster/book-exposed)* | — | — | — | — | — | — | — | — |
| `kitab_hindawi` | Never-seen (`dev_ids.json`) (n=0) | *0 unseen items (all 200 items previously evaluated or cluster/book-exposed)* | — | — | — | — | — | — | — | — |
| `kitab_hindawi` | Unflagged by avail. screens (n=133) | 2.17% | 3.80% | 3.25% | 33.41% | 50.82% | 3.57% | 32.34% | 12.75% | 12.22% |
| `kitab_synthesizear` | Never-seen (`dev_ids.json`) (n=391) | 3.59% | 4.22% | 3.84% | 49.87% | 110.65% | 3.93% | 30.80% | 30.80% | 30.80% |
| `kitab_synthesizear` | Unflagged by avail. screens (n=498) | 3.53% | 4.01% | 3.82% | 70.58% | 123.72% | 3.72% | 30.05% | 30.05% | 30.05% |
| `kitab_synthesizear` | Unflagged incl. short (<50ch) substrings (weaker) (n=487) | 3.49% | 3.98% | 3.78% | 70.73% | 119.05% | 3.59% | 29.89% | 29.89% | 29.89% |
| `kitab_patsocr` | Never-seen (`dev_ids.json`) (n=0) | *0 unseen items (all 500 items previously evaluated or cluster/book-exposed)* | — | — | — | — | — | — | — | — |
| `kitab_patsocr` | Unflagged by avail. screens (n=69) | 1.80% | 2.03% | 1.52% | 4.43% | 26.23% | 1.12% | 10.74% | 10.74% | 10.74% |
| `kitab_isippt` | Never-seen (`dev_ids.json`) (n=351) | 4.28% | 3.90% | 3.56% | 5.55% | 156.48% | 5.24% | 14.06% | 14.06% | 14.06% |
| `kitab_isippt` | Unflagged by avail. screens (n=493) | 3.73% | 3.27% | 2.94% | 4.81% | 210.72% | 4.79% | 12.59% | 12.59% | 12.59% |
| `kitab_isippt` | Unflagged incl. short (<50ch) substrings (weaker) (n=474) | 3.70% | 3.23% | 2.90% | 4.73% | 207.95% | 4.72% | 12.53% | 12.53% | 12.53% |
| `kitab_khatt` | Never-seen (`dev_ids.json`) (n=159) | 35.00% | 12.47% | 10.68% | — | — | — | — | — | — |
| `kitab_khatt` | Unflagged incl. short (<50ch) substrings (weaker) (n=199) * † | 34.45% | 12.53% | 10.64% | — | — | — | — | — | — |
| `kitab_khattparagraph` | Unflagged by avail. screens (n=198) * | 57.98% | 8.29% | 46.81% | — | — | — | — | — | — |
| `kitab_onlinekhatt` | Unflagged by avail. screens (n=199) | 33.76% | 12.58% | 13.95% | — | — | — | — | — | — |
| `kitab_onlinekhatt` | Unflagged incl. short (<50ch) substrings (weaker) (n=197) | 33.74% | 12.56% | 13.94% | — | — | — | — | — | — |
| `kitab_adab` | Unflagged incl. short (<50ch) substrings (weaker) (n=167) | 36.80% | 22.21% | 21.58% | — | — | — | — | — | — |
| `kitab_muharaf` | Unflagged by avail. screens (n=199) * | 49.05% | 26.74% | 28.52% | — | — | — | — | — | — |
| `kitab_muharaf` | Unflagged incl. short (<50ch) substrings (weaker) (n=189) * | 49.01% | 26.63% | 28.51% | — | — | — | — | — | — |
| `kitab_historyar` | Never-seen (`dev_ids.json`) (n=159) | 30.59% | 19.48% | 74.49% | — | — | — | — | — | — |
| `kitab_historyar` | Unflagged by avail. screens (n=199) | 30.10% | 18.87% | 62.73% | — | — | — | — | — | — |
| `kitab_historyar` | Unflagged incl. short (<50ch) substrings (weaker) (n=184) | 29.90% | 18.64% | 62.71% | — | — | — | — | — | — |
| `kitab_historicalbooks` | Never-seen (`dev_ids.json`) (n=0) | *0 unseen items (all 10 items previously evaluated or cluster/book-exposed)* | — | — | — | — | — | — | — | — |
| `kitab_historicalbooks` | Unflagged by avail. screens (n=0) * | *0 items remaining after excluding 10* | — | — | — | — | — | — | — | — |
| `kitab_evarest` | Unflagged incl. short (<50ch) substrings (weaker) (n=330) | 46.39% | 22.70% | 22.14% | — | — | — | — | — | — |
| `misraj_dococr` | Never-seen (`dev_ids.json`) (n=350) | 24.16% | 14.14% | 16.00% | 61.24% | 14.65% | 27.70% | 31.29% | 31.76% | 42.70% |
| `misraj_dococr` | Unflagged by avail. screens (n=313) † | 25.09% | 13.33% | 16.42% | 70.84% | 15.29% | 29.31% | 32.87% | 32.97% | 46.08% |
| `misraj_dococr` | Unflagged incl. short (<50ch) substrings (weaker) (n=312) † | 25.09% | 13.33% | 16.42% | 70.84% | 15.29% | 29.31% | 32.87% | 32.96% | 45.87% |
| `kitab_pdf2md_reviewed` | Never-seen (`dev_ids.json`) (n=22) | 49.87% | 33.99% | 34.23% | 52.69% | 31.22% | 47.49% | 53.18% | 54.96% | 61.05% |
| `kitab_pdf2md_reviewed` | Unflagged by avail. screens (n=55) | 24.78% | 15.30% | 15.73% | 67.99% | 17.87% | 34.09% | 35.62% | 36.41% | 38.16% |
| `al_ghayah_50` | Never-seen (`dev_ids.json`) (n=0) | *0 unseen items (all 50 items previously evaluated or cluster/book-exposed)* | — | — | — | — | — | — | — | — |
| `al_ghayah_50` | Unflagged by avail. screens (n=31) | 0.85% | 0.37% | 0.27% | 1.09% | 2.14% | 3.52% | 6.33% | 6.97% | 7.36% |

## Paired Cluster Bootstrap 95% CIs (10,000 Replicates, seed=0)

> Pairwise comparisons, **not** Holm-adjusted: the verdict column reads the 95% CI alone. Bolding in
> the tables above uses the Holm-adjusted all-competitor row tests instead.

| Comparison | Scope | Δ CER (A − B) | 95% CI | Two-sided p | Unadjusted verdict |
|---|---|---:|---:|---:|---|
| Waraqa v1 (CPU) vs Nuqta-4B (GPU) | `kitab_printed_5` | -0.38 pp | [-0.67, -0.12] pp | 0.0033 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Nuqta-4B (GPU) | `kitab_oos_8` | +13.79 pp | [-3.62, +25.23] pp | 0.1085 | tie |
| Waraqa v1 (CPU) vs Nuqta-4B (GPU) | `kitab_all_13` | +8.34 pp | [-2.29, +15.39] pp | 0.1123 | tie |
| Waraqa v1 (CPU) vs Nuqta-0.8B (GPU) | `kitab_printed_5` | -0.81 pp | [-1.13, -0.53] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Nuqta-0.8B (GPU) | `kitab_oos_8` | +22.15 pp | [+20.36, +24.31] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Waraqa v1 (CPU) vs Nuqta-0.8B (GPU) | `kitab_all_13` | +13.32 pp | [+12.18, +14.61] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Waraqa v1 (CPU) vs Qari-0.4.0 (GPU) | `kitab_printed_5` | -21.22 pp | [-33.67, -11.69] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Tesseract 5 (CPU) | `kitab_printed_5` | -14.52 pp | [-15.61, -13.46] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Tahweel (cloud) | `kitab_printed_5` | -0.62 pp | [-0.94, -0.32] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -89.65 pp | [-141.83, -49.42] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | -10.64 pp | [-11.61, -9.74] pp | 0.0001 | Waraqa v1 (CPU) |
| Waraqa v1 (CPU) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | -10.52 pp | [-11.50, -9.63] pp | 0.0001 | Waraqa v1 (CPU) |
| Nuqta-4B (GPU) vs Nuqta-0.8B (GPU) | `kitab_printed_5` | -0.42 pp | [-0.56, -0.29] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-4B (GPU) vs Nuqta-0.8B (GPU) | `kitab_oos_8` | +8.36 pp | [-2.56, +25.49] pp | 0.2773 | tie |
| Nuqta-4B (GPU) vs Nuqta-0.8B (GPU) | `kitab_all_13` | +4.98 pp | [-1.73, +15.41] pp | 0.2817 | tie |
| Nuqta-4B (GPU) vs Qari-0.4.0 (GPU) | `kitab_printed_5` | -20.84 pp | [-33.35, -11.30] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-4B (GPU) vs Tesseract 5 (CPU) | `kitab_printed_5` | -14.14 pp | [-15.22, -13.07] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-4B (GPU) vs Tahweel (cloud) | `kitab_printed_5` | -0.24 pp | [-0.48, +0.01] pp | 0.0601 | tie |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -89.26 pp | [-141.42, -49.03] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-4B (GPU) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | -10.26 pp | [-11.18, -9.41] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-4B (GPU) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | -10.14 pp | [-11.05, -9.29] pp | 0.0001 | Nuqta-4B (GPU) |
| Nuqta-0.8B (GPU) vs Qari-0.4.0 (GPU) | `kitab_printed_5` | -20.42 pp | [-32.92, -10.87] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Nuqta-0.8B (GPU) vs Tesseract 5 (CPU) | `kitab_printed_5` | -13.71 pp | [-14.79, -12.65] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Nuqta-0.8B (GPU) vs Tahweel (cloud) | `kitab_printed_5` | +0.18 pp | [-0.07, +0.45] pp | 0.1671 | tie |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -88.84 pp | [-140.94, -48.56] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Nuqta-0.8B (GPU) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | -9.84 pp | [-10.74, -8.99] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Nuqta-0.8B (GPU) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | -9.72 pp | [-10.62, -8.87] pp | 0.0001 | Nuqta-0.8B (GPU) |
| Qari-0.4.0 (GPU) vs Tesseract 5 (CPU) | `kitab_printed_5` | +6.70 pp | [-2.93, +19.21] pp | 0.2147 | tie |
| Qari-0.4.0 (GPU) vs Tahweel (cloud) | `kitab_printed_5` | +20.60 pp | [+11.02, +33.09] pp | 0.0001 | Tahweel (cloud) |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -68.43 pp | [-121.32, -26.11] pp | 0.0001 | Qari-0.4.0 (GPU) |
| Qari-0.4.0 (GPU) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | +10.58 pp | [+1.01, +23.01] pp | 0.0249 | Tesseract 5, 2.4 MP router ◇ |
| Qari-0.4.0 (GPU) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | +10.70 pp | [+1.13, +23.13] pp | 0.0223 | Tesseract 5, 2.4 MP psm 6 ◇ |
| Tesseract 5 (CPU) vs Tahweel (cloud) | `kitab_printed_5` | +13.90 pp | [+12.82, +14.98] pp | 0.0001 | Tahweel (cloud) |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -75.13 pp | [-127.42, -34.77] pp | 0.0001 | Tesseract 5 (CPU) |
| Tesseract 5 (CPU) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | +3.88 pp | [+3.24, +4.43] pp | 0.0001 | Tesseract 5, 2.4 MP router ◇ |
| Tesseract 5 (CPU) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | +3.99 pp | [+3.35, +4.55] pp | 0.0001 | Tesseract 5, 2.4 MP psm 6 ◇ |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `kitab_printed_5` | -89.03 pp | [-141.17, -48.72] pp | 0.0001 | Tahweel (cloud) |
| Tahweel (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | -10.02 pp | [-10.96, -9.16] pp | 0.0001 | Tahweel (cloud) |
| Tahweel (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | -9.90 pp | [-10.85, -9.04] pp | 0.0001 | Tahweel (cloud) |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_printed_5` | +79.01 pp | [+38.67, +131.15] pp | 0.0001 | Tesseract 5, 2.4 MP router ◇ |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | +79.12 pp | [+38.80, +131.22] pp | 0.0001 | Tesseract 5, 2.4 MP psm 6 ◇ |
| Tesseract 5, 2.4 MP router ◇ vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_printed_5` | +0.12 pp | [+0.08, +0.16] pp | 0.0001 | Tesseract 5, 2.4 MP psm 6 ◇ |

### Matched Successful-Only Comparisons (Excluding Complete Failures & Empty Refusals)

> Excludes complete errors (`<<ERROR...>>` or blank error rows) and empty safety/recitation
> refusals; usable non-empty partial-error outputs remain included and are counted under
> `Partial Err`.

| Comparison | Dataset | Matched OK | Errors (A / B) | Refusals (A / B) | Partial Err (A / B) | CER A (OK) | CER B (OK) |
|---|---|---:|---:|---:|---:|---:|---:|
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 1.04% | 2.48% |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 2.63% | 2.33% |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 4.16% | 229.48% |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 1.59% | 79.05% |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 2.79% | 126.88% |
| Waraqa v1 (CPU) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 23.77% | 13.48% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 0.42% | 2.48% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 3.69% | 2.33% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 3.49% | 229.48% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 1.07% | 79.05% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 3.44% | 126.88% |
| Nuqta-4B (GPU) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 15.11% | 13.48% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 0.57% | 2.48% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 4.21% | 2.33% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 3.79% | 229.48% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 1.36% | 79.05% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 3.48% | 126.88% |
| Nuqta-0.8B (GPU) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 13.63% | 13.48% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 1.52% | 2.48% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 34.00% | 2.33% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 5.31% | 229.48% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 3.52% | 79.05% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 42.58% | 126.88% |
| Qari-0.4.0 (GPU) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 58.38% | 13.48% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 6.93% | 2.48% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 34.45% | 2.33% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 13.44% | 229.48% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 9.64% | 79.05% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 29.17% | 126.88% |
| Tesseract 5 (CPU) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 31.57% | 13.48% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `al_ghayah_50` | 49/50 | 0 / 1 | 0 / 1 | 0 / 0 | 3.81% | 2.48% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `kitab_hindawi` | 114/200 | 0 / 86 | 0 / 86 | 0 / 0 | 4.20% | 2.33% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `kitab_isippt` | 442/500 | 0 / 58 | 0 / 58 | 0 / 0 | 5.25% | 229.48% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `kitab_patsocr` | 491/500 | 0 / 9 | 0 / 9 | 0 / 0 | 1.60% | 79.05% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `kitab_synthesizear` | 441/500 | 0 / 59 | 0 / 59 | 0 / 0 | 3.30% | 126.88% |
| Tahweel (cloud) vs Gemini 3.8 Flash (cloud) | `misraj_dococr` | 395/400 | 0 / 5 | 0 / 5 | 0 / 0 | 27.60% | 13.48% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `al_ghayah_50` | 49/50 | 1 / 0 | 1 / 0 | 0 / 0 | 2.48% | 7.55% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_hindawi` | 114/200 | 86 / 0 | 86 / 0 | 0 / 0 | 2.33% | 13.74% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_isippt` | 442/500 | 58 / 0 | 58 / 0 | 0 / 0 | 229.48% | 13.44% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_patsocr` | 491/500 | 9 / 0 | 9 / 0 | 0 / 0 | 79.05% | 9.64% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `kitab_synthesizear` | 441/500 | 59 / 0 | 59 / 0 | 0 / 0 | 126.88% | 29.17% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP router ◇ | `misraj_dococr` | 395/400 | 5 / 0 | 5 / 0 | 0 / 0 | 13.48% | 31.78% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `al_ghayah_50` | 49/50 | 1 / 0 | 1 / 0 | 0 / 0 | 2.48% | 7.65% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_hindawi` | 114/200 | 86 / 0 | 86 / 0 | 0 / 0 | 2.33% | 13.12% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_isippt` | 442/500 | 58 / 0 | 58 / 0 | 0 / 0 | 229.48% | 13.44% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_patsocr` | 491/500 | 9 / 0 | 9 / 0 | 0 / 0 | 79.05% | 9.64% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `kitab_synthesizear` | 441/500 | 59 / 0 | 59 / 0 | 0 / 0 | 126.88% | 29.17% |
| Gemini 3.8 Flash (cloud) vs Tesseract 5, 2.4 MP psm 6 ◇ | `misraj_dococr` | 395/400 | 5 / 0 | 5 / 0 | 0 / 0 | 13.48% | 42.47% |

## Appendix — Non-Headline Companions & Diagnostics

> Companion configurations (e.g. Nuqta as-given, Salah's archival vLLM files), fixed-mode and INT8
> Waraqa runs, fixed-PSM Tesseract and timing subsets. Same recipes; excluded from headline
> Holm-Bonferroni bolding and the main comparison tables.

| Diagnostic Run | Dataset | n | CER | TEDS | MARS | Plain Exact-Letter CER |
|---|---|---:|---:|---:|---:|---:|
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `al_ghayah_50` | 50 | 0.70% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_arabicocr` | 50 | 2.81% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_hindawi` | 200 | 23.11% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_isippt` | 500 | 3.53% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_patsocr` | 500 | 1.35% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_pdf2md_reviewed` | 62 | 14.11% | 61.02 | 74.14 | 13.51% |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `kitab_synthesizear` | 500 | 4.00% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_08b_as_given`) | `misraj_dococr` | 400 | 14.68% | 67.29 | 76.32 | 11.24% |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `al_ghayah_50` | 50 | 0.61% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_arabicocr` | 50 | 2.04% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_hindawi` | 200 | 9.08% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_isippt` | 500 | 3.18% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_patsocr` | 500 | 1.06% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_pdf2md_reviewed` | 62 | 14.39% | 63.07 | 76.24 | 11.20% |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `kitab_synthesizear` | 500 | 3.82% | — | — | — |
| Nuqta as-given (non-headline companion) (`nuqta_4b_as_given`) | `misraj_dococr` | 400 | 18.01% | 75.50 | 81.54 | 14.67% |
| Nuqta archival vLLM files (Salah, Misraj only) (`nuqta_08b_as_given_archival`) | `misraj_dococr` | 400 | 14.14% | 66.86 | 76.28 | 11.00% |
| Nuqta archival vLLM files (Salah, Misraj only) (`nuqta_08b_recommended_archival`) | `misraj_dococr` | 400 | 12.99% | 66.77 | 77.09 | 10.03% |
| Nuqta archival vLLM files (Salah, Misraj only) (`nuqta_4b_as_given_archival`) | `misraj_dococr` | 400 | 16.07% | 74.43 | 81.00 | 12.38% |
| Nuqta archival vLLM files (Salah, Misraj only) (`nuqta_4b_recommended_archival`) | `misraj_dococr` | 400 | 12.14% | 76.14 | 82.78 | 9.36% |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `al_ghayah_50` | 50 | 1.07% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_arabicocr` | 50 | 0.04% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_hindawi` | 200 | 2.03% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_isippt` | 500 | 3.93% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_patsocr` | 500 | 1.58% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_pdf2md_reviewed` | 62 | 23.80% | 54.84 | 69.29 | 19.18% |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `kitab_synthesizear` | 500 | 3.50% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_int8`) | `misraj_dococr` | 400 | 23.57% | 38.29 | 59.14 | 19.70% |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `al_ghayah_50` | 50 | 1.07% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_arabicocr` | 50 | 0.01% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_hindawi` | 200 | 2.03% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_isippt` | 500 | 25.65% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_patsocr` | 500 | 27.35% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_pdf2md_reviewed` | 62 | 23.80% | 54.85 | 69.32 | 19.21% |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `kitab_synthesizear` | 500 | 19.11% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_page`) | `misraj_dococr` | 400 | 23.55% | 39.96 | 59.99 | 19.57% |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_split`) | `kitab_arabicocr` | 50 | 0.03% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_split`) | `kitab_hindawi` | 200 | 2.64% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_split`) | `kitab_isippt` | 500 | 3.96% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_split`) | `kitab_patsocr` | 500 | 1.57% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_split`) | `kitab_synthesizear` | 500 | 3.51% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_nosplit`) | `kitab_arabicocr` | 50 | 73.33% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_nosplit`) | `kitab_hindawi` | 200 | 95.25% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_nosplit`) | `kitab_isippt` | 500 | 4.01% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_nosplit`) | `kitab_patsocr` | 500 | 1.57% | — | — | — |
| Waraqa INT8 & fixed modes (`waraqa_v1_fixed_line_nosplit`) | `kitab_synthesizear` | 500 | 3.51% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `al_ghayah_50` | 50 | 7.04% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_arabicocr` | 50 | 0.21% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_hindawi` | 200 | 12.03% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_isippt` | 500 | 12.82% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_patsocr` | 500 | 9.74% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_pdf2md_reviewed` | 62 | 37.67% | 0.00 | 36.57 | 29.52% |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `kitab_synthesizear` | 500 | 30.00% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm6`) | `misraj_dococr` | 400 | 44.29% | 2.35 | 36.17 | 38.50% |
| Tesseract fixed PSM (`tesseract_5_fixed_psm7`) | `kitab_isippt` | 500 | 9.94% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm7`) | `kitab_patsocr` | 500 | 6.63% | — | — | — |
| Tesseract fixed PSM (`tesseract_5_fixed_psm7`) | `kitab_synthesizear` | 500 | 17.57% | — | — | — |
| Nuqta-0.8B-GGUF Q8_0 CPU (100-ID timing subset) (`nuqta_08b_gguf_cpu_as_given`) | `kitab_hindawi` | 50 | 3.43% | — | — | — |
| Nuqta-0.8B-GGUF Q8_0 CPU (100-ID timing subset) (`nuqta_08b_gguf_cpu_as_given`) | `misraj_dococr` | 50 | 17.26% | 88.32 | 84.36 | 15.71% |
| Nuqta-0.8B-GGUF Q8_0 CPU (100-ID timing subset) (`nuqta_08b_gguf_cpu_recommended`) | `kitab_hindawi` | 50 | 3.14% | — | — | — |
| Nuqta-0.8B-GGUF Q8_0 CPU (100-ID timing subset) (`nuqta_08b_gguf_cpu_recommended`) | `misraj_dococr` | 50 | 16.77% | 88.32 | 84.81 | 15.28% |

## Contamination & Exposure Disclosure

See [CONTAMINATION.md](CONTAMINATION.md) for the full 4,272-item screen across all Waraqa
training sources, validation/source pools, Hindawi book provenance, development exposure, and
symmetric competitor disclosures.

## Pre-Registration & Dated Deviations (verbatim)

> Echoed verbatim from `runs/eval_v1/EVAL_DEVIATIONS_AND_PREREG.md` (headings demoted two levels).

### Waraqa Evaluation — Pre-Registration & Dated Deviations Log

**Date:** 2026-12-17 (updated **before** launching full Big Step 3 GPU/cloud runs)  
**Pinned Repo Commit:** `03920c57bfd9389d5ac5b9d358204af5ccfe4758` (`eval/reproducible-full-benchmarks`, clean tree)  
**Note:** `eval/datasets.lock.json` and `eval/competitors.lock.json` are NOT modified because their SHA-256 digests are bound into completed Step 2 `run_config.json` provenance files. All clarifications, pinned weight digests, Hub kernel pins, and deviations are logged here and will be echoed verbatim in `BENCHMARKS.md`.

---

#### 1. Pre-Registered Step 3 Headline Roster (`--headline-models`)

To ensure every competitor competes fairly with **one** pre-registered headline configuration in Holm-Bonferroni row-winner testing (preventing best-of-many inflation for any model family):

| Headline key | Configuration | Scope | Notes |
|---|---|---|---|
| `waraqa_v1_fp16` | Frozen 2-branch geometry router (`is_page`), FP16 ONNX (224.1 MB), CPU 4 threads | All 16 sets (`4,272` items) | `waraqa_v1_int8` (`diagnostic_override=false`, excluded from headline via pinned INT8 SHA-256/variant guard in `score_suite.py`) & fixed-mode runs (`diagnostic_override=true`) appear in Appendix. |
| `nuqta_4b_recommended` | Official `recommended` (`nuqta.preprocess.prepare`, 2.4 MP page enlargement), exact BF16 GPU-only (`transformers 5.27.1`, `device_map={"": 0}`, `0` CPU offload, `HF_HUB_OFFLINE=1`) | All 16 sets (`4,272` items) | Fresh BF16 run on all 16 sets; Misraj cross-checked against pinned archival vLLM BF16 (`nuqta-ocr-4b_recommended.jsonl`). |
| `nuqta_08b_recommended` | Official `recommended` (`nuqta.preprocess.prepare`, 2.4 MP page enlargement), exact BF16 GPU-only (`transformers 5.27.1`, `device_map={"": 0}`, `0` CPU offload, `HF_HUB_OFFLINE=1`) | All 16 sets (`4,272` items) | Fresh BF16 run on all 16 sets; Misraj cross-checked against pinned archival vLLM BF16 (`nuqta-ocr-0.8b_recommended.jsonl`). |
| `qari_040` | `unsloth/Qwen3-VL-4B-Instruct@252d592b` + `NAMAA-Space/Qari-OCR-0.4.0-VL-4B-Instruct@aa65b4a4`, processor from adapter repo, exact BF16 GPU-only (`HF_HUB_OFFLINE=1`), `"Free OCR."`, `max_new_tokens=2048`, `clean_up_tokenization_spaces=False`, external `plain()` 2.4 MP cap only (zero external upscaling; note Qwen3-VL processor's internal `shortest_edge=65536` minimum-resolution rule enlarges 560/1,800 Printed/Turath crops) | `kitab_printed + mixed + turath` (`2,262` items) | `hit_max_tokens` logged per row & summarized in `run_config.json`; Seemorg-20 excluded due to training overlap. |
| `tesseract_5_router` | `tesseract 5.3.4` (`ara.traineddata` from `tessdata_best@9ddc24e7`), frozen 2-branch geometry router (`is_page -> psm 3`, else `psm 6`) | `kitab_printed + mixed + turath` (`2,262` items) | **Main-table fairness commitment:** `tesseract_5_enlarged_24mp_router` (`12.86%` Printed-5, using the exact same `2.4 MP` page enlargement given to Nuqta) and `tesseract_5_enlarged_24mp_psm6` (`12.75%` best Printed-5) are committed to appear **directly in the main benchmark tables** alongside `tesseract_5_router` (excluded from Holm family so Tesseract doesn't get multiple bites), with `tesseract_5_fixed_psm6` and `tesseract_5_fixed_psm7` in the Appendix. Note: `tesseract_5_router` predates the `runner_sha256` / `docker_image_digest` config fields; the Docker image `sha256:344ebdc6dd8d03133b3ef3998901999d30cbd7a199efce83926d2e6013b05610` was built once before it ran and never rebuilt. |
| `tahweel` | `ieasybooks/tahweel-rs@v0.2.0` (`abb2d4f0`), Google Drive OCR | `kitab_printed + mixed + turath` (`2,262` items) | Cloud baseline (`total_model_bytes: null`); auth method logged in `run_config.json`. |
| `gemini_3_8_flash` | `gemini-3.8-flash`, `thinking_level="LOW"`, `temperature` omitted, `max_output_tokens=8192`, minimal no-chatter `systemInstruction` (`"Output only the requested OCR text or Markdown with no preamble, explanation, or conversational wrapper."`, added after 2-image smoke test showed Arabic preamble chatter on KITAB lines) + outer code-fence strip | `kitab_printed + mixed + turath` (`2,262` items) | Cloud baseline (`total_model_bytes: null`); logs `finish_reason`, refusals, token usage, and USD/1k pages at both Dec-2026 intro and Jan-2027 standard rates. |

**Explicit non-headline companions (reported transparently alongside, excluded from `--headline-models` Holm family):**
- `nuqta_4b_as_given` & `nuqta_08b_as_given` (native resolution capped at 2.4 MP, `kitab_printed + mixed + turath`).
- `nuqta_{08b,4b}_{as_given,recommended}_archival` (4 SHA-256-verified upstream vLLM Misraj JSONLs from `SalahALHaismawi/nuqta-ocr@9274f2a9` — raw-reference files retained privately under `runs/eval_v1/archival_private/` for exact SHA-256 verification; only hypotheses-only copies will ever be published per `eval/datasets.lock.json`).
- `waraqa_v1_int8`, `waraqa_v1_fixed_{page,line_split,line_nosplit}`, `tesseract_5_fixed_{psm6,psm7}`, `tesseract_5_enlarged_24mp_{router,psm6}`, `nuqta_08b_gguf_cpu_{as_given,recommended}`.

---

#### 2. Pinned GPU Weight Manifest, Frozen Hub Kernels & Cross-Engine Acceptance

1. **Weight SHA-256 manifest (`runs/eval_v1/gpu_weights_sha256.json`):**
   - `eval/competitors.lock.json` pins exact byte sizes for all 7 GPU safetensors files; exact content SHA-256 digests (independently verified against pinned HF revisions `a82bd43a`, `fc8aea83`, `252d592b`, `aa65b4a4`) are pinned in `runs/eval_v1/gpu_weights_sha256.json` and strictly verified by `run_nuqta_gpu.py` and `run_qari_gpu.py` before every load (`weights_manifest_sha256` and `weight_files_verified` are immutable across resumes).
2. **Frozen Hub Kernels (`HF_HUB_OFFLINE=1`):**
   - `venv_gpu` runs `torch 2.14.1+cu126`, `transformers 5.27.1`, `peft 0.22.0`, `kernels 0.19.3`, `triton 3.8.0`, `huggingface_hub 2.7.0`. With `kernels 0.19.3`, `transformers` loads cached Hub kernels (`kernels-community/fla@v3 -> 8ece54e6`, `mamba-ssm@v7 -> 83067fdb`, `activation@v2 -> 6064191d`, `einops@v1 -> bd3d771e`, `liger-kernels@v4 -> 41273ae1`, `rotary@v2 -> 98489101`).
   - All Step 3 GPU runs enforce `HF_HUB_OFFLINE=1` by default and bind all package versions, `gpu_name`, `use_hub_kernels`, and resolved `hub_kernels_resolved` commits into `immutable_keys` so nothing can drift across sessions.
3. **50-page Misraj Cross-Engine Acceptance (`runs/eval_v1/acceptance_misraj_50/cross_engine_comparison.json`):**
   - Verified `transformers` BF16 (with the exact frozen Hub kernels above) against Salah's pinned archival vLLM BF16 outputs on `misraj_dococr[:50]` (Markdown prompt; note KITAB's `as-written` prompt is not covered by archival Misraj):
     - `nuqta_08b_as_given`: `ΔMARS = -0.147` (`84.16` vs `84.31`)
     - `nuqta_08b_recommended`: `ΔMARS = +0.004` (`84.80` vs `84.79`)
     - `nuqta_4b_as_given`: `ΔMARS = -0.019` (`92.06` vs `92.08`)
     - `nuqta_4b_recommended`: `ΔMARS = +0.067` (`91.63` vs `91.57`)
     - Across the `n = 3` table pages in the first 50 Misraj pages, `ΔTEDS = 0.00` on all 4 variants (`11/12` page/variant table predictions byte-identical).

---

#### 3. Dated Deviations & Timing Boundary Disclosures

1. **`Nuqta-0.8B-GGUF` (`llama.cpp b13382`, commit `6d44fea7e`):**
   - **Max image tokens:** Passed `--image-max-tokens 4096` per the pinned official `Nuqta-Arabic-OCR-0.8B-GGUF@65f1372` README (overriding `llama.cpp b13382`'s `2116` default cap so 2.4 MP pages are not shrunk; clarifies lock wording `"no custom cap"`).
   - **Embedded projector minimum resolution:** `nuqta-ocr-0.8b-mmproj-f16.gguf` embeds a `1,048,576`-pixel (~1 MP) minimum image size, internally upscaling **57/100** `as-given` images (including all 50 `612×792` Hindawi pages to `~1,119` prompt tokens vs ~475 tokens in Hugging Face `transformers` `as-given`). Both external preprocessing and effective projector resolution are disclosed explicitly.
   - **Context & RAM:** Ran with `-c 16384 -np 1 --no-cache-prompt --cache-ram 0` per `competitors.lock.json` (~2.8–2.9 GB peak RSS vs ~1.6 GB cited at `-c 8192`).
   - **Resumed `recommended` session provenance:** `kitab_hindawi` experienced an external host-load spike (`max_load = 56.42`) in session 1 and was re-run cleanly when idle (`max_load = 4.10`), while `misraj_dococr` ran uncontended in session 1 (`max_load = 4.04`). Because `run_config.json` recorded session 2's `VmHWM` (`2,735.39 MiB`) while `misraj_dococr.jsonl` row 20 logged `server_rss_mb = 2,942.48 MiB`, aggregate peak RSS for `nuqta_08b_gguf_cpu_recommended` is reported as **`>= 2,942.5 MiB` (lower bound across sessions)**.

2. **CPU & GPU timing boundaries:**
   - **Waraqa (`eval/run_waraqa.py`):** `elapsed_s` includes PIL decode, routing, ONNX inference (models loaded once), and serialization (`i7-14700F`, 4 threads).
   - **Tesseract CLI (`run_tesseract.py`):** single persistent Docker container (`sha256:344ebdc6dd8d03133b3ef3998901999d30cbd7a199efce83926d2e6013b05610`, `OMP_THREAD_LIMIT=4`), invoking `tesseract` per image (~26–30 ms executable + traineddata load floor; excludes host PNG write). Accompanied by zero-spawn in-process `libtesseract.so.5` (`TessBaseAPIInit2` loaded once, `init_once = 25.9 ms`) timings in `runs/eval_v1/tesseract_inprocess_timing.json`.
   - **Nuqta-0.8B-GGUF (`run_nuqta_gguf_cpu.py`):** `elapsed_s` measures the local HTTP `/v1/chat/completions` round-trip against persistent `llama-server` (excludes external PIL resize & base64 PNG encode) and logs per-row `host_load1`, `prompt_ms`, and `predicted_ms`.
   - **GPU runners (`run_nuqta_gpu.py`, `run_qari_gpu.py`):** `elapsed_s` includes PIL decode, preprocessing (`prepare`/`plain`), chat template tokenization, and `model.generate()` on `transformers 5.27.1` exact BF16 (batch size 1, with pinned Hub kernels under `HF_HUB_OFFLINE=1`) on `NVIDIA GeForce RTX 4070` (`11,872 MB`), not batched vLLM throughput.
   - **Matched-subset rule:** All direct same-CPU speed comparisons across Waraqa, Tesseract, and Nuqta-0.8B-GGUF use the exact same 100 frozen IDs (`kitab_hindawi:0..49` + `misraj_dococr:0..49`). Waraqa and Tesseract Step 2 runs did not record per-row `host_load1` (noted transparently).

3. **Hindawi book-cluster attribution ties:**
   - All `200/200` `kitab_hindawi` pages map to `eval/hindawi_provenance.json` across 29 Hindawi book clusters. On 16 pages, exact text matches occur across multiple Hindawi catalog book titles and `build_hindawi_attribution.py` retains the first highest-scoring title; verified that none of the 16 ties alters sampled-book or chapter exposure.

---

#### 4. Gate 3 Amendments (dated 2026-12-18, written after all Step 3 runs finished)

Runner, wrapper and launcher scripts named in this section (`stage3b_resume.sh`, `gate3_gpu_queue.sh`, `gate3_cpu_latency.sh`, `gate3_followup.sh`, `diag_wrap.py`, `diag_wrap_v1.py`) are published in `eval/competitors/` (machine paths made configurable; `diag_wrap.py` was edited in place, so its versions are published by hash as `diag_wrap_v1.py` `370d41e8…`, `diag_wrap_v2.py` `81a31b96…` and `diag_wrap_v3.py` `99c1816d…`) and kept byte-identical with the run outputs in `runs/eval_v1/step3_scripts_preview/` (release asset). Everything in this section was decided **after** the Step 3 outputs existed, in response to the Gate 3 dual review (Astra 6.3 Max + Opus 5.5 xhigh, both `APPROVE Step 4`). None of it changes a headline configuration, a headline score or the Holm family above; it adds disclosures, diagnostics and sensitivity runs.

1. **Run history.**
   - `nuqta_4b_as_given` ran in two sessions. Session 1 (2026-12-17 10:05–13:49 UTC) wrote 2,150 rows and stopped with `BrokenPipeError` when the ssh session driving it ended; it stopped exactly on a dataset boundary and 0 truncated lines were repaired. Session 2 (21:02–21:22 UTC, `stage3b_resume.sh`) wrote the last 112 rows (`kitab_pdf2md_reviewed`, `al_ghayah_50`) after the runner's immutable-config check passed. Python version, git-dirty flag and attention implementation are recorded once per run, not attested separately per session. `run_config.json` keeps the session-1 `abort_reason` although `status` is `complete`; it is historical, not a failure. On all 1,754 rows where as-given and recommended feed the model the same image (every row except the 508 the recommended rule enlarges), the as-given output is byte-identical to the recommended run's, for both Nuqta sizes.
   - The Gemini `systemInstruction` (no-chatter line in §1) was added to this file at 07:00:40 UTC, after the Stage 3A GPU runs (03:57) and Tahweel (06:57) had started and before the Gemini run started (07:01:02). It applies to Gemini only.
2. **Timing.** `sar` load history on `main-pc` shows another heavy job overlapping part of the GPU runs (10-minute samples with 1-min load > 5: Nuqta-0.8B recommended 0/9, Nuqta-4B recommended 3/19 (max 24.5), Nuqta-0.8B as-given 4/9 (max 31.2), Nuqta-4B as-given session 1 21/22 (max 63.2); the resumed rows and Qari 0, max 2.4). Per-row `elapsed_s` from the full runs is therefore **not used for any speed claim**. All speed numbers come from one **controlled latency track**: every local system re-timed on the same 100 frozen IDs (`kitab_hindawi:0..49` + `misraj_dococr:0..49`) back to back on an idle host, with a 15-second load/GPU sidecar, and every timed output checked against the full run (`eval/latency_track.py`). Nuqta-0.8B-GGUF keeps its Step 2 timing run (per-row host load logged, uncontended). Cloud times are reported separately and labelled with what they measure: Gemini = wall time per request with 8 in flight (network, queueing, thinking and retry back-off included); Tahweel = each chunk's wall time divided by its image count (chunks of up to 40 images run one after another, with 8 concurrent Drive operations inside a chunk), i.e. throughput, not latency.
3. **Gemini cost correction.** Google does not bill `RECITATION` responses (billing FAQ); the runner charged their 99,050 input tokens. Corrected cost per 1,000 attempted items: **$5.71** at the introductory rate (through 2026-12-31) and **$11.42** at the standard rate (from 2027-01-01), thinking tokens billed as output, rates from the Gemini API pricing page read 2026-12-18.
4. **Harness asymmetries disclosed (no headline change).**
   - **Gemini output cap:** `max_output_tokens = 8192` counts thinking tokens. 32 rows stopped at the cap: 30 after ~7,860 thinking tokens with ~330 visible tokens left (nearly all of that visible text is leaked reasoning), and 2 (`kitab_patsocr:246`, `misraj_dococr` `train-00001-of-00002:363`) with no thinking after 8,188 visible tokens. `kitab_synthesizear:136` also ended `STOP` with empty output after 7,862 thinking tokens. Nuqta's 8,192 (and Qari's 2,048) are visible-text tokens only; the API default is 65,536. Gemini's default safety settings were left in place; its SAFETY rows carry no safety ratings, have 0 thinking tokens and are spread through the run.
   - **Qari decoding and resolution:** the harness uses greedy decoding in BF16; Qari's card calls `generate(max_new_tokens=2048)`, which inherits the base model's sampling defaults (`do_sample=True`, T = 0.7, top_p = 0.8, top_k = 20), and loads FP16. The external 2.4 MP cap comes from Nuqta's `plain()` rule, not from Qari's documentation; it shrinks 202 Qari pages (145 Misraj, 57 PDF2MD), while Qari's processor accepts up to 16.7 MP and its card asks for 300+ DPI scans. Prompt (`"Free OCR."`) and the 2,048-token ceiling match the card.
   - **Nuqta "recommended":** our runs apply the library-wide `prepare(enlarge_pages=True)` rule. Salah's published KITAB numbers enlarge KITAB Hindawi pages only; the library rule also enlarges 31 KITAB out-of-scope images (4 EvArEST, 10 HistoricalBooks, 3 HistoryAr, 8 KHATT, 6 KHATT-Para). Headline keeps the pre-registered rule.
   - **Tahweel recognizer:** the lock lists a service-account recognizer first; the run used the `drive-oauth` fallback because only an OAuth token was configured on the host. Both call the same Drive OCR.
   - **Table metrics:** Qari outputs no table markup (0 tables) and Tahweel 3 accidental pipe tables, so their TEDS is ~0 by construction and MARS is about half their text score. The report flags them and points to plain-text CER / token F1 for those engines.
5. **Sensitivity runs added (diagnostic only, `diag_wrap.py`; runner files untouched, overrides recorded in `diag_meta.json`).** Run on `main-pc` after the latency track, same idle-host checks:
   - Nuqta-0.8B / 4B as-given on the 31 enlarged out-of-scope images → KITAB with Salah's published Hindawi-only rule.
   - Qari with Nuqta's 2.4 MP page enlargement on KITAB Hindawi (the rule Tesseract's enlarged variants also got).
   - Qari without the external 2.4 MP cap on the 202 pages it shrank, smallest page first (an out-of-memory stop on the 12 GB GPU is reported as such).
   - Pending the owner's decision (paid / extra GPU time): Gemini re-run of the 33 cap-limited rows at 65,536 tokens; Qari with its card's sampling settings and a fixed seed on all 2,262 items.
6. **Contamination additions.** `eval/audit_contamination.py --qari-seemorg-dir` screens all items against `seemorg/books-ocr@ca9e2ab0` (49,084 pages, the corpus Qari's card cites) with the same 5-gram / Shingle-50 rules as Waraqa's sources; flags feed a new `unflagged_qari_text` slice and the "available screens" union. Without the new flag the audit reproduces every field of the pre-Gate-3 `contamination_audit.json` exactly; it only adds the new Qari fields, which are then empty. `CONTAMINATION.md` also reports Gemini's `RECITATION` refusals (82/200 KITAB Hindawi), scored as empty outputs. The flag alone shows neither memorisation nor that the page's text is online, but if Gemini has seen these books, its answered pages on those sets may be flattered too.
7. **Reporting rules for Step 4.** Headline scoring stays uncapped and unclipped. `BENCHMARKS.md` adds a long-tail section per dataset and model (page median, upstream `nuqta_score` clip at `2 × reference + 20`, answered-only, output-cap hits, refusals, blank outputs), shows the pre-registered enlarged-Tesseract variants as non-ranked `◇` columns in the main tables, keeps archival Nuqta files and other companions in the Appendix, and takes all speed numbers from the latency track. `eval/score_suite.py` now also treats `IMAGE_SAFETY` and `OTHER` as refusal reasons when the output is empty, matching the Gemini runner (no existing row is affected).
8. **Verdict wording (after seeing results).** The pre-committed README verdict already printed "statistically tied" for the Printed-5 clause when the paired bootstrap CI includes 0, but its out-of-scope clause always printed "N× lower error". It now uses the same rule: when the Waraqa vs Nuqta-4B out-of-scope CI includes 0 it says the gap is not statistically significant. Numbers and the comparison pair are unchanged. Because that wording alone can make Waraqa look close out of scope, the notes printed right after the verdict (in this file and the README) also give its out-of-scope gap to Nuqta-0.8B, which is significant, and explain that Nuqta-4B's interval is wide because of two outputs that repeat until the token limit.
9. **Gate 4 notes (2026-12-18).** The first `diag_wrap.py` (SHA-256 `370d41e8…`, kept as `diag_wrap_v1.py`) produced only the Qari enlarged-Hindawi run. Its ID filter also filtered the Nuqta runner's up-front full-stream check, so both Nuqta out-of-scope runs stopped before loading a model. The second version (`81a31b96…`, published as `diag_wrap_v2.py`) filters only the main loop; it produced both Qari no-cap runs and the repeated Nuqta out-of-scope runs (05:20–05:23 UTC, `gate3_followup.sh`, which logged no load sidecar; `sar`: 1-min load 1.45 at 05:20, 0.03 at 05:30, no other heavy job). In the Qari no-cap run, 10 of the 145 shrunk Misraj pages (5.5–26 MP) fail at full size with an image-token count mismatch in the transformers 5.27.1 Qwen3-VL processing path (input truncated at about 5,120 tokens; the limit's source was not traced); the sensitivity table keeps their capped outputs and says so.
10. **Gate 4 additions (after seeing results).** README notes now report: the pairwise vs Holm-adjusted significance of the Printed-5 lead; Waraqa's development exposure (and its never-seen SynthesizeAr / ISI-PPT numbers); the official two-decimal KITAB macros; clipped scores for Nuqta-4B, Qari and Gemini; Qari with Hindawi page enlargement; and the Nuqta-4B Misraj engine effect (one page that loops under transformers but not in Salah's vLLM file, shown in a new sensitivity table). The paired-bootstrap table labels its verdict column as unadjusted. No score, configuration or Holm family changed.
11. **Owner-approved extra checks and publication (2026-12-18).** (a) **Gemini:** the 33 rows cut short under the 8,192-token limit (the 32 cap hits plus `kitab_synthesizear:136`, which ended `STOP` with no output after 7,862 thinking tokens, cause unconfirmed) were re-sent with `maxOutputTokens = 65536` (the API default) and nothing else changed, reusing the frozen runner's own request code (`step4/gemini_rerun_rows.py`, cost $0.88 at the introductory rate). None hit the new limit; one returned a `SAFETY` refusal, scored as empty like every headline refusal. (b) **Qari:** all 2,262 headline items were re-run with its card's sampling settings, i.e. the base model's `generation_config.json` (temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.0), seeding torch before each `generate()` from SHA-256 of seed, dataset and item ID (`diag_wrap_v3.py`, `gate4_qari_sampling.sh`; this launcher waits only for free GPU memory, because CPU load cannot change seeded outputs and no timing from this run is reported). Both are sensitivity tables only; headline numbers keep the pre-registered settings. (c) **Publication:** the rebuilt side-by-side page is published at a new URL (the old page is left untouched); the competitor runners are published in `eval/competitors/` with only machine-path lines changed (as-run and published SHA-256s in its `MANIFEST.md`); per-item outputs with reference text removed, every run config, all score files and the byte-identical as-run scripts go into `waraqa-benchmarks-2026-12-18.tar.gz`, attached to the `v0.1.2` release (the package version that was benchmarked).
