# Benchmark Contamination, Dev Exposure & Provenance Audit

Screens **4,272** locked benchmark items across **16** dataset(s) against
Waraqa's local training sources using BOTH Waraqa's 5-word `base_text` n-gram rule AND Nuqta's
50-character KITAB-normalized shingle rule (>= 50% overlap, evaluated per line and across genuine
ordered documents — numerically ordered same-page TSV runs plus pre-shuffle reconstructed Stage-1
corpus documents, never bridging unrelated shuffled lines).

## Model & Source Provenance

- **Active Waraqa training sources (5):** `corpus.txt` (`59401893693a`), `stage2_train/labels.tsv` (`4faecb033093`), `stage3_train/labels.tsv` (`822791927a85`), `v4_freococo/labels.tsv` (`77a2725282e5`), `v4_seemorg/labels.tsv` (`ad392df3f196`)
- **Stage-1 ordered corpus reconstruction:** verified pre-shuffle replay (`59401893693a`, 8,248 ordered documents)
- **Validation & unmerged stage line pools (16):** `stage2_val/labels.tsv` (`78a3e200ba4b`), `stage3_val/labels.tsv` (`050e4b130f47`), `stage2_lines/al_mabsut/labels.tsv` (`9c489a6cf811`), `stage2_lines/musnad_ahmad/labels.tsv` (`35dad8b188fc`), `stage2_lines/sharh_al_sunnah/labels.tsv` (`3d56c8a731dc`), `stage2_lines/tafsir_al_tabari/labels.tsv` (`858c9620d094`), `stage3_lines/al_jami_al_kamil/labels.tsv` (`0212b8bb3e20`), `stage3_lines/al_matalib_al_aliyah/labels.tsv` (`24c6e4bd30b5`), `stage3_lines/al_taliqat_al_hissan/labels.tsv` (`00af81918d5b`), `stage3_lines/kanz_al_ummal/labels.tsv` (`07c3203902ce`), `stage3_lines/kitab_ahadith_mukhtharah/labels.tsv` (`ac5373f63ac9`), `stage3_lines/majma_al_zawaid/labels.tsv` (`685e2ccd1725`), `stage3_lines/marifat_al_sunan/labels.tsv` (`f29f0e50d2e7`), `stage3_lines/sahih_al_bukhari/labels.tsv` (`701b83537c6e`), `stage3_lines/shuab_al_iman/labels.tsv` (`39b7fe14e90f`), `stage3_lines/sunan_ibn_majah/labels.tsv` (`4abbfddeccd3`)
- **Base model warm start:** Waraqa v1 line reader warm-started from iw4p/ketab-ocr pytorch/v9.safetensors (NOTICE:13). The upstream Ketab OCR v9 Persian/Arabic base corpus is external and not available locally for n-gram screening.
- **Hindawi Stage-1 provenance:** Stage 1 corpus.txt drew 35% of its 250,000 lines from alielfilali01/Hindawi-Books-dataset shard 0 (354 sampled chapters across 258 books). Across all 3 Hindawi shards (build_hindawi_attribution.py), all 200 KITAB Hindawi pages are attributed to 29 books: 50 belong to sampled shard-0 books (4 from exact sampled chapters: :2, :12, :115, :158; 46 from other chapters of those books), 55 belong to unsampled shard-0 books, and 95 belong to 17 books present only in shards 1–2.
- **Synthetic layout data:** data/synth_turath contains synthetic page layout bounding boxes only (no OCR line transcriptions); its generator draws text from data/corpus.txt which is screened above.
- **Checkpoint provenance:** Published models/v1.onnx corresponds to the Stage 4 (v4) training iteration over corpus.txt + stage2_train + stage3_train + v4_freococo + v4_seemorg.

## Per-Dataset Overlap & Exposure Table

| Dataset | n | Waraqa 5-gram | Waraqa Shingle-50 (ordered doc) | Waraqa Active Text | Val/Pool Only | Waraqa Same-Book | Waraqa Dev (`dev_ids`) | Nuqta Text Excl. | Qari Seemorg Text | Unflagged by Avail. Screens | Short (<50ch) Substring (weaker) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kitab_arabicocr` | 50 | 0 | 0 | 0 | 0 | 0 | 50 | 0 | 0 | 50 | 0 |
| `kitab_hindawi` | 200 | 16 | 3 | 16 | 0 | 50 | 200 | 0 | 14 | 133 | 0 |
| `kitab_synthesizear` | 500 | 1 | 0 | 1 | 0 | 0 | 109 | 0 | 1 | 498 | 11 |
| `kitab_patsocr` | 500 | 343 | 6 | 343 | 4 | 0 | 500 | 114 | 357 | 69 | 0 |
| `kitab_isippt` | 500 | 4 | 0 | 4 | 0 | 0 | 149 | 0 | 7 | 493 | 19 |
| `kitab_khatt` | 200 | 0 | 0 | 0 | 0 | 0 | 41 | 0 | 0 | 200 * † | 1 |
| `kitab_khattparagraph` | 200 | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 1 | 198 * | 0 |
| `kitab_onlinekhatt` | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 199 | 2 |
| `kitab_adab` | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 200 | 33 |
| `kitab_muharaf` | 200 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 199 * | 10 |
| `kitab_historyar` | 200 | 1 | 0 | 1 | 0 | 0 | 41 | 0 | 1 | 199 | 15 |
| `kitab_historicalbooks` | 10 | 5 | 0 | 5 | 0 | 0 | 10 | 0 | 4 | 0 * | 0 |
| `kitab_evarest` | 800 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 800 | 470 |
| `misraj_dococr` | 400 | 62 | 0 | 62 | 0 | 0 | 50 | 0 | 77 | 313 † | 1 |
| `kitab_pdf2md_reviewed` | 62 | 5 | 0 | 5 | 0 | 0 | 40 | 0 | 7 | 55 | 0 |
| `al_ghayah_50` | 50 | 3 | 0 | 3 | 0 | 0 | 50 | 0 | 18 | 31 | 0 |

*`*` Datasets marked with an asterisk have unresolved training-source provenance without complete
item-level attribution (for Nuqta: HistoricalBooks 10/10 whole-dataset training exposure, KHATT-Para 200,
KHATT-line 11, Muharaf 13–15; plus any dataset with unattributed Waraqa source books).
Therefore "Unflagged by Avail. Screens" removes every item flagged by the training-overlap screens
available locally (including Waraqa's 50 Hindawi sampled-book pages and Nuqta's 10/10 HistoricalBooks)
and MUST NOT be read as proven zero-overlap for all models. It keeps items Waraqa saw during
development; the never-seen subsets in BENCHMARKS.md remove those.*

*`†` Datasets marked with a dagger have disclosed Nuqta dev-panel / checkpoint-selection exposure
(Misraj-DocOCR 60-page dev panel; KHATT 20-item dev panel).*

*Short (<50ch, <5-word) substring hits are preserved as a separate weaker sensitivity screen
(`unflagged_incl_short_substrings` in `scores.json`) rather than merged into primary text overlap,
because common short Arabic words match generic training text by chance.*

## Upstream Competitor Provenance Disclosures

- **Nuqta OCR (README `9274f2a9b2aa` + paper arXiv:2612.03484 pp. 6–8):**
  - Item-level text exclusions (`excluded_ids.json`): **114** PATS-OCR lines.
  - Shared-source KITAB images (README): **234** (10 HistoricalBooks + 200 KHATT-Para + 11 KHATT-line + 13 Muharaf; separate from the 114 PATS text exclusions).
  - Source-image audit (paper): **468** matches (**443** removed before training, **25** retained: 10 HistoricalBooks + 15 Muharaf).
  - Dev panel & checkpoint selection: 60 Misraj pages + 20 KHATT items; checkpoint selection used KITAB & Misraj scores.
- **Qari-OCR-0.4.0:** Qari-OCR-0.4.0 training data includes ~45,000 Seemorg examples; Seemorg-20 is therefore demoted to a disclosed legacy diagnostic.
  - Text screen against `seemorg/books-ocr@ca9e2ab0` (49,084 pages, 1,187,613 units/documents; reviewed HTML and raw OCR text scanned separately) with the same 5-gram and >= 50% Shingle-50 rules as Waraqa's active sources (short-substring rule not applied). Flags are counted in the "Qari Seemorg Text" column and removed by the `unflagged_qari_text` slice in `scores.json`.
- **Recitation-filter refusals (Gemini 3.8 Flash):** the API returned an empty `RECITATION` refusal (its output matched text found on the web or in training data) on `al_ghayah_50` 1/50, `kitab_hindawi` 82/200, `misraj_dococr` 3/400. These pages are scored as empty outputs. A correct transcription of a book that is online also matches web text, so a refusal shows the page's text is online, not that the model memorised it; still, the model may have seen these books, so cloud-model scores on these sets are not clean-test evidence.

### Per-Dataset Upstream Notes

- **`kitab_patsocr`** (`item_level_text_exclusions_published`): 114 PATS-OCR lines excluded via excluded_ids.json (>=50% 50-char shingle overlap with Nuqta synthetic/Wikisource data).
- **`kitab_historicalbooks`** (`all_source_images_in_nuqta_training`): Nuqta README (9274f2a: 10 shared-source) & paper (arXiv:2612.03484 §7) confirm all 10/10 HistoricalBooks source images entered training.
- **`kitab_khattparagraph`** (`shared_source_corpus_disclosed_without_item_ids`): Nuqta README (9274f2a) discloses historical source overlap across the 200 KHATT-paragraph images (part of the 234 shared-source count, separate from 114 PATS text exclusions).
- **`kitab_khatt`** (`shared_source_and_dev_panel_disclosed`): Nuqta README (9274f2a) reports 11 shared-source KHATT-line images (without item IDs) and paper (arXiv:2612.03484 §7) discloses a 20-item KHATT dev panel.
- **`kitab_muharaf`** (`retained_training_images_without_item_ids`): Nuqta README (9274f2a) reports 13 shared-source Muharaf images and paper (arXiv:2612.03484 §7) reports 15 retained Muharaf training images (item IDs not published).
- **`misraj_dococr`** (`dev_panel_and_checkpoint_selection_disclosed`): Nuqta paper (arXiv:2612.03484 §7) discloses a 60-page Misraj dev panel and checkpoint selection using KITAB & Misraj scores.
