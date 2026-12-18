# Arabic table evaluation

The fixtures reproduce the layouts in issues #8 and #14–17. Every case is synthetic development data. There are no permission-cleared real scans in this suite. Treat the numbers as regression checks for these drawings.

## Run locally

From the repository root, use Python 3.12 for the pinned CPU run.

```sh
uv venv --python 3.12
uv pip install -c eval/tables/constraints.txt -e '.[table-eval]'
.venv/bin/python -m eval.tables fetch out/resources
.venv/bin/python -m eval.tables generate out/fixtures --font out/resources/Amiri-Regular.ttf
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.tables score out/fixtures --models out/resources --out out/scores.json
```

Only fetch needs a network connection after installation. It downloads the six ONNX files from [Waraqa revision 6b7b57c](https://huggingface.co/ieasybooks-org/waraqa/tree/6b7b57c6ce46d284612b5995106e5c7d3964c816) and [Amiri Regular 1.002](https://github.com/google/fonts/tree/39d11bc313031c9f68e21a297ce5e4a15cc5365e/ofl/amiri). Existing files in that layout work too. The evaluator verifies SHA-256 digests before inference. It uses one CPU thread per model and the production PDF renderer at 200 dpi capped at 2,200 px. Run the scorer in a separate process. It temporarily observes model and grid calls to capture the exact boxes, predictions and raster used by each page.

The manual **Table evaluation on CPU** workflow uploads the reference manifest and score report. Pull request CI runs the offline tests on Python 3.10 and 3.12 without weights or generation dependencies. To run just the replay and scorer checks, run `python -m pytest tests/test_table_evaluation.py` in a dev environment.

## Read the report

The manual workflow verifies the pinned manifest. Each report includes the runtime checkout SHA when available, environment and model versions, raw predictions, placement inputs and raw replay. Missing counter keys mean zero. The `by_grid_status` subtotals separate grids that were already correct, newly corrected, regressed, still mismatched and excluded.

The generator draws upright, shifted, rotated and interrupted year tables, totals with and without a divider, punctuation and symbol controls, stacked descriptions, a short RTL prefix and a row fully covered by spans. It measures each text fragment in isolation without rules. Truth is in top-down PDF points before rotation. Rows start at the top, columns at the right. Numbers and repeated words have stable, distinct line IDs.

- **Structure** compares start positions and spans for every page, including unmatched tables and incorrect predictions. For a PDF, a fully covered row has no observable boundary. The comparison folds it into the cells spanning it on both sides. The separate export fidelity check preserves the exact logical rows and spans. A predicted grid with an extra row can cause many displacement errors. Use the per-page structure counts to distinguish those from placement failures.
- **Detection** maps box centers back through the drawing transform. A box covering multiple ink centers is merged. Ambiguous or merged hits disqualify the reference even if it also has a clean hit. A reference with multiple disjoint horizontal hits is split into RTL pieces. Overlapping hits are duplicates. The fallback requires a quarter of the ink rectangle. Centers within 0.25 pt of a cell edge are ambiguous. These are geometric heuristics. Inspect the boxes and IDs for close cases.
- **Recognition** gives exact strings among matched references and the printed denominators for numbers, symbols and prose. Divide edits by characters for CER. Decimal omissions are digit-only readings and substitutions include other nonempty strings without the separator. Dash variants have a separate count from exact Unicode matches. A printed underscore or tatweel read as a dash counts as a false dash.
- **Placement** gives correct over eligible matched, nonempty readings in geometry and image modes. Blank OCR and ambiguous or missing detections remain visible as exclusions. Unmatched active detections participate in the replay. Each active box ID must survive exactly once. Signed row and column deltas are positive down and left. Geometry uses raw model predictions. A corrected grid adds a separate geometry-only replay. The image replay must reconstruct the actual output. RTL order uses matched lines in the correct row. Within-cell order requires two or more correctly placed pieces.
- **Export** compares the serialized page, parsed HTML and parsed DOCX with both the original table asset and the printed reference. A structure-only counter accompanies the full text comparison. A faithful export of a recognition error therefore still passes the pipeline check. The HTML check resolves direction on each table using the book wrapper, inherited attributes, inline styles and the tag selectors in the generated stylesheet. It rejects an unknown direction selector.

On 4ffe9bb the pinned run has 15 tables, 11 exact grids, 301 printed items, 293 matched and 292 eligible. Placement is correct for 234 with raw geometry and 235 with pixels. This includes mismatched grids. The earlier larger replay excluded mismatched grids. The manual CPU run checks [per-drawing limits](gates.py). Every case needs one table, a successful image replay, faithful exports and its full printed reference count. Matched, eligible, correctly placed and correctly ordered counts must meet their own minimums. A gain on one page cannot offset a loss on another. The only known placement errors are one row down in the correct column. Each drawing can retain at most its baseline count of these errors. A new displacement fails even when the number of correct placements stays at zero. Four drawings allow known structural errors, with limits on missing and extra cell starts, spans, rows and columns. The other eleven require exact grids. The three controls also require clean detections and unchanged ordering support, including the separate blank quantity and three description pairs.

When a fix lands, reproduce it on the pinned CPU run and tighten the affected limits. Keep the printed references independent of the model.

The offline sample in `tests/data/table-a.json` is the shifted 28.5 pt A capture from the #11 study (model inputs and outputs on the tree merged as 4ffe9bb). Its SHA-256 is `5121c98b7f82760a05876888e630ab525a3d585889819b949f7aabca842f6502`. Reference positions come from the drawing, independently of SLANet+. The test rebuilds the printed rules on a blank raster.
