# Detached Arabic marks and missing rows

A detector can return fewer isolated vowels by losing whole rows. Use this
diagnostic to check both outcomes on the same synthetic print. It makes no
changes to conversion and provides no rule for deleting text on real scans.

At the default threshold, **none of 151 vocalized rows** were intact on
four tightly spaced Amiri Regular book pages. All 151 were intact on their
plain twins. Noto Naskh kept all 151 intact in both views. At the same
1.6 em pitch, neighboring vocalized rows overlapped vertically by 5–11 px
in Amiri Regular and had 3–16 px of clearance in Noto Naskh. This stress
test mixes typeface and clearance. An intact detection can still yield
the wrong text.

## Run from the repository root

Use Python 3.12 in a fresh environment for comparable CPU runs. Only the
fetch step needs the network after installation. Use new output paths.

```sh
python -m pip install -c eval/marks/constraints.txt -e '.[mark-eval]'
python -m eval.marks fetch ../resources
python -m eval.marks score ../resources --out ../report.json --crops ../crops
```

For a smaller run, add `--font Amiri-Regular.ttf`. The default sweep uses
`--thresholds 0.6 0.7` for the line detector's box score. The first is the
production default. Supply distinct values in (0, 1]. Omit `--crops` to skip
writing inspection PNGs. The report includes model, font and Python source
hashes, package versions, reader settings and a pixel hash per image.
Compare like cases on the same machine, checking the settings and pixels.

The six public Waraqa models use the [table benchmark's pinned revision](../tables/resources.py).
[Amiri Regular and Bold](https://github.com/google/fonts/tree/39d11bc313031c9f68e21a297ce5e4a15cc5365e/ofl/amiri)
and [Noto Naskh Arabic Regular](https://github.com/notofonts/noto-fonts/tree/ffebf8c1ee449e544955a7e813c54f9b73848eac/hinted/ttf/NotoNaskhArabic)
are distributed under the SIL Open Font License. The evaluator verifies
file hashes before scoring. No scanned books or external transcriptions are needed.

## Read the report

1. Start with row coverage in `groups`, separately for each font, page
   kind, threshold, spacing and vocalization. Check individual `records` by font, nominal
   size, pitch and effective vertical size at the detector (`detector_px`).
   Each font has eight 1556 × 2200 book pages. Sizes 26, 34, 38 and 44 px
   each run at 1.6 em and 2.15 em baseline spacing. The tight pages stress
   crowded print. `row_gaps` gives the vertical clearance in pixels between
   adjacent rows including vowels, excluding raised controls. Negative
   values mean the vertical extents overlap, even if the glyphs are far
   apart horizontally. `close_pairs` counts gaps of one pixel or less.
   Two short pages test larger glyphs at the detector (about 25 and 28 px). Two more
   add raised letters, digits, an honorific, an ornament and Qur'anic pause
   signs. They sit above the printed ink without touching it. They do not
   model all real footnote markers or interlinear notes.
   The `plain` twin reshapes the text without vowels at the same baselines.
   Base glyphs and their positions can change. The detector-only `unmarked`
   view removes the isolated vowel layer after shaping, preserving all other
   pixels. All three views have identical raised controls. Compare row
   and sign coverage in `unmarked` and `plain` to see the effect of
   reshaping. Only `vocalized` and `plain` include recognition.
2. Inspect `rows` and `annotations` separately. The reference for each is
   its own dark ink (opacity at least 128/255), excluding vowel ink. Union
   coverage below 10% is missed and below 90% is partial. At or above 90%,
   a row is split if no box covers 90% alone. Otherwise it is duplicated
   if another box covers at least 10%, or single. A box covering at least
   10% of two or more rows also flags those rows as merged. Only single,
   unmerged rows count as intact. These cutoffs are diagnostic choices.
   A body box can cover a raised sign completely while dropping it from
   the text. Losing the sign's own detection can even improve the intact
   count. Check `separate_annotations` for signs with a box covering at
   least 90% of the sign and less than 10% of every body row. Of these,
   `recognized_annotations` counts exact, standalone readings retained
   in the ordered text. It misses signs correctly read as part of a row.
   Each sign lists its `separate_boxes` and whether either reader's
   alphabet includes it. All seven Qur'anic pause signs (U+06D6–U+06DC)
   are outside both pinned alphabets. Keep them in the detection counts.
   Compare exact readings with `annotations_in_alphabet` and its subset
   `separate_in_alphabet`. Both runs list the indices of recognized signs.
3. Inspect `detections` and their crops. HarfBuzz shapes each vocalized
   line once. FreeType paints zero-advance glyphs from clusters containing
   only U+064B through U+0652 into the mark layer. Other ink, including
   dots, hamza and ambiguous clusters, stays protected. `confirmed` counts
   detections. A single detection can contain several vowel glyphs. It
   needs dark mark ink and **no** base or annotation ink, even faintly,
   both in the detector box and in the source area of the normal line
   crop. The latter excludes synthetic paper padding. Inspection PNGs
   include that padding. File names give the detection index, box ink and
   source ink. `confusion` classifies the primary readings of confirmed
   marks, counting digits before letters in mixed readings. The stricter
   count can miss detections that touch only the faint edge of a neighboring letter. For inspection
   only, `mostly_marks` and `mostly_marks_in_crop` count boxes and source
   areas with at least 70% mark pixels among dark layer pixels. These sets
   include confirmed marks. `box_pixels` and `source_pixels` count each
   layer independently, so overlapping ink contributes to both. The PNGs
   include both inspection sets and boxes labeled mark, mixed or annotation.
4. Check `ordered` and any `oracle` result. Both use ordinary recognition
   and single-page layout on the upright image. The text skips headers,
   page numbers, figure text, tables and other out-of-flow lines. The reference
   contains body rows only. Genuine raised signs can therefore increase
   the edit count on annotated pages. Keep those controls separate.
   When confirmed marks exist, the oracle omits their detections and
   reruns recognition and layout. Crops, batching and reading order can
   all change. Even identical crops may read differently in a new batch.
   The oracle's `order` indexes its new `readings`. Each `primary` reading
   maps to the original detection at the same position in `kept`.
   Changed crops and readings use original indices.

   **Check row coverage before comparing edits.** Stray letters can match
   missing text by chance. If any body row is not intact, both edit deltas
   are null. The raw counts remain available. These `unscored_oracles`
   stay out of group comparisons. For intact pages, `delta` measures the
   change in folded base-text edits. `strict_delta` retains vowels and
   punctuation using Waraqa's NFC and whitespace normalization. Negative
   values mean fewer edits. Group `improved` and `worse` use base text.
   Inspect the readings and sign counts before interpreting either score.

## Test a proposed deletion rule

After fetching the resources, run a paired comparison in Python. Replace
the identity function below with a function that returns a subset of the
detected boxes in their original order.

```python
from pathlib import Path

from eval.marks.benchmark import compare_suppression
from eval.marks.render import render
from eval.tables.resources import FONT_SHA, checked, models_at

root = Path("../resources")
models = models_at(root)
font = Path(checked(root / "Amiri-Regular.ttf", FONT_SHA))
for sample in render(font, "annotated", 42, 2.6):
    pair = compare_suppression(models, sample, lambda boxes: boxes)
    for side in ("before", "after"):
        view = pair[side]
        print(side, view["confirmed"], view["rows"]["counts"], view["ordered"]["base_edits"])
    print(pair["lost_separate"], pair["lost_recognized"])
```

Each twin gets one detector pass. If the rule drops boxes, recognition
and layout run again with the retained boxes. Neither side uses the
oracle. `lost_separate` lists the indices of signs that lost their own
detection. `lost_recognized` lists those that lost an exact standalone
reading, even if the box survived. Inspect both lists on the vocalized
and plain twins. Deleting a real sign can lower the body-only edit count.

## Interpreting a threshold change

On the pinned models, the vocalized 26 px Amiri Regular stress page at
1.6 em had overlapping vertical extents for all 49 neighboring pairs.
The detector missed 26 of 50 rows at 0.60 and 44 at 0.70, with zero
confirmed marks at either threshold. At 44 px and 2.15 em in the same
font, the confirmed count fell from three to two and one row was lost.
The higher threshold also lost plain rows. At 26 px and 2.15 em it
missed eight plain rows and three vocalized rows in Amiri Regular.
Compare each size at both spacings before drawing conclusions.

The input is already upright. The diagnostic skips orientation search,
book-wide rules and optional dense, recovery and deskew retries.
The repeated phrases, clean backgrounds and known ink layers cannot establish
how often the same errors occur in books or whether discarding a small
detection is safe. Inspect real scans before changing a detector.
