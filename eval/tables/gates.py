"""Per-drawing regression limits for the pinned CPU run."""

from collections import Counter
from dataclasses import dataclass, field

from . import CASES


@dataclass(frozen=True)
class Baseline:
    references: int
    matched: int
    eligible: int
    correct: int
    rtl_rows: int
    ordered_cells: int = 0
    control: bool = False
    errors: dict[str, int] = field(default_factory=dict)


MISSED_TOTAL = dict(missed_spans=1, missing_cells=1, extra_cells=2)
BASELINES = {
    "a-upright": Baseline(24, 24, 24, 24, 6, control=True),
    "a-shifted": Baseline(24, 24, 24, 24, 6),
    "a-extra-row": Baseline(24, 24, 24, 0, 0, errors=dict(extra_rows=1, extra_cells=4)),
    "a-negative": Baseline(24, 24, 24, 15, 6),
    "a-positive": Baseline(24, 24, 24, 1, 0, errors=dict(extra_rows=1, false_spans=1, missing_cells=3, extra_cells=5)),
    "a-broken": Baseline(24, 24, 24, 23, 6),
    "a-punctuation": Baseline(24, 24, 24, 24, 6),
    "b-separate": Baseline(19, 19, 19, 19, 5, control=True),
    "b-merged": Baseline(19, 19, 19, 19, 5, errors=MISSED_TOTAL),
    "b-shifted": Baseline(19, 18, 18, 18, 5, errors=MISSED_TOTAL),
    "b-marks": Baseline(19, 18, 17, 17, 5),
    "c-upright": Baseline(15, 15, 15, 15, 4, 3, control=True),
    "c-tight": Baseline(15, 11, 11, 11, 4, 1),
    "c-fragments": Baseline(16, 14, 14, 14, 4, 2),
    "c-covered": Baseline(11, 11, 11, 11, 3, 2),
}
STRUCTURE_ERRORS = (
    "missing_rows",
    "extra_rows",
    "missing_columns",
    "extra_columns",
    "missed_spans",
    "false_spans",
    "missing_cells",
    "extra_cells",
)


def gates(page):
    if "error" in page:
        return [page["error"]]
    name = page["name"]
    if name not in BASELINES or BASELINES.keys() != CASES.keys():
        return ["Missing or unexpected fixture baseline"]
    base = BASELINES[name]
    m = Counter(page["metrics"])
    errors = []
    if not all(m[f"{kind}_matches_pipeline"] for kind in ("json", "html", "docx")):
        errors.append("Export changed the grid or its contents")
    if m["one_table"] != 1 or m["excluded_pages"] or m["image_fallback_pages"]:
        errors.append("Expected one table with image-assisted placement")
    if m["replay_matches_pipeline"] != 1:
        errors.append("Missing replay or ID replay differs from actual readings")
    if m["references"] != base.references:
        errors.append("Printed reference count changed")
    if not m["exact_grids"] and (not base.errors or not any(m[k] for k in STRUCTURE_ERRORS)):
        errors.append("Unexpected grid mismatch")
    for key in STRUCTURE_ERRORS:
        limit = base.errors.get(key, 0)
        if m[key] > limit:
            errors.append(f"{key} increased to {m[key]} (limit {limit})")
    for key, minimum in (
        ("matched", base.matched),
        ("image_eligible", base.eligible),
        ("image_correct", base.correct),
        ("image_correct_rtl", base.rtl_rows),
        ("image_correct_cell_order", base.ordered_cells),
    ):
        if m[key] < minimum:
            errors.append(f"{key} fell to {m[key]} (minimum {minimum})")
    # Even a line already one row too low can move to a wrong column.
    if m["image_wrong_column"] or m["image_wrong_row"] > base.eligible - base.correct:
        errors.append("More misplaced rows or columns than the baseline allows")
    for key, count in m.items():
        if key.startswith("image_delta_") and key != "image_delta_1_0" and count:
            errors.append(f"Unexpected placement displacement {key} ({count})")
    if m["image_ordered_rows"] != m["image_correct_rtl"] or m["image_ordered_cells"] != m["image_correct_cell_order"]:
        errors.append("RTL or within-cell order changed")
    if base.control:
        if any(m[k] for k in ("duplicate", "split", "merged", "missing", "unmatched", "ambiguous")):
            errors.append("Control detection changed")
        if m["image_ordered_rows"] != base.rtl_rows or m["image_ordered_cells"] != base.ordered_cells:
            errors.append("Control ordering support changed")
    if name == "b-separate" and not any((v["row"], v["col"], v["text"]) == (4, 1, "") for v in page["actual"]):
        errors.append("Lost the separate blank cell")
    return errors
