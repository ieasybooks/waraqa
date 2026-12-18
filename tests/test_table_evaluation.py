"""Fast offline checks for the table benchmark. No models, PDF renderer or fonts needed."""

import json
from pathlib import Path

import numpy as np
import pytest

from eval.tables import CASES
from eval.tables.gates import BASELINES, gates
from eval.tables.grids import serialized, starts, structure
from eval.tables.metrics import match, placement, recognition
from eval.tables.pipeline import score_page
from waraqa.book.page import Asset, Page
from waraqa.book.tables import Cell, grid_table


def test_replay_actual_shifted_predictions():
    sample = json.loads((Path(__file__).parent / "data/table-a.json").read_text())
    cells = [Cell(tuple(b), *divmod(i, 4)) for i, b in enumerate(sample["predictions"])]
    boxes = sample["lines"]
    lines = {i: (r, c, "", b) for i, ((r, c), b) in enumerate(zip(sample["truth_rtl"], boxes))}
    assert len(lines) == len(boxes) == 24
    tokens = [f"id{i}" for i in lines]
    matched = {i: [i] for i in lines}
    pixels = np.full((1020, 1420), 255, np.uint8)
    for x in [157, 432, 771, 1111, 1399]:
        pixels[365:993, x - 1 : x + 2] = 0
    for y in [365, 470, 574, 679, 783, 888, 992]:
        pixels[y - 1 : y + 2, 157:1400] = 0
    geometry = grid_table(cells, boxes, tokens)
    dry, _ = placement(lines, matched, tokens, starts(geometry.rows, geometry.spans))
    assert dry["eligible"] == 24 and dry["wrong_column"] == 0
    assert dry["correct"] == 23 and dry["wrong_row"] == 1
    table = grid_table(cells, boxes, tokens, gray=pixels, table_box=sample["box"])
    stats, issues = placement(lines, matched, tokens, starts(table.rows, table.spans))
    assert stats["correct"] == 24 and not issues


LINES = {
    "upper": (0, 0, "٥٫٢", (10, 10, 40, 20)),
    "lower": (0, 0, "٥٫٢", (10, 32, 40, 45)),
    "price": (1, 1, "—", (10, 70, 30, 73)),
}
MATCHED = {"upper": [0], "lower": [1], "price": [2]}
TAGS = ["a", "b", "c"]


def test_scoring_separates_repeated_readings_from_assignment_and_order():
    actual = starts([["a b", ""], ["", "c"]], [])
    assert not placement(LINES, MATCHED, TAGS, actual)[1]
    rec, errors = recognition(LINES, MATCHED, ["٥٢", "٥٫٢", "-"])
    assert rec["number_exact"] == 1 and rec["separator_omissions"] == 1
    assert rec["symbol_exact"] == 0 and len(errors) == 2
    moved = starts([["a", ""], ["b", "c"]], [])
    m, issues = placement(LINES, MATCHED, TAGS, moved)
    assert m["wrong_row"] == 1 and m["wrong_column"] == 0
    assert issues == [dict(id="lower", expected=[0, 0], actual=[1, 0], row_delta=1, col_delta=0)]
    column, err = placement(LINES, MATCHED, TAGS, starts([["a b", ""], ["c", ""]], []))
    assert column["wrong_column"] == 1 and err[0]["col_delta"] == -1
    order, errors = placement(LINES, MATCHED, TAGS, starts([["b a", ""], ["", "c"]], []))
    assert order["correct"] == 3 and order["correct_cell_order"] == 0
    assert errors == [dict(cell=[0, 0], expected=["a", "b"], actual=["b", "a"])]
    with pytest.raises(ValueError, match="multiplicity"):
        placement(LINES, MATCHED, TAGS, starts([["a a", ""], ["", "c"]], []))


@pytest.mark.parametrize(
    ("boxes", "expected"),
    [
        ([], ["missing", "missing", "missing"]),
        ([(10, 10, 40, 20)] * 2, ["duplicate", "missing", "missing"]),
        ([(10, 10, 40, 45)], ["merged", "missing"]),
        ([(10, 10, 24, 20), (26, 10, 40, 20)], ["missing", "missing", "split"]),
        ([(10, 10, 40, 20), (10, 32, 40, 45)], ["missing"]),
    ],
)
def test_detection_failures_are_distinct(boxes, expected):
    case = dict(page=[50, 100], scale=1, angle=0, cells=[dict(row=0, col=0, box=[0, 0, 50, 100])])
    matched, issues = match(case, LINES, boxes)
    assert sorted(i["kind"] for i in issues) == expected
    assert any("price" in i["ids"] and i["kind"] == "missing" for i in issues)
    assert "price" not in matched
    if "split" in expected:
        assert matched["upper"] == [1, 0]


def test_page_angle_is_inverted_and_boundary_center_is_excluded():
    case = dict(
        page=[100, 100],
        scale=2,
        angle=90,
        cells=[dict(row=0, col=0, box=[0, 0, 50, 100]), dict(row=0, col=1, box=[50, 0, 100, 100])],
    )
    lines = {"n": (0, 0, "١", (15, 25, 25, 35)), "m": (0, 1, "٢", (48, 70, 52, 75))}
    matched, issues = match(case, lines, [(50, 150, 70, 170), (140, 90, 150, 110)])
    assert matched == {"n": [0]}
    assert issues == [dict(kind="ambiguous", boxes=[1], ids=["m"])]


def test_real_serializers_keep_covered_row_and_rtl_starts_after_colspan():
    rows = [["title", "٩"], [], ["total", "-", "١٤٨٥٠"]]
    spans = [[[2, 2], [2, 2]], [], [[1, 2], [1, 1], [1, 1]]]
    asset = Asset("table", (0, 0, 200, 300), "t.png", 1, cells=rows, spans=spans)
    page = Page("p", 200, 300, [], [], [], [asset])
    expected = {
        (0, 0, 2, 2): "title",
        (0, 2, 2, 2): "٩",
        (2, 0, 1, 2): "total",
        (2, 2, 1, 1): "-",
        (2, 3, 1, 1): "١٤٨٥٠",
    }
    assert serialized(page) == {k: [expected] for k in ["json", "html", "docx"]}
    false = starts([["title", "", "٩", ""], ["", "", "", ""], ["total", "", "-", "١٤٨٥٠"]], [])
    assert structure(expected, false)["missed_spans"] == 3
    assert structure(false, expected)["false_spans"] == 3
    assert structure(expected, false)["exact_grids"] == 0


@pytest.mark.parametrize(
    "markup",
    [
        '<table dir="ltr">',
        '<table dir="auto">',
        '<table style="direction: LTR !important">',
        '<table style="direction:rtl;direction:ltr">',
        '<table style="direction:ltr!important;direction:rtl">',
        '<div dir="ltr"><table>',
        '<div style="direction:ltr"><table>',
    ],
)
def test_html_checks_direction_before_parsing_cells(monkeypatch, markup):
    from waraqa.book.render import BookRenderer

    asset = Asset("table", (0, 0, 200, 100), "t.png", 1, cells=[["١", "٢"]])
    page = Page("p", 200, 100, [], [], [], [asset])
    chunks = BookRenderer().render([page])
    mutated = "".join(chunks).replace("<table>", markup)
    monkeypatch.setattr(BookRenderer, "render", lambda self, pages: [mutated])
    with pytest.raises(ValueError, match="RTL HTML"):
        serialized(page)


def test_html_table_inherits_document_styles_but_not_sibling_or_cell_direction(monkeypatch):
    from eval.tables import grids
    from waraqa.book import render

    asset = Asset("table", (0, 0, 200, 100), "t.png", 1, cells=[["١", "٢"]])
    page = Page("p", 200, 100, [], [], [], [asset])
    for css in ("body{/* book */ direction:ltr}", "table{direction:ltr}", "html{direction:ltr}"):
        monkeypatch.setattr(render, "CSS", css)
        with pytest.raises(ValueError, match="RTL HTML"):
            serialized(page)
    for css in ("table.ltr{direction:ltr}", "@media print{table{direction:rtl}}"):
        monkeypatch.setattr(render, "CSS", css)
        with pytest.raises(ValueError, match="Unsupported"):
            serialized(page)
    monkeypatch.setattr(render, "CSS", "")
    monkeypatch.setattr(grids, "html_document", lambda title, body: f"<html><body>{body}</body></html>")
    with pytest.raises(ValueError, match="RTL HTML"):
        serialized(page)
    markup = '<div dir="ltr"><table dir="RTL"><tr><td dir="ltr">١</td><td>٢</td></tr></table></div>'
    monkeypatch.setattr(render.BookRenderer, "render", lambda self, pages: [markup])
    assert serialized(page)["html"] == [starts(asset.cells, [])]
    monkeypatch.setattr(grids, "html_document", render.html_document)
    monkeypatch.setattr(render, "CSS", "table{direction:ltr!important}")
    markup = '<table style="direction:rtl"><tr><td>١</td><td>٢</td></tr></table>'
    with pytest.raises(ValueError, match="RTL HTML"):
        serialized(page)
    monkeypatch.setattr(render, "CSS", "pre{direction:ltr}")
    markup = "<pre>code</pre><hr/><table><tr><td>١</td><td>٢</td></tr></table>"
    assert serialized(page)["html"] == [starts(asset.cells, [])]


def passing_metrics(references, matched, eligible, correct, rows, cells=0):
    return dict(
        one_table=1,
        exact_grids=1,
        references=references,
        matched=matched,
        image_eligible=eligible,
        image_correct=correct,
        image_ordered_rows=rows,
        image_correct_rtl=rows,
        image_ordered_cells=cells,
        image_correct_cell_order=cells,
        replay_matches_pipeline=1,
        json_matches_pipeline=1,
        html_matches_pipeline=1,
        docx_matches_pipeline=1,
    )


def test_gates_reject_lost_blank():
    m = passing_metrics(19, 19, 19, 19, 5)
    page = dict(name="b-separate", metrics=m, actual=[dict(row=4, col=1, text="")])
    assert not gates(page)
    page["actual"][0]["text"] = "-"
    assert gates(page)


def test_every_drawing_has_a_baseline_and_rejects_a_missing_table():
    assert BASELINES.keys() == CASES.keys()
    empty = Page("p", 200, 100, [], [], [], [])
    for name, base in BASELINES.items():
        report = score_page(dict(name=name, split="development", cells=[], scale=1, page=[200, 100]), empty, [], [])
        assert report["metrics"]["html_matches_pipeline"] == 1
        assert "Expected one table with image-assisted placement" in gates(report)
        m = passing_metrics(
            base.references, base.matched, base.eligible, base.correct, base.rtl_rows, base.ordered_cells
        )
        for kind in ("json", "html", "docx"):
            page = dict(name=name, metrics=m | {f"{kind}_matches_pipeline": 0}, actual=[])
            assert "Export changed the grid or its contents" in gates(page)
    assert gates(dict(name="unknown", metrics=passing_metrics(24, 24, 24, 24, 6)))


def test_imperfect_grid_allows_improvements_but_rejects_losses_even_at_zero_correct():
    m = passing_metrics(24, 24, 24, 0, 0)
    page = dict(name="a-extra-row", metrics=m)
    assert not gates(page)
    m.update(exact_grids=0, extra_rows=1, extra_cells=4)
    assert not gates(page)
    for change in [
        dict(matched=23),
        dict(image_eligible=23),
        dict(image_wrong_column=1),
        dict(image_wrong_row=25),
        dict(references=25),
        dict(one_table=0),
        dict(image_fallback_pages=1),
        dict(excluded_pages=1),
        dict(extra_rows=0, extra_cells=0),
        dict(extra_cells=5),
        dict(extra_rows=2),
        dict(false_spans=1),
        dict(missed_spans=1),
        dict(missing_cells=1),
        dict(missing_rows=1),
        dict(missing_columns=1),
        dict(extra_columns=1),
    ]:
        assert gates(dict(name="a-extra-row", metrics=m | change)), change
    del m["replay_matches_pipeline"]
    assert gates(page)


def test_wrong_columns_or_larger_shifts_cannot_hide_behind_zero_correct():
    lines = {i: (*divmod(i, 4), "٩", ()) for i in range(24)}
    matched = {i: [i] for i in lines}
    tokens = [f"b{i}" for i in lines]
    rows = [tokens[i : i + 4] for i in range(0, 24, 4)]
    blank = [""] * 4
    m = passing_metrics(24, 24, 24, 0, 0)
    m.update(exact_grids=0, extra_rows=1, extra_cells=4)
    for moved, fails in [
        (rows, False),
        ([row[1:] + row[:1] for row in rows], True),
        (rows[2:] + rows[:2], True),
    ]:
        stats, _ = placement(lines, matched, tokens, starts([blank, *moved], []))
        assert stats["correct"] == 0
        metrics = m | {f"image_{k}": v for k, v in stats.items()}
        assert bool(gates(dict(name="a-extra-row", metrics=metrics))) == fails


def test_a_missed_merged_cell_does_not_hide_an_extra_missing_unit_cell():
    expected = starts([["a", "b"], ["total"]], [[(1, 1), (1, 1)], [(1, 2)]])
    m = passing_metrics(19, 18, 18, 18, 5)
    for rows, fails in [([["a", "b"], ["total", ""]], False), ([["a"], ["total", ""]], True)]:
        measured = structure(expected, starts(rows, []))
        assert measured["extra_cells"] == 2
        assert bool(gates(dict(name="b-shifted", metrics=m | measured))) == fails


def test_fragments_need_placement_and_order_on_the_same_drawing():
    m = passing_metrics(16, 14, 14, 14, 4, 2)
    assert not gates(dict(name="c-fragments", metrics=m))
    for change in [
        dict(image_correct=13),
        dict(image_correct_rtl=3),
        dict(image_ordered_rows=3, image_correct_rtl=3),
        dict(image_correct_cell_order=1),
        dict(image_ordered_cells=1, image_correct_cell_order=1),
        dict(exact_grids=0),
    ]:
        assert gates(dict(name="c-fragments", metrics=m | change))


def test_false_decimals_and_dashes_are_separate_from_omissions():
    lines = {i: (0, i, s, ()) for i, s in enumerate(["٥,٠", "٥،٢", "١٬٢٣٤", "ـ", "_", "–", "٥٫٤"])}
    stats, errors = recognition(lines, {i: [i] for i in lines}, ["٥٫٠", "٥٫٢", "١٫٢٣٤", "-", "—", "-", ""])
    assert stats["false_decimal"] == 3 and stats["false_dash"] == 2
    assert stats["dash_variant"] == 1 and stats["symbol_exact"] == 0
    assert stats["decimal_empty"] == 1 and stats["empty_reads"] == 1


def test_missing_and_fallback_tables_remain_in_the_denominators():
    case = dict(
        name="x",
        split="development",
        page=[200, 100],
        angle=0,
        scale=1,
        cells=[
            dict(row=0, col=0, span=[1, 1], box=[0, 0, 100, 100], lines=[dict(id="a", text="٣", box=[30, 30, 60, 60])])
        ],
    )
    page = Page("p", 200, 100, [], [], [], [])
    missed = score_page(case, page, [], [])["metrics"]
    assert missed["missing_rows"] == missed["number_unmatched"] == missed["image_excluded"] == 1
    page.assets = [Asset("table", (0, 0, 200, 100), "x.png", 1, cells=[["٣"]])]
    report = score_page(case, page, [[]], [([], [(25, 25, 66, 66)], ["٣"], {})])
    assert report["grid_source"] == "fallback"
    assert report["metrics"]["image_excluded"] == report["metrics"]["number_exact"] == 1
    assert report["metrics"]["image_fallback_pages"] == 1


def test_conflicting_boxes_exclude_every_affected_reference():
    case = dict(
        page=[100, 100],
        scale=1,
        angle=0,
        cells=[dict(row=0, col=0, box=[0, 0, 50, 100]), dict(row=0, col=1, box=[50, 0, 100, 100])],
    )
    for second in [(15, 10, 85, 20), (15, 10, 95, 20), (10, 10, 40, 45)]:
        matched, errors = match(case, LINES, [(10, 10, 40, 20), second])
        assert "upper" not in matched
        kinds = {e["kind"] for e in errors if "upper" in e["ids"]}
        assert "duplicate" in kinds and kinds & {"merged", "ambiguous"}


def test_control_checks_do_not_cancel_out_or_pass_without_support():
    m = passing_metrics(15, 15, 15, 15, 4, 3)
    assert not gates(dict(name="c-upright", metrics=m))
    for changed in [
        dict(image_ordered_cells=4),
        dict(image_ordered_rows=0, image_correct_rtl=0),
        dict(unmatched=1),
        dict(split=1),
        dict(replay_matches_pipeline=0),
    ]:
        assert gates(dict(name="c-upright", metrics=m | changed))


def test_covered_row_is_observable_only_in_logical_export():
    from eval.tables.grids import visible

    logical = starts([["a", "b"], [], ["c", "d"]], [[(2, 1), (2, 1)], [], [(1, 1), (1, 1)]])
    printed = starts([["a", "b"], ["c", "d"]], [])
    assert visible(logical) == visible(printed)
    partial = starts([["a", "b"], ["x"], ["c", "d"]], [[(2, 1), (1, 1)], [(1, 1)], [(1, 1), (1, 1)]])
    assert visible(partial) == partial
    with pytest.raises(ValueError, match="Overlapping"):
        starts([["a", "b"], ["x"]], [[(1, 1), (2, 1)], [(1, 2)]])


def test_reconciliation_keeps_raw_predictions_and_independent_denominators():
    from eval.tables.metrics import reference
    from eval.tables.pipeline import grid_status

    boxes = [(65, 10, 85, 30), (12, 10, 28, 30)]
    texts = ["٥٫٢", "٩"]
    case = dict(
        name="example",
        split="development",
        page=[100, 50],
        angle=0,
        scale=1,
        cells=[
            dict(
                row=0,
                col=i,
                span=[1, 1],
                box=[50 - 50 * i, 0, 100 - 50 * i, 50],
                lines=[dict(id=str(i), text=t, box=b)],
            )
            for i, (b, t) in enumerate(zip(boxes, texts))
        ],
    )
    fixed = [Cell((0, 0, 50, 50), 0, 0), Cell((50, 0, 100, 50), 0, 1)]
    raw = [*fixed, Cell((0, 50, 50, 80), 1, 0), Cell((50, 50, 100, 80), 1, 1)]
    asset = Asset("table", (0, 0, 100, 50), "x.png", 1, cells=[texts])
    page = Page("x", 100, 50, [], [], [], [asset])
    calls = [(fixed, boxes, texts, dict(table_box=asset.box))]
    report = score_page(case, page, [raw], calls)
    assert grid_status(report) == "newly_exact"
    assert report["metrics"]["raw_extra_rows"] == 1
    assert report["metrics"]["corrected_geometry_correct"] == 2
    assert len(report["raw_predictions"][0]) == len(report["raw_replay"]) == 4
    assert len(report["placements"][0]["cells"]) == 2
    assert report["placements"][0]["table_box"] == asset.box
    for predictions, inputs in [([[]], calls), ([], []), ([fixed], [(fixed, boxes, ["", ""], {})])]:
        m = score_page(case, page, predictions, inputs)["metrics"]
        for name in ("geometry", "image"):
            assert m[name + "_printed"] == m[name + "_eligible"] + m[name + "_excluded"] == 2
        assert m["raw_grids"] == m["grids"] == 1
        assert m["decimal_printed"] == m["decimal_matched"] + m["decimal_unmatched"] == 1
    page.assets.append(asset)
    m = score_page(case, page, [fixed, fixed], calls * 2)["metrics"]
    assert m["decimal_unmatched"] == m["raw_grids"] == m["excluded_pages"] == 1
    case["cells"][1]["lines"][0]["id"] = "0"
    with pytest.raises(ValueError, match="Duplicate reference ID"):
        reference(case)


def test_corrupt_input_rejected_before_model_load(tmp_path):
    from eval.tables.pipeline import score
    from eval.tables.resources import FONT_SHA, checked

    manifest = tmp_path / "truth.json"
    manifest.write_text(json.dumps(dict(schema=1, source="synthetic", font_sha256=FONT_SHA, cases=[])))
    with pytest.raises(ValueError, match="Missing"):
        score(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        checked(manifest, FONT_SHA)
