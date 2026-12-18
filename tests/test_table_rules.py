"""Placement when the page contains printed table rules."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from waraqa.book.analyze import _assets
from waraqa.book.layout_detector import Region
from waraqa.book.tables import Cell, grid_table


def ruled_page(xs, ys, *, paper=255, ink=0):
    page = np.full((ys[-1] + 4, xs[-1] + 4), paper, np.uint8)
    for y in ys:
        page[y - 1 : y + 2, xs[0] : xs[-1] + 1] = ink
    for x in xs:
        page[ys[0] : ys[-1] + 1, x - 1 : x + 2] = ink
    return page


@pytest.mark.parametrize(
    ("row", "line", "upper", "lower", "layout"),
    [
        (3, (352, 722, 417, 788), (670, 739), (769, 843), (155, 363, 1398, 992)),
        (4, (352, 830, 419, 889), (765, 841), (877, 954), (155, 364, 1398, 992)),
    ],
)
def test_assets_use_printed_rows_when_predictions_favor_next_year(row, line, upper, lower, layout):
    # Two variants of issue #8 A, using the measured row envelopes and printed rules.
    xs, ys = [157, 432, 771, 1111, 1399], [365, 470, 574, 679, 783, 888, 992]
    bands = list(zip(ys, ys[1:]))
    bands[row : row + 2] = [upper, lower]
    cells = [
        Cell((x0, y0, x1, y1), r, c) for r, (y0, y1) in enumerate(bands) for c, (x0, x1) in enumerate(zip(xs, xs[1:]))
    ]

    class Model:
        def cells(self, gray, box):
            return cells

    image = Image.fromarray(ruled_page(xs, ys))
    assets, _, _ = _assets("page", image, [Region("table", layout, 0.99)], [line], ["ratio"], table_model=Model())
    assert assets[0].cells[row] == ["", "", "", "ratio"]
    assert assets[0].cells[row + 1] == [""] * 4


# Both predicted divisions are at 80. The printed divisions are at 120.
LAYOUT = (20, 20, 220, 220)
LINE = (90, 90, 110, 110)
CELLS = [
    Cell((20, 20, 80, 80), 4, 2),
    Cell((80, 20, 220, 80), 4, 3),
    Cell((20, 80, 80, 220), 5, 2),
    Cell((80, 80, 220, 220), 5, 3),
]


def place(page, *, cells=CELLS, line=LINE, layout=LAYOUT):
    table = grid_table(cells, [line], ["x"], gray=page, table_box=layout)
    assert table is not None
    return table.rows


def test_axes_are_independent_and_layout_edges_allow_padding():
    full = [20, 120, 220]
    outer = [20, 220]
    assert place(ruled_page(full, full), layout=(23, 24, 218, 219)) == [["", "x"], ["", ""]]
    assert place(ruled_page(outer, full)) == [["x", ""], ["", ""]]
    assert place(ruled_page(full, outer)) == [["", ""], ["", "x"]]
    assert place(ruled_page(outer, outer)) == [["", ""], ["x", ""]]


def test_vertical_rules_alone_preserve_row_evidence_from_neighboring_cells():
    # The left column alone favors the second row, but its neighbor shows
    # how far the first row extends. A gap in a rule leaves only column evidence.
    cells = [
        Cell((20, 20, 80, 74), 0, 0),
        Cell((80, 20, 220, 94), 0, 1),
        Cell((20, 105, 80, 215), 1, 0),
        Cell((80, 106, 220, 218), 1, 1),
    ]
    page = ruled_page([20, 120, 220], [20, 120, 220])
    page[119:122, 108:118] = 255
    assert place(page, cells=cells, line=(60, 70, 90, 115)) == [["", "x"], ["", ""]]


@pytest.mark.parametrize(("paper", "ink"), [(255, 176), (182, 49), (180, 164)])
def test_visible_light_rules_and_off_white_paper(paper, ink):
    assert place(ruled_page([20, 220], [20, 120, 220], paper=paper, ink=ink)) == [["x", ""], ["", ""]]


def test_separate_tables_use_page_coordinates_and_identify_the_affected_asset(caplog):
    class Model:
        def cells(self, gray, box):
            left, top, right, bottom = box
            return [Cell((left, top, right, top + 60), 0, 0), Cell((left, top + 60, right, bottom), 1, 0)]

    page = np.vstack([ruled_page([20, 220], [20, 120, 220]), ruled_page([20, 220], [20, 80, 220])])
    regions = [Region("table", LAYOUT, 0.99), Region("table", (20, 244, 220, 444), 0.99)]
    assets, _, _ = _assets(
        "page", Image.fromarray(page), regions, [LINE, (90, 314, 110, 334)], ["a", "b"], table_model=Model()
    )
    assert [a.cells for a in assets] == [[["a"], [""]], [[""], ["b"]]]
    assert assets[0].file in caplog.text and assets[1].file not in caplog.text


def test_shading_and_dotted_leaders_are_not_separators():
    thick = ruled_page([20, 220], [20, 120, 220])
    thick[110:140, 20:220] = 0
    dotted = ruled_page([20, 220], [20, 120, 220])
    dotted[119:122, 30:220:5] = 255
    assert place(thick) == [["", ""], ["x", ""]]
    assert place(dotted) == [["", ""], ["x", ""]]


@pytest.mark.parametrize(
    "page",
    [
        pytest.param(ruled_page([20, 220], [20, 120, 130, 220]), id="double-rule"),
        pytest.param(ruled_page([20, 220], [20, 120, 210]), id="caption-inside-layout"),
        pytest.param(ruled_page([20, 220], [20, 160, 220]), id="center-in-wrong-row"),
        pytest.param(ruled_page([20, 220], [20, 120, 220], paper=180, ink=165), id="low-contrast"),
        pytest.param(np.zeros((225, 225), np.uint8), id="flat"),
        pytest.param(np.zeros((225, 225, 3), np.uint8), id="rgb"),
        pytest.param(np.empty((0, 0), np.uint8), id="empty"),
        pytest.param(ruled_page([20, 220], [20, 120, 220]).astype(float), id="float"),
    ],
)
def test_unreliable_rulings_fall_back_to_predicted_cells(page):
    assert place(page) == [["", ""], ["x", ""]]


@pytest.mark.parametrize("gap", [0, 1, 3])
def test_distractor_replacing_missing_rule_cuts_text_but_passes_cell_center_check(gap):
    page = ruled_page([20, 220], [20, 120, 220])
    page[119:122, 80 : 80 + gap] = 255
    boxes = [LINE, (30, 105, 70, 142)]
    for text, expected in [("other", [["", ""], ["x", "other"]]), (" ", [["x", ""], ["", ""]])]:
        table = grid_table(CELLS, boxes, ["x", text], gray=page, table_box=LAYOUT)
        assert table is not None and table.rows == expected


def test_entire_stroke_is_ambiguous_even_where_it_stops_short_of_a_line():
    page = ruled_page([20, 220], [20, 120, 220])
    page[119:122, 160:220] = 255
    for center in [119, 120, 121, 122]:
        assert place(page, line=(170, center - 5, 190, center + 5)) == [["", ""], ["x", ""]]
    assert place(page, line=(160, 113, 190, 123)) == [["x", ""], ["", ""]]


def test_unreliable_topology_disables_raster_matching():
    page = ruled_page([20, 120, 220], [20, 120, 220])
    for cells in (CELLS[1:], [*CELLS, CELLS[0]], [Cell(CELLS[0].box, 4, 2, rowspan=0), *CELLS[1:]]):
        assert place(page, cells=cells)[-1] == ["x", ""]


@pytest.mark.parametrize("bottom", [55, 75, 78])
def test_partial_rule_in_merged_header_does_not_cut_its_text(bottom):
    cells = [Cell((20, 20, 220, 75), 4, 2, colspan=2), *CELLS[2:]]
    page = ruled_page([20, 120, 220], [20, 75, 220])
    page[22:74, 119:122] = 255
    page[32:54:5, 90:148] = 0  # Text ink aligned with a rule in the body.
    table = grid_table(cells, [(80, 30, 160, bottom), LINE], ["title", "x"], gray=page, table_box=LAYOUT)
    assert table is not None and table.rows == [["title"], ["", "x"]]
    assert table.spans == [[(1, 2)], [(1, 1), (1, 1)]]


def test_rule_can_select_row_with_no_cell_starts():
    cells = [
        Cell((20, 20, 80, 130), 0, 0, rowspan=2),
        Cell((80, 20, 220, 130), 0, 1, rowspan=2),
        Cell((20, 130, 220, 220), 2, 0, colspan=2),
    ]
    page = ruled_page([20, 220], [20, 80, 160, 220])
    assert place(page, cells=cells, line=(40, 135, 60, 150)) == [["", "x"], [], [""]]


@pytest.mark.parametrize("line", [(25, 150, 125, 174), (25, 150, 115, 190)])
def test_vertical_rules_still_allow_text_in_the_bottom_of_a_rowspan(line):
    cells = [
        Cell((20, 20, 120, 175), 0, 0, rowspan=2),
        Cell((120, 20, 220, 60), 0, 1),
        Cell((120, 80, 220, 115), 1, 1),
        Cell((20, 180, 120, 220), 2, 0),
        Cell((120, 180, 220, 220), 2, 1),
    ]
    page = ruled_page([20, 120, 220], [20, 220])
    assert place(page, cells=cells, line=line) == [["", "x"], [""], ["", ""]]


def test_rule_coverage_is_relative_to_the_unpadded_table():
    page = ruled_page([20, 220], [20, 120, 220])
    page[119:122, 140:] = 255
    assert place(page) == [["x", ""], ["", ""]]
    page[119:122, 120:] = 255
    assert place(page) == [["", ""], ["x", ""]]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_invalid_line_cannot_prevent_assignment_of_other_text(bad):
    page = ruled_page([20, 120, 220], [20, 120, 220])
    table = grid_table(CELLS, [LINE, (90, 90, bad, 110)], ["good", "bad"], gray=page, table_box=LAYOUT)
    assert table is not None and "good" in table.rows[0][1].split()
    assert sorted(word for row in table.rows for cell in row for word in cell.split()) == ["bad", "good"]


@pytest.mark.parametrize(("gap", "trusted"), [(1, True), (2, True), (3, False)])
def test_sparse_damage_is_measured_against_original_ink(gap, trusted):
    page = ruled_page([20, 220], [20, 120, 220])
    page[119:122, 115 : 115 + gap] = 255
    assert place(page) == ([["x", ""], ["", ""]] if trusted else [["", ""], ["x", ""]])


def test_short_dashes_and_specks_cannot_bridge_a_divider():
    for cuts in (range(32, 220, 14), [115, 119]):
        page = ruled_page([20, 220], [20, 120, 220])
        page[119:122, list(cuts)] = 255
        assert place(page) == [["", ""], ["x", ""]]


def tilted_grid(angle, *, paper=255, pen=0, damaged=False, merged=False, missing=False, outliers=()):
    image = np.full((400, 1360), paper, np.uint8)
    for i, x in enumerate(range(80, 1281, 300)):
        top = 160 if merged and 0 < i < 4 else 80
        cv2.line(image, (x, top), (x, 320), pen, 2)
    for y in range(80, 321, 80):
        if not missing or y != 320:
            cv2.line(image, (80, y), (1280, y), pen, 2)
    if damaged:
        image[76:85, 655:657] = paper
        image[157:164, 665:668] = paper
    matrix = cv2.getRotationMatrix2D((680, 200), angle, 1)

    def envelope(x0, y0, x1, y1):
        pts = np.array([[x, y, 1] for x in (x0, x1) for y in (y0, y1)]) @ matrix.T
        return (*pts.min(axis=0), *pts.max(axis=0))

    page = cv2.warpAffine(image, matrix, image.shape[::-1], borderValue=paper)
    layout = envelope(80, 80, 1280, 320)
    cells = []
    for r in range(3):
        for c in range(4):
            if merged and r == 0 and c > 0:
                continue
            span = 4 if merged and r == 0 else 1
            x = 80 + c * 300
            y = 80 + r * 80
            if r == 0 and c in outliers:
                y += 60
            cells.append(Cell(envelope(x, y, x + 300 * span, y + 45), r, c, colspan=span))
    return page, layout, cells, envelope


@pytest.mark.parametrize(
    ("angle", "paper", "pen", "damaged"),
    [(-3, 255, 0, False), (3, 180, 164, False), (0.6, 255, 0, False), (-2, 255, 0, True)],
)
def test_tilted_years_keep_their_rows_and_rtl_order(angle, paper, pen, damaged):
    page, box, cells, move = tilted_grid(angle, paper=paper, pen=pen, damaged=damaged)
    lines = [move(x, y - 8, x + 80, y + 8) for y in (150, 225, 287) for x in (115, 415, 715, 1170)]
    tokens = list("abcdefghijkl")
    table = grid_table(cells, lines, tokens, gray=page, table_box=box)
    assert table.rows == [list("dcba"), list("hgfe"), list("lkji")]


@pytest.mark.parametrize("angle", [-3, 3])
def test_wide_merged_title_near_border_is_not_a_crossing(angle):
    page, box, cells, move = tilted_grid(angle, merged=True)
    line = move(250, 134, 1100, 158)
    table = grid_table(cells, [line], ["title"], gray=page, table_box=box)
    assert table.rows[0] == ["title"] and table.spans[0] == [(1, 4)]


def test_steep_tilt_stays_with_geometry():
    page, box, cells, move = tilted_grid(-7)
    line = move(1160, 137, 1230, 153)
    assert place(page, cells=cells, line=line, layout=box) == place(None, cells=cells, line=line, layout=box)


def test_one_nearby_outlier_is_outvoted_but_a_tie_rejects_the_row():
    for outliers, expected in [((0,), 0), ((0, 1), 1)]:
        page, box, cells, move = tilted_grid(-3, outliers=outliers)
        rows = place(page, cells=cells, line=move(1160, 137, 1230, 153), layout=box)
        assert rows[expected][0] == "x"


@pytest.mark.parametrize("width,cut,gap", [(200, 137, 3), (200, 137, 4), (100, 78, 2)])
def test_gap_at_end_of_run_cannot_be_partially_counted(width, cut, gap):
    page = ruled_page([20, 20 + width], [20, 120, 220])
    page[119:122, cut : cut + gap] = 255
    layout = (20, 20, 20 + width, 220)
    assert place(page, layout=layout) == [["", ""], ["x", ""]]


def test_paper_next_to_the_page_edge_cannot_extend_a_partial_rule():
    page = np.full((240, 338), 255, np.uint8)
    for y in [20, 220]:
        page[y - 1 : y + 2, 2:336] = 0
    for x in [2, 336]:
        page[20:221, x - 1 : x + 2] = 0
    page[119:122, 2:201] = 0
    assert place(page, layout=(2, 20, 336, 220)) == [["", ""], ["x", ""]]


@pytest.mark.parametrize("obstruction", ["clipped", "borderless", "crossing", "impossible"])
def test_rejected_tilt_cannot_pull_a_value_out_of_its_predicted_row(obstruction):
    image, box, cells, move = tilted_grid(-3)
    lines = [move(1160, 137, 1230, 153)]
    if obstruction == "clipped":
        image = image[: int(box[3]) - 4]
    elif obstruction == "borderless":
        image.fill(255)
        image[168:172, 1170:1220] = 0
    elif obstruction == "crossing":
        lines.append(move(150, 142, 260, 178))
    else:
        lines.append((180, 104, 810, 107))
    table = grid_table(cells, lines, ["value", "other"][: len(lines)], gray=image, table_box=box)
    assert table.rows[1][0] == "value"


def test_missing_bottom_border_disqualifies_tilted_columns_too():
    page, box, cells, move = tilted_grid(-3, missing=True)
    for cell in cells:
        x, y, right, bottom = cell.box
        cell.box = x - 45, y, right - 45, bottom
    line = move(345, 98, 365, 118)
    assert place(page, cells=cells, line=line, layout=box)[0][2] == "x"


def test_captured_tilted_years_keep_detector_padding_and_predicted_cell_drift():
    # DBNet and SLANet+ on the -3° year drawing. Only the rules are redrawn.
    sample = json.loads((Path(__file__).parent / "data/table-tilted.json").read_text())
    page = np.full((1060, 1460), 255, np.uint8)
    for start, end in sample["rules"]:
        cv2.line(page, start, end, 0, 2)
    cells = [Cell(tuple(b), *divmod(i, 4)) for i, b in enumerate(sample["predictions"])]
    ids = [str(i) for i in range(len(sample["lines"]))]
    result = grid_table(cells, sample["lines"], ids, gray=page, table_box=sample["box"])
    assert result.rows == [list(map(str, row)) for row in sample["expected"]]


@pytest.mark.parametrize(
    "angle,lines",
    [
        (0, [(1053, 76, 1157, 125), (225, 85, 320, 132), (1052, 116, 1157, 165)]),
        (-3, [(1055, 96, 1164, 154), (227, 58, 328, 114), (1057, 142, 1159, 183)]),
        (3, [(1048, 55, 1152, 106), (219, 102, 317, 155), (1047, 92, 1153, 143)]),
    ],
)
def test_merged_title_orders_detector_fragments_before_the_line_below(angle, lines):
    # Waraqa 6b7b57c, Amiri Regular 24 px. The detector fits each line independently.
    page, box, cells, _ = tilted_grid(angle, merged=True)
    words = ["الجزء الأول", "الجزء الثاني", "السطر التالي"]
    original = lines.copy()
    table = grid_table(cells, lines, words, gray=page, table_box=box)
    assert table.rows[0] == ["الجزء الأول الجزء الثاني السطر التالي"]
    assert table.spans[0] == [(1, 4)]
    assert lines == original


@pytest.mark.parametrize(
    "crossing,expected",
    [
        ((365, 191, 395, 210), "right left"),  # Crosses a column divider.
        ((160, 223, 249, 255), "left right"),  # Crosses a row divider.
    ],
)
def test_only_trusted_horizontal_rules_change_fragment_order(crossing, expected):
    page, box, cells, move = tilted_grid(-3, merged=True)
    lines = [move(1010, 94, 1150, 112), move(195, 94, 330, 112), move(*crossing)]
    table = grid_table(cells, lines, ["right", "left", "other"], gray=page, table_box=box)
    assert table.rows[0] == [expected]


@pytest.mark.parametrize("end", [466.0, float("nan"), float("inf")])
def test_invalid_envelope_only_disables_projection_in_its_own_cell(end, caplog):
    page, box, cells, move = tilted_grid(-3, merged=True)
    lines = [move(1010, 94, 1150, 112), move(195, 94, 330, 112)]
    words = ["right", "left", "other"]
    for y, expected in [(125, "left right other"), (200, "right left")]:
        h = 0 if np.isfinite(end) else 6
        extra = (450.0, y - h, end, y + h)
        result = grid_table(cells, [*lines, extra], words, gray=page, table_box=box)
        assert result.rows[0] == [expected]
        assert sum(cell.split().count("other") for row in result.rows for cell in row) == 1
        if h == 0:
            assert str(extra) in caplog.text
