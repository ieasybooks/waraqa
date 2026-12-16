"""Placement when the page contains printed table rules."""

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
    assets, _ = _assets("page", image, [Region("table", layout, 0.99)], [line], ["ratio"], table_model=Model())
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
    page[119:122, 115] = 255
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
    assets, _ = _assets(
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
