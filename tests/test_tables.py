"""Cell assignment / in-cell ordering for predicted table grids (issue #8)."""

from itertools import permutations

import pytest

from waraqa.book.export import grid
from waraqa.book.tables import Cell, grid_table


def test_line_spilling_past_row_rule_stays_in_its_row():
    # Coordinates from issue #8 page A: the line overlaps the cell below by
    # more area (31x11) than its own cell (23x11), but its vertical overlap
    # is equal and its centre is closer to its own row.
    cells = [
        Cell((100, 673, 230, 733), 0, 0),
        Cell((238, 673, 375, 733), 0, 1),
        Cell((100, 777, 200, 841), 1, 0),
        Cell((211, 777, 383, 841), 1, 1),
    ]
    boxes = [(352, 722, 417, 788), (300, 790, 360, 830)]
    table = grid_table(cells, boxes, ["٥٫٠", "٥٫٢"])
    assert table is not None
    assert table.rows == [["٥٫٠", ""], ["٥٫٢", ""]]


def test_line_with_no_cell_overlap_stays_in_its_row():
    # Issue #8 page B: the lone digit starts 6px right of its predicted cell,
    # so nearest-centre matching used to put it in the totals row below.
    cells = [
        Cell((400, 658, 600, 734), 0, 0),
        Cell((610, 658, 800, 734), 0, 1),
        Cell((400, 761, 690, 816), 1, 0),
        Cell((696, 761, 845, 816), 1, 1),
    ]
    table = grid_table(cells, [(806, 704, 834, 754)], ["٩"])
    assert table is not None
    assert table.rows == [["٩", ""], ["", ""]]


def test_two_lines_in_one_cell_read_top_to_bottom():
    # Issue #8 page C: y0 bucketing put both lines in one bucket and the
    # right-edge tie-break reversed them.
    cells = [Cell((0, 500, 200, 660), 0, 0), Cell((650, 500, 1050, 660), 0, 1)]
    boxes = [(700, 520, 996, 590), (700, 563, 997, 633)]
    table = grid_table(cells, boxes, ["مقرر الفصل الأول", "ساعتان أسبوعيا"])
    assert table is not None
    assert table.rows == [["مقرر الفصل الأول ساعتان أسبوعيا", ""]]


def test_pieces_of_one_visual_line_read_right_to_left():
    cells = [Cell((0, 0, 200, 100), 0, 0), Cell((200, 0, 600, 100), 0, 1)]
    boxes = [(220, 20, 350, 60), (380, 22, 560, 62)]
    table = grid_table(cells, boxes, ["left", "right"])
    assert table is not None
    assert table.rows == [["right left", ""]]


def test_rowspan_cell_collects_lines_from_both_rows():
    cells = [
        Cell((0, 0, 200, 200), 0, 0, rowspan=2),
        Cell((200, 0, 400, 100), 0, 1),
        Cell((200, 100, 400, 200), 1, 1),
    ]
    boxes = [(20, 130, 180, 170), (220, 130, 380, 170)]
    table = grid_table(cells, boxes, ["merged", "lower"])
    assert table is not None
    assert table.rows[0][1] == "merged"
    assert table.rows[1] == ["lower"]


@pytest.mark.parametrize(
    "pieces",
    [
        # Horizontally overlapping stacked lines from the tighter version of issue #8 C.
        [("مقرر الفصل الثاني", (788, 675, 999, 755)), ("ثلاث ساعات", (845, 721, 1005, 775))],
        # The lower right piece is also vertically close to both upper pieces.
        [("TR", (100, 0, 180, 60)), ("TL", (0, 0, 80, 60)), ("BR", (200, 25, 280, 85)), ("BL", (100, 26, 180, 86))],
        [("R1", (800, 100, 1000, 160)), ("L1", (560, 100, 780, 200)), ("R2", (820, 128, 1000, 166))],
        [("R1", (400, 10, 600, 50)), ("L1", (100, 20, 300, 60)), ("R2", (400, 18, 600, 98))],
        [("١-", (320, 145, 340, 172)), ("word", (100, 100, 300, 180))],
        [("١-", (320, 110, 340, 140)), ("word", (100, 100, 300, 180))],
        [("١-", (320, 145, 340, 172)), ("word", (100, 100, 300, 180)), ("next", (100, 170, 300, 235))],
        # A and C are on different lines even though B is close to both.
        [("A", (300, 0, 400, 40)), ("B", (150, 15, 280, 55)), ("C", (420, 30, 520, 70))],
        [("R1", (400, 10, 600, 50)), ("L1", (100, 20, 300, 60)), ("R2", (400, 9, 600, 111))],
        [("first", (10, 0, 90, 40)), ("last", (120, 65, 180, 65))],
    ],
)
def test_cell_reading_order_is_independent_of_detector_order_and_scale(pieces):
    expected = " ".join(text for text, _ in pieces)
    for scale in (0.5, 1, 3):
        cells = [Cell((0, 0, 4000, 4000), 0, 0), Cell((4000, 0, 5000, 4000), 0, 1)]
        for perm in permutations(pieces):
            boxes = [tuple(17 + scale * v for v in box) for _, box in perm]
            texts = [text for text, _ in perm]
            table = grid_table(cells, [*boxes, (0, 0, 2000, 2000)], [*texts, "   "])
            assert table is not None
            assert table.rows == [["", expected]]


@pytest.mark.parametrize(
    "line", [(10, 165, 90, 195), (-1, 165, 90, 195), (10, 165, 105, 195), (10, 165, 90, 201), (10, 165, 90, 211)]
)
def test_rowspan_extends_past_the_other_cells_in_its_rows(line):
    cells = [
        Cell((0, 0, 100, 200), 0, 0, rowspan=2),
        Cell((100, 0, 200, 80), 0, 1),
        Cell((100, 100, 200, 140), 1, 1),
        Cell((0, 200, 100, 250), 2, 0),
        Cell((100, 200, 200, 250), 2, 1),
    ]
    table = grid_table(cells, [line], ["merged"])
    assert table is not None
    assert table.rows == [["", "merged"], [""], ["", ""]]


def test_rows_entirely_covered_by_spans_retain_their_export_position():
    cells = [
        Cell((0, 0, 100, 300), 0, 0, rowspan=3),
        Cell((100, 0, 200, 300), 0, 1, rowspan=3),
        Cell((0, 300, 200, 400), 3, 0, colspan=2),
    ]
    table = grid_table(cells, [(5, 150, 80, 190), (110, 210, 190, 245), (10, 310, 180, 350)], ["L", "R", "total"])
    assert table is not None
    assert table.rows == [["R", "L"], [], [], ["total"]]
    assert table.spans == [[(3, 1), (3, 1)], [], [], [(1, 2)]]
    assert [[s.text for s in row] for row in grid(table.rows, table.spans)] == [["R", "L"]] * 3 + [["total", "total"]]


def test_gaps_use_nearest_edges_before_centers_and_warn_once(caplog):
    cells = [
        Cell((0, 0, 40, 40), 0, 0),
        Cell((60, 0, 250, 40), 0, 1),
        Cell((0, 60, 40, 250), 1, 0),
        Cell((60, 60, 250, 250), 1, 1),
    ]
    table = grid_table(cells, [(10, 49, 30, 59), (49, 10, 59, 30), (45, 45, 55, 55)], ["price", "year", " "])
    assert table is not None
    assert table.rows == [["year", ""], ["", "price"]]
    assert len(caplog.records) == 1
    assert "2 line(s)" in caplog.text and "price" not in caplog.text and "year" not in caplog.text


def test_spill_almost_entirely_in_one_cell_beats_a_sliver_in_another_row():
    cells = [
        Cell((0, 0, 80, 60), 0, 0),
        Cell((100, 0, 200, 125), 0, 1),
        Cell((0, 70, 100, 130), 1, 0),
        Cell((100, 118, 200, 190), 1, 1),
    ]
    table = grid_table(cells, [(105, 85, 201, 120)], ["digit"])
    assert table is not None and table.rows == [["digit", ""], ["", ""]]


def test_incidental_graze_does_not_pull_text_away_from_its_row():
    cells = [
        Cell((0, 0, 80, 80), 0, 0),
        Cell((0, 99, 120, 180), 1, 0),
    ]
    table = grid_table(cells, [(85, 50, 105, 100)], ["digit"])
    assert table is not None
    assert table.rows == [["digit"], [""]]


@pytest.mark.parametrize("span", [0, 1, 10**9])
def test_sparse_ids_and_invalid_spans_do_not_expand_the_grid(span):
    cells = [Cell((0, 0, 100, 40), 0, 0, rowspan=span), Cell((0, 60, 100, 100), 10**9, 0)]
    table = grid_table(cells, [(10, 10, 80, 20), (10, 70, 80, 90)], ["top", "bottom"])
    assert table is not None
    assert table.rows == [["top"], ["bottom"]]


def test_mismatched_line_inputs_rejected():
    with pytest.raises(ValueError, match="one text"):
        grid_table([], [(10, 10, 40, 40)], [])


def test_single_cell_is_not_a_predicted_grid():
    assert grid_table([Cell((0, 0, 100, 40), 0, 0)], [(10, 5, 80, 25)], ["word"]) is None


def test_identical_boxes_preserve_detector_order_and_repeated_text():
    cells = [Cell((0, 0, 100, 100), 0, 0), Cell((100, 0, 200, 100), 0, 1)]
    table = grid_table(cells, [(5, 5, 95, 55)] * 3, ["z", "a", "z"])
    assert table is not None and table.rows == [["", "z a z"]]


def test_unique_containing_cell_wins_when_predicted_rows_overlap():
    cells = [
        Cell((0, 0, 100, 100), 0, 0),
        Cell((100, 0, 200, 150), 0, 1),
        Cell((0, 90, 100, 200), 1, 0),
        Cell((100, 150, 200, 300), 1, 1),
    ]
    table = grid_table(cells, [(10, 95, 90, 140)], ["x"])
    assert table is not None and table.rows == [["", ""], ["", "x"]]


def test_close_competing_intersections_keep_the_row_estimate():
    # A thin-rule variant of page A. Both cells contain about half the line.
    cells = [
        Cell((439, 653, 760, 752), 3, 1),
        Cell((1122, 655, 1400, 755), 3, 3),
        Cell((436, 751, 761, 853), 4, 1),
        Cell((1121, 753, 1400, 853), 4, 3),
    ]
    table = grid_table(cells, [(702, 724, 757, 781)], ["x"])
    assert table is not None and table.rows == [["", "x"], ["", ""]]


def test_rowspan_does_not_extend_the_adjacent_single_row():
    cells = [
        Cell((0, 0, 100, 200), 0, 0, rowspan=2),
        Cell((100, 0, 200, 60), 0, 1),
        Cell((100, 100, 200, 200), 1, 1),
    ]
    table = grid_table(cells, [(120, 51, 190, 119)], ["x"])
    assert table is not None and table.rows == [["", ""], ["x"]]


def test_incomplete_span_coverage_does_not_create_an_empty_row():
    cells = [
        Cell((0, 0, 100, 200), 0, 0, rowspan=2),
        Cell((100, 0, 200, 100), 0, 1),
        Cell((0, 200, 200, 300), 2, 0, colspan=2),
    ]
    table = grid_table(cells, [(10, 210, 190, 280)], ["total"])
    assert table is not None and table.rows == [["", ""], ["total"]]
