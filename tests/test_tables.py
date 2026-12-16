"""Cell assignment / in-cell ordering for predicted table grids (issue #8)."""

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
    # so it overlaps nothing; nearest-centre used to drop it into the row
    # below. Row-first matching keeps it with the row it vertically overlaps.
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
