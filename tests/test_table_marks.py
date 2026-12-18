"""Isolated symbols in a retained table, with the normal line detector unchanged."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book.analyze import build_page, detect
from waraqa.book.layout_detector import Region
from waraqa.book.roles import Role
from waraqa.ocr import Recognition

BOX = (20, 20, 500, 180)
TABLE = Region("table", BOX, 0.98)
PEERS = [(38, 36, 125, 88), (385, 36, 447, 88)]
BODY = (70, 210, 330, 245)


def drawing(mark):
    g = np.full((280, 520), 221, np.uint8)
    for x in (20, 180, 340, 500):
        g[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        g[y - 1 : y + 2, 19:502] = 5
    for x in (50, 390):
        g[47:76, x : x + 4] = 12
    g[220:236, 80:311] = 5
    if mark:
        x, y, w, h = mark
        g[y : y + h, x : x + w] = 10
    return Image.fromarray(g)


class Reader:
    def __init__(self, mark="-", confidence=0.6, *, originals=None):
        self.originals = originals
        self.mark = Recognition(mark, mark, confidence)
        self.calls = 0

    def recognize(self, crops, **options):
        self.calls += 1
        if self.calls == 1:
            return [Recognition(t, t, 0.9) for t in (self.originals or ["٩"] * len(crops))]
        return [self.mark] * len(crops)


def models(reader, regions=None):
    layout = SimpleNamespace(detect=lambda im: [TABLE] if regions is None else regions)
    return SimpleNamespace(reader=reader, english=None, layout=layout)


def read(shape=(226, 60, 24, 2), *, regions=None, mark="-", confidence=0.6, boxes=None):
    boxes = list(PEERS) if boxes is None else boxes
    reader = Reader(mark, confidence, originals=["هذا نص عربي" if b == BODY else "٩" for b in boxes])
    return detect(models(reader, regions), drawing(shape), boxes=boxes)


@pytest.mark.parametrize("mark", ["-", "–", "—"])
def test_append_only_recognized_mark_and_leave_body_alone(mark):
    boxes = [BODY, *PEERS]
    det = read(mark=mark, boxes=boxes)
    assert boxes == [BODY, *PEERS]
    assert det.boxes[:3] == boxes and det.texts == ["هذا نص عربي", "٩", "٩", mark]
    assert det.visuals == det.texts
    assert det.boxes[-1][0] == 226 and det.boxes[-1][2] == 250
    image = drawing((226, 60, 24, 2))
    couplets = SimpleNamespace(pairs=lambda *args: [])
    original = build_page("p", image, read(None, boxes=boxes), couplets).page
    result = build_page("p", image, det, couplets).page
    assert original.lines[0] == result.lines[0]
    assert result.lines[0].role == Role.BODY
    assert [i for i in result.order if i < len(boxes)] == original.order
    assert result.assets[0].cells == [["٩", mark, "٩"]]


@pytest.mark.parametrize("mark,confidence", [("", 1), ("_", 0.95), ("ـ", 0.95), ("−", 0.95), (".", 0.95), ("-", 0.39)])
def test_rejected_reading_does_not_add_a_line(mark, confidence):
    assert read(mark=mark, confidence=confidence).boxes == PEERS


@pytest.mark.parametrize(
    "shape",
    [
        None,
        (180, 60, 25, 2),
        (190, 23, 18, 2),
        (196, 61, 2, 2),
        (238, 48, 13, 22),
        (220, 74, 24, 2),
        (230, 60, 75, 3),
        (186, 60, 22, 2),
        (220, 60, 36, 2),
    ],
)
def test_empty_cells_border_stubs_specks_digits_and_low_marks_are_ignored(shape):
    assert read(shape).boxes == PEERS


def test_suppressed_tables_and_empty_context_cannot_add_body_text():
    for regions in [[], [Region("table", BOX, 0.3)], [Region("picture", BOX, 1), TABLE]]:
        assert read(regions=regions).boxes == PEERS
    assert read(boxes=PEERS[:1]).boxes == PEERS[:1]
    already = [*PEERS, (226, 53, 250, 69)]
    assert read(boxes=already).boxes == already
    assert read(regions=[TABLE, TABLE]).texts == ["٩", "٩", "-"]


def test_second_mark_blocks_recovery_before_a_second_reader_call():
    page = drawing((226, 60, 24, 2))
    page.paste(0, (268, 66, 278, 75))
    reader = Reader("-")
    assert detect(models(reader), page, boxes=list(PEERS)).boxes == PEERS
    assert reader.calls == 1


def test_preserve_english_indices_and_recognized_visual():
    def recognize(crops, **options):
        if len(crops) == 1:
            return [Recognition("—", "visual", 0.4)]
        return [Recognition("English", "English", 0.55), Recognition("٩", "٩", 0.9), Recognition("٩", "٩", 0.9)]

    model = models(SimpleNamespace(recognize=recognize))
    model.english = SimpleNamespace(read=lambda crop: ("English text", 0.99))
    result = detect(model, drawing((226, 60, 24, 2)), boxes=[BODY, *PEERS])
    assert result.english == {0}
    assert result.visuals[-1] == "visual"
    assert result.texts == ["English text", "٩", "٩", "—"]


def test_small_text_region_inside_a_table_cannot_receive_a_dash():
    nested = Region("text", (180, 20, 340, 100), 0.75)
    assert read(regions=[TABLE, nested]).boxes == PEERS


def test_existing_line_overlapping_from_another_row_blocks_the_mark():
    boxes = [*PEERS, (226, 65, 250, 155)]
    assert read(boxes=boxes).boxes == boxes


def test_mark_must_be_in_its_own_table_even_when_two_regions_match_the_frame():
    g = np.full((100, 140), 221, np.uint8)
    for x in (20, 52, 84, 115):
        g[19:81, x - 1 : x + 2] = 5
    for y in (20, 49, 79):
        g[y - 1 : y + 2, 19:117] = 5
    for x in (35, 99):
        g[23:35, x : x + 4] = 12
    g[27, 62:70] = 10
    regions = [Region("table", (28, 28, 108, 72), 0.98), Region("table", (14, 14, 122, 86), 0.96)]
    model = models(Reader(), regions)
    boxes = [(26, 22, 46, 38), (90, 22, 110, 38)]
    result = detect(model, Image.fromarray(g), boxes=boxes)
    assert result.texts == ["٩", "٩", "-"]


def test_clipping_the_crop_cannot_lift_a_low_mark_into_the_peer_band():
    g = np.full((140, 520), 221, np.uint8)
    for x in (20, 180, 340, 500):
        g[19:106, x - 1 : x + 2] = 5
    for y in (20, 62, 104):
        g[y - 1 : y + 2, 19:502] = 5
    for x in (50, 394):
        g[28:56, x : x + 4] = 12
    g[50:52, 220:253] = 10
    table = Region("table", (20, 20, 500, 104), 0.98)
    model = models(Reader(), [table])
    boxes = [(38, 15, 125, 67), (385, 15, 447, 67)]
    assert detect(model, Image.fromarray(g), boxes=boxes).boxes == boxes


@pytest.mark.parametrize("y,expected", [(54, ["-"]), (62, []), (66, [])])
def test_descenders_do_not_lower_the_baseline_for_word_peers(y, expected):
    image = drawing((226, y, 24, 2))
    image.paste(5, (50, 62, 94, 64))

    model = models(Reader(originals=["جميع", "٩"]))
    assert detect(model, image, boxes=list(PEERS)).texts[2:] == expected


def test_a_dash_cannot_reclassify_the_page_as_a_picture():
    image = Image.new("L", (520, 900), 221)
    image.paste(drawing((226, 60, 24, 2)))
    body = [(50, y, 470, y + 34) for y in range(240, 800, 70)]
    for _, y, _, _ in body:
        image.paste(30, (60, y + 8, 460, y + 26))
    peers = [*PEERS, (40, 112, 130, 166), (212, 112, 293, 166), (360, 112, 450, 166)]
    picture = Region("picture", (0, 0, *image.size), 0.88)

    reader = Reader(originals=["هذا نص عربي"] * len(body) + ["٩"] * len(peers))
    model = models(reader, [TABLE, picture])
    result = detect(model, image, boxes=body + peers)
    page = build_page("p", image, result, SimpleNamespace(pairs=lambda *args: [])).page
    assert [a.label for a in page.assets] == ["table"]
    assert all(line.role == Role.BODY for line in page.lines[: len(body)])
    assert result.boxes == body + peers
    assert not result.marks


def test_hollow_marks_and_unreadable_neighbors_do_not_supply_evidence():
    hollow = drawing((226, 60, 24, 5))
    hollow.paste(221, (227, 61, 249, 64))
    assert detect(models(Reader()), hollow, boxes=list(PEERS)).boxes == PEERS
    unreadable = models(Reader(originals=["٩", ""]))
    assert detect(unreadable, drawing((226, 60, 24, 2)), boxes=list(PEERS)).boxes == PEERS


def test_the_entire_stroke_must_clear_the_peer_baseline():
    assert read((226, 61, 24, 4)).texts[-1] == "-"
    assert read((226, 67, 24, 4)).boxes == PEERS


def test_a_wide_descending_curve_is_not_a_reliable_word_baseline():
    image = drawing((226, 72, 24, 2))
    for x in (50, 390):
        image.paste(12, (x, 70, x + 52, 72))
        image.paste(12, (x - 10, 80, x + 62, 82))
    for peers in [["على", "في"], ["كلي", "١٬٢٠٠"], ["٩", "٩"]]:
        model = models(Reader(originals=peers))
        assert detect(model, image, boxes=list(PEERS)).boxes == PEERS


@pytest.mark.parametrize("contact", [(50, 76, 54, 99), (21, 60, 50, 63)])
def test_a_peer_joined_to_the_border_does_not_supply_a_baseline(contact):
    image = drawing((226, 60, 24, 2))
    image.paste(10, contact)
    assert detect(models(Reader()), image, boxes=list(PEERS)).boxes == PEERS


def test_two_lower_peers_cannot_overrule_an_aligned_numeric_peer():
    g = np.full((200, 660), 221, np.uint8)
    for x in (20, 170, 320, 470, 620):
        g[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        g[y - 1 : y + 2, 19:622] = 5
    boxes = [(x - 15, 36, x + 30, 88) for x in (66, 212, 523)]
    for x in (66, 212):
        g[48:81, x : x + 6] = 12
    g[41:65, 523:529] = 12
    g[66:68, 385:409] = 12
    table = Region("table", (20, 20, 620, 180), 0.99)
    assert detect(models(Reader(), [table]), Image.fromarray(g), boxes=boxes).boxes == boxes


def test_a_numeric_peer_with_a_dropped_separator_cannot_supply_a_baseline():
    image = drawing((226, 72, 24, 2))
    image.paste(12, (380, 80, 452, 82))  # a low final curve in the other peer
    image.paste(12, (60, 90, 64, 93))  # a separator missing from the reading
    model = models(Reader(originals=["٩", "على"]))
    assert detect(model, image, boxes=list(PEERS)).boxes == PEERS


@pytest.mark.parametrize("y,expected", [(62, ["-"]), (72, [])])
def test_one_low_digit_cannot_pull_down_the_numeric_baseline(y, expected):
    image = drawing((226, y, 24, 2))
    image.paste(12, (380, 80, 452, 82))
    image.paste(12, (66, 47, 70, 76))
    image.paste(12, (82, 47, 86, 91))
    model = models(Reader(originals=["٩٩٩", "على"]))
    assert detect(model, image, boxes=list(PEERS)).texts[2:] == expected


def five_columns():
    image = np.full((220, 540), 221, np.uint8)
    for x in range(20, 521, 100):
        image[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        image[y - 1 : y + 2, 19:522] = 5
    return image


def marked_page(image, boxes, texts, *, tables=None, table_box=(20, 20, 520, 180)):
    from waraqa.book import export
    from waraqa.book.render import BookRenderer

    region = Region("table", table_box, 0.98)
    page = Image.fromarray(image)
    det = detect(models(Reader(originals=texts), [region]), page, boxes=boxes)
    assert det.texts[: len(texts)] == texts
    result = build_page("p", page, det, SimpleNamespace(pairs=lambda *args: []), tables=tables).page
    rows = result.assets[0].cells
    assert next(b for b in export.blocks(BookRenderer().render([result])) if b.kind == "table").rows == rows
    return rows


@pytest.mark.parametrize("model_size", [None, 0, 1, 10])
def test_multiple_dashes_cannot_split_offset_numbers_in_the_same_row(model_size):
    from waraqa.book.tables import Cell

    image = five_columns()
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
    for x in (158, 258, 358):
        image[60:62, x : x + 24] = 10
    boxes = [(38, 26, 100, 78), (438, 46, 500, 98)]
    cells = [
        Cell((x, y, x + 100, y + 80), r, c) for r, y in enumerate((20, 100)) for c, x in enumerate(range(20, 520, 100))
    ]
    model = None if model_size is None else SimpleNamespace(cells=lambda *args: cells[:model_size])
    rows = marked_page(image, boxes, ["٩", "٨"], tables=model)
    assert rows == [["٨", "-", "-", "-", "٩"]] + ([[""] * 5] if model_size == 10 else [])


@pytest.mark.parametrize("model_size", [None, 0, 1, 6])
@pytest.mark.parametrize("top", [27, 29])
def test_inset_table_cannot_move_a_recovered_dash_into_the_next_row(top, model_size):
    from waraqa.book.tables import Cell

    image = np.full((120, 190), 255, np.uint8)
    for x in (20, 70, 120, 170):
        image[19:102, x - 1 : x + 2] = 0
    for y in (20, 60, 100):
        image[y - 1 : y + 2, 19:172] = 0
    for x in (43, 143):
        image[23:42, x : x + 4] = image[69:88, x : x + 4] = 12
    image[32, 90:100] = 10
    # Both upper numbers are inside the frame. Only the inset asset loses them.
    boxes = [(33, 13, 57, 41), (133, 13, 157, 41), (33, 64, 57, 92), (133, 64, 157, 92)]
    cells = [Cell((x, y, x + 50, y + 40), r, c) for r, y in enumerate((20, 60)) for c, x in enumerate((20, 70, 120))]
    model = None if model_size is None else SimpleNamespace(cells=lambda *args: cells[:model_size])
    rows = marked_page(image, boxes, list("١٢٣٤"), tables=model, table_box=(20, top, 170, 100))
    first = ["٢", "-", "١"] if top == 27 else ["", "-", ""]
    assert rows == [first, ["٤", "", "٣"]]


def test_only_recovered_marks_use_their_bands_and_dividers():
    from waraqa.book.tables import TableMark, table_cells

    # Both outer rows lost their peers. The crop positions would create four rows.
    boxes = [(130, 86, 140, 94), (30, 31, 40, 39), (110, 42, 120, 50), (55, 74, 65, 82)]
    marks = {i: TableMark(box, (), (90,), (22, 59) if i in (1, 2) else (62, 99)) for i, box in enumerate(boxes)}
    assert table_cells(boxes, ["—", "-", "–", "–"], marks=marks) == [["–", "-"], ["—", "–"]]


def test_a_surviving_detected_dash_can_anchor_a_peerless_mark():
    from waraqa.book.tables import TableMark, table_cells

    # The closer row has a value under the dash but lies outside its band.
    boxes = [(38, 42, 52, 48), (38, 60, 52, 72), (88, 60, 102, 72), (90, 55, 100, 59)]
    marks = {3: TableMark(boxes[3], (), (70,), (22, 59))}
    assert table_cells(boxes, ["—", "١", "٢", "-"], marks=marks) == [["-", "—"], ["٢", "١"]]


@pytest.mark.parametrize("occupied", [True, False])
def test_a_mark_without_peers_prefers_a_free_slot_then_the_closer_in_band_row(occupied):
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(30, 26, 50, 42), (30, 48, 50, 64)]
    texts = ["—", "–"]
    if occupied:
        # A value below the printed band was grouped with the second detection.
        boxes.append((88, 55, 104, 71))
        texts.append("١")
    mark = TableMark((90, 45, 102, 53), (), (70,), (22, 59))
    rows = table_cells([*boxes, mark.box], [*texts, "-"], marks={len(boxes): mark})
    assert rows == ([["-", "—"], ["١", "–"]] if occupied else [["", "—"], ["-", "–"]])


def test_without_peers_a_nearer_row_wins_even_when_it_has_fewer_detections():
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(20, 22, 40, 38), (120, 22, 140, 38), (120, 44, 140, 60), (75, 47, 85, 53)]
    marks = {3: TableMark(boxes[3], (), (50, 100), (22, 59))}
    assert table_cells(boxes, ["١", "٢", "٣", "-"], marks=marks) == [["٢", "", "١"], ["٣", "-", ""]]


@pytest.mark.parametrize("center", [22, 59])
def test_a_detection_centered_on_either_band_edge_can_anchor_a_mark(center):
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(20, center - 7, 40, center + 7), (75, 40, 85, 46)]
    marks = {1: TableMark(boxes[1], (), (50, 100), (22, 59))}
    assert table_cells(boxes, ["١", "-"], marks=marks) == [["-", "١"]]


def test_separate_bands_surround_a_populated_row_without_changing_its_values():
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(20, 60, 40, 80), (90, 60, 110, 80), (96, 101, 104, 110), (96, 31, 104, 40)]
    marks = {2: TableMark(boxes[2], (), (70,), (92, 130)), 3: TableMark(boxes[3], (), (70,), (22, 50))}
    assert table_cells(boxes, ["١", "٢", "–", "-"], marks=marks) == [["-", ""], ["٢", "١"], ["–", ""]]


def test_a_recovered_mark_cannot_shift_the_anchor_for_another_mark():
    from waraqa.book.tables import TableMark, table_cells

    # Both marks lost their peers. The first would move the upper row's
    # median from 30 to 35, drawing the second away from the closer row.
    boxes = [(30, 25, 60, 35), (30, 47, 60, 57), (90, 36, 100, 44), (140, 39, 150, 47)]
    marks = {2: TableMark(boxes[2], (), (70, 120), (22, 59)), 3: TableMark(boxes[3], (), (120,), (22, 59))}
    expected = [["", "-", "—"], ["–", "", "—"]]
    assert table_cells(boxes, ["—", "—", "-", "–"], marks=marks) == expected


def test_a_partially_retained_peer_group_takes_priority_over_a_nearer_dash():
    from waraqa.book.table_marks import local_marks
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(30, 25, 60, 45), (30, 47, 60, 57), (90, 45, 100, 51)]
    # The original peers are page lines 0 and 2. Only line 2 made the cut.
    mark = TableMark(boxes[2], (0, 2), (70,), (22, 59))
    marks = local_marks({4: mark}, [2, 3, 4])
    assert table_cells(boxes, ["١", "—", "-"], marks=marks) == [["-", "١"], ["", "—"]]


@pytest.mark.parametrize("peers, row", [((0,), 0), ((), 1)])
def test_a_mark_without_a_recorded_band_uses_its_peers_or_the_nearest_row(peers, row):
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(30, 25, 60, 45), (30, 60, 60, 80), (90, 52, 100, 58)]
    marks = {2: TableMark(boxes[2], peers, (70,))}
    expected = [["", "١"], ["", "٢"]]
    expected[row][0] = "-"
    assert table_cells(boxes, ["١", "٢", "-"], marks=marks) == expected


def test_only_marks_without_recorded_bands_use_the_original_geometric_fallback():
    from waraqa.book.tables import TableMark, table_cells

    boxes = [(30, 25, 50, 35), (52, 25, 72, 35)]
    marks = {i: TableMark(box, (), (51,)) for i, box in enumerate(boxes)}
    assert table_cells(boxes, ["-", "–"], marks=marks) == [["-"], ["–"]]


def test_close_dashes_in_two_rows_share_columns_even_across_a_whitespace_cut():
    image = five_columns()
    boxes = []
    for y, middle in [(0, 253), (80, 263)]:
        for x in (60, 460):
            image[47 + y : 76 + y, x : x + 4] = 12
        for x in (128, middle, 388):
            image[60 + y : 62 + y, x : x + 24] = 10
        boxes += [(24, 26 + y, 116, 78 + y), (424, 46 + y, 516, 98 + y)]
    rows = marked_page(image, boxes, ["١", "٢", "٣", "٤"])
    assert rows == [["٢", "-", "-", "-", "١"], ["٤", "-", "-", "-", "٣"]]


def test_padding_over_the_dividers_cannot_split_one_dash_column_in_two():
    image = five_columns()
    boxes = []
    for y, start in [(0, 248), (80, 268)]:
        for x in (160, 360):
            image[47 + y : 76 + y, x : x + 4] = 12
        image[60 + y : 62 + y, start : start + 24] = 10
        boxes += [(138, 36 + y, 230, 88 + y), (310, 36 + y, 402, 88 + y)]
    assert marked_page(image, boxes, list("١٢٣٤")) == [["٢", "-", "١"], ["٤", "-", "٣"]]


def test_outer_marks_and_a_detected_dash_keep_distinct_columns():
    image = five_columns()
    for x in (160, 360):
        image[47:76, x : x + 4] = 12
    for x in (58, 458):
        image[60:62, x : x + 24] = 10
    image[140:142, 258:282] = 10
    boxes = [(138, 36, 200, 88), (238, 116, 300, 168), (338, 36, 400, 88)]
    assert marked_page(image, boxes, ["١", "—", "٢"]) == [["-", "٢", "", "١", "-"], ["", "", "—", "", ""]]


@pytest.mark.parametrize("detected", [["-"], ["–"], ["—", "–"]])
def test_detected_dashes_occupy_their_cells_without_blocking_missing_neighbors(detected):
    image = five_columns()
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
    for x in (158, 258, 358):
        image[60:62, x : x + 24] = 10
    boxes = [(38, 36, 100, 88), (438, 36, 500, 88)]
    hits = [(x, 51, x + 24, 71) for x in (158, 258)[: len(detected)]]
    rows = marked_page(image, boxes + hits, ["٩", "٨", *detected])
    assert rows == [["٨", *(["-"] * (3 - len(detected))), *reversed(detected), "٩"]]
    # A detected dash cannot replace a missing numeric peer.
    assert marked_page(image, boxes[:1] + hits, ["٩", *detected]) == [[*reversed(detected), "٩"]]


@pytest.mark.parametrize("left_centers,expected_row", [([39, 49], 0), ([39], 1)])
def test_mark_uses_peer_support_then_proximity_without_merging_existing_rows(left_centers, expected_row):
    image = five_columns()
    boxes = []
    for x, cy in [*zip((60, 160), left_centers), (460, 78)]:
        image[47:76, x : x + 4] = 12
        boxes.append((x - 18, cy - 26, x + 38, cy + 26))
    # The single peer at 78 is closer, even when two peers support the other row.
    image[61:63, 258:282] = 10
    rows = marked_page(image, boxes, ["٩"] * len(boxes))
    assert len(rows) == 2
    assert rows[0].count("٩") == len(left_centers) and rows[1].count("٩") == 1
    assert rows[expected_row][1] == "-" and rows[1 - expected_row][1] == ""


def test_peer_indices_are_local_to_the_table_after_body_lines():
    image = np.pad(five_columns(), ((0, 80), (0, 0)), constant_values=221)
    image[240:256, 80:311] = image[270:286, 80:311] = 5
    boxes = [(70, 235, 330, 262), (70, 265, 330, 292)]
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
        boxes.append((x - 22, 36, x + 40, 88))
    for x in (158, 258, 358):
        image[60:62, x : x + 24] = 10
    for x in range(60, 500, 100):
        image[127:156, x : x + 4] = 12
        boxes.append((x - 22, 116, x + 40, 168))
    rows = marked_page(image, boxes, ["هذا نص عربي", "سطر آخر", *"٩٨١٢٣٤٥"])
    assert rows == [["٨", "-", "-", "-", "٩"], list("٥٤٣٢١")]


def test_mark_prefers_a_free_slot_when_a_peer_shares_a_row_with_another_value():
    image = five_columns()
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
    image[60:62, 258:282] = 10
    image[107:129, 260:264] = 12
    boxes = [(42, 13, 98, 65), (442, 52, 498, 104), (242, 84, 298, 136)]
    assert marked_page(image, boxes, list("١٢٣")) == [["", "-", "١"], ["٢", "٣", ""]]


@pytest.mark.parametrize("gap", [30, 39])
def test_mark_does_not_regroup_padded_peers_either_side_of_the_gap_threshold(gap):
    from waraqa.book.tables import table_cells

    image = five_columns()
    for x in (60, 260):
        image[47:76, x : x + 4] = 12
    image[60:62, 158:182] = 10
    boxes = [(42, 36, 156, 88), (156 + gap, 36, 298, 88)]
    texts = ["١", "٢"]
    original = table_cells(boxes, texts)
    rows = marked_page(image, boxes, texts)
    assert [sorted(v for v in row if v in texts) for row in rows] == [sorted(row) for row in original]
    assert sum(row.count("-") for row in rows) == 1


def test_unused_opening_between_two_marks_adds_no_fallback_column():
    image = five_columns()
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
    for x in (158, 358):
        image[60:62, x : x + 24] = 10
    boxes = [(42, 36, 98, 88), (442, 36, 498, 88)]
    assert marked_page(image, boxes, list("١٢")) == [["٢", "-", "-", "١"]]


def test_merged_mark_opening_cannot_erase_active_columns_in_the_next_row():
    image = five_columns()
    image[22:99, 219:222] = 221
    image[60:62, 158:182] = 10
    boxes = []
    for y, columns in [(0, [0, 4]), (80, range(5))]:
        for c in columns:
            x = 60 + 100 * c
            image[47 + y : 76 + y, x : x + 4] = 12
            boxes.append((x - 22, 36 + y, x + 40, 88 + y))
    rows = marked_page(image, boxes, list("١٢٣٤٥٦٧"))
    assert rows == [["٢", "", "", "-", "١"], ["٧", "٦", "٥", "٤", "٣"]]


@pytest.mark.parametrize("separator", [True, False])
def test_recovered_marks_cannot_hide_a_sparse_row_separator(separator):
    from waraqa.book.tables import Cell

    image = five_columns()
    if separator:
        image[45, 20:520:6] = 5
    for x in (60, 460):
        image[47:76, x : x + 4] = 12
    for x in (158, 258, 358):
        image[60:62, x : x + 24] = 10
    for x in range(60, 500, 100):
        image[127:156, x : x + 4] = 12
    boxes = [(38, 36, 100, 88), (438, 36, 500, 88), *((x + 18, 116, x + 80, 168) for x in range(20, 520, 100))]
    cells = [
        Cell((x, y, x + 100, end), r, c)
        for r, (y, end) in enumerate([(20, 45), (45, 100), (100, 180)])
        for c, x in enumerate(range(20, 520, 100))
    ]
    rows = marked_page(image, boxes, ["٩"] * 7, tables=SimpleNamespace(cells=lambda *args: cells))
    assert rows == ([[""] * 5] if separator else []) + [["٩", "-", "-", "-", "٩"], ["٩"] * 5]
