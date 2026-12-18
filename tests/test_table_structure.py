"""Differentiate printed spans from blank cells and broken dividers."""

import io
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from PIL import Image

from waraqa.book import export
from waraqa.book.analyze import _assets
from waraqa.book.layout_detector import Region
from waraqa.book.page import Page
from waraqa.book.render import BookRenderer
from waraqa.book.table_structure import printed_grid, reconcile_cells
from waraqa.book.tables import Cell


def drawing(xs, ys):
    image = np.full((ys[-1] + 20, xs[-1] + 20), 255, np.uint8)
    for y in ys:
        image[y - 1 : y + 2, xs[0] - 1 : xs[-1] + 2] = 0
    for x in xs:
        image[ys[0] - 1 : ys[-1] + 2, x - 1 : x + 2] = 0
    return image


def predictions(xs, ys):
    return [
        Cell((left, top, right, bottom), r, c)
        for r, (top, bottom) in enumerate(zip(ys, ys[1:]))
        for c, (left, right) in enumerate(zip(xs, xs[1:]))
    ]


XS = [20, 130, 210, 300, 420]
YS = [20, 95, 160, 240]
BOX = (20, 20, 420, 240)
LABEL = (325, 178, 405, 216)


def totals():
    image = drawing(XS, YS)
    image[162:239, 299:302] = 255
    return image


def test_totals_round_trip_as_a_span_in_rtl_exports():
    predicted = predictions(XS, YS)
    model = SimpleNamespace(cells=lambda gray, box: predicted)
    assets, _, _ = _assets(
        "sample",
        Image.fromarray(totals()),
        [Region("table", BOX, 0.99)],
        [(140, 110, 190, 150), LABEL, (150, 175, 200, 209), (40, 169, 120, 223), (222, 183, 276, 218)],
        ["٩", "المجموع", "-", "١٤٨٥٠", "  "],
        table_model=model,
    )
    page = Page.from_dict(Page("sample", 450, 260, [], [], [], assets).to_dict())
    assert len(predicted) == 12 and all(c.colspan == 1 for c in predicted)
    assert page.assets[0].spans[-1] == [[1, 2], [1, 1], [1, 1]]
    blocks = export.blocks(BookRenderer().render([page]))
    table = next(b for b in blocks if b.kind == "table")
    assert table.rows[-2][2] == "٩"
    assert table.rows[-1] == ["المجموع", "-", "١٤٨٥٠"]
    assert table.spans[-1][0] == (1, 2)
    with ZipFile(io.BytesIO(export.docx_bytes(blocks, {}, "", "."))) as document:
        doc = ElementTree.fromstring(document.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    rows = doc.findall(f".//{ns}tr")
    assert len(doc.findall(f".//{ns}gridCol")) == 4
    assert rows[-2].findall(ns + "tc")[2].find(".//" + ns + "t").text == "٩"
    first = rows[-1].find(ns + "tc")
    assert first.find(".//" + ns + "gridSpan").get(ns + "val") == "2"
    assert first.find(".//" + ns + "t").text == "المجموع"


@pytest.mark.parametrize(("shade", "gap"), [(0, 0), (245, 0), (0, 3), (0, 72), (220, 26)])
def test_an_empty_cell_with_any_remaining_divider_stays_separate(shade, gap):
    image = totals()
    image[162:239, 299:302] = shade
    image[200 - gap // 2 : 200 + (gap + 1) // 2, 299:302] = 255
    cells = predictions(XS, YS)
    assert reconcile_cells(cells, image, BOX, [LABEL]) == cells


def test_label_can_cross_missing_divider_but_separate_content_cannot():
    image = totals()
    cells = predictions(XS, YS)
    image[190:201, 257:358] = 30
    joined = reconcile_cells(cells, image, BOX, [(245, 180, 370, 212)])
    assert [(c.row, c.col, c.colspan) for c in joined if c.colspan > 1] == [(2, 2, 2)]
    assert reconcile_cells(cells, totals(), BOX, [LABEL, (230, 180, 270, 216)]) == cells
    image[162:191, 300] = 240
    assert reconcile_cells(cells, image, BOX, [(245, 160, 370, 212)]) == cells


def test_preserve_model_spans_incomplete_grids_and_damaged_outer_frames():
    image = totals()
    cells = predictions(XS, YS)
    for raw in [cells[1:], cells + [cells[0]], [Cell(cells[0].box, 0, 0, colspan=2), *cells[2:]]]:
        assert reconcile_cells(raw, image, BOX, [LABEL]) == raw
    image[70:75, 19:22] = 255
    assert reconcile_cells(cells, image, BOX, [LABEL]) == cells


def test_only_collapse_one_extra_model_row_with_clear_aligned_text():
    cells = predictions(XS, [20, 55, 95, 160, 240])
    image = drawing(XS, YS)
    lines = [(x + 6, y + 12, x + 36, y + 40) for y in YS[:-1] for x in XS[:-1]]
    fixed = reconcile_cells(cells, image, BOX, lines)
    assert [(c.row, c.col) for c in fixed] == [(i, j) for i in range(3) for j in range(4)]
    for conflicting in [lines[:-1], lines + [(30, 65, 60, 82)], [(30, 66, 60, 82), *lines[1:]]]:
        assert reconcile_cells(cells, image, BOX, conflicting) == cells
    # A one-pixel overlap does not establish a shared text band.
    assert reconcile_cells(cells, image, BOX, [(30, 59, 60, 87), *lines[1:]]) == cells


@pytest.mark.parametrize("kind", ["faint", "partial", "dashed", "broken"])
def test_even_a_partial_divider_protects_an_empty_row(kind):
    cells = predictions(XS, [20, 55, 95, 160, 240])
    image = drawing(XS, YS)
    lines = [(x + 10, y, x + 50, y + 24) for y in (62, 110, 183) for x in XS[:-1]]
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    if kind == "faint":
        image[57:59, 20:420] = np.minimum(image[57:59, 20:420], 240)
    elif kind == "partial":
        image[55, 22:245] = np.minimum(image[55, 22:245], 240)
    elif kind == "dashed":
        for x in range(20, 420, 12):
            image[55, x : x + 6] = 0
    else:
        for a, b in zip(XS[:2], XS[1:3]):
            image[54:57, a : a + 20] = image[54:57, b - 20 : b] = 0
    assert printed_grid(image, BOX) is not None
    assert reconcile_cells(cells, image, BOX, lines) == cells


def test_a_faint_partial_separator_can_run_through_a_single_text_box():
    cells = predictions(XS, [20, 55, 95, 160, 240])
    image = drawing(XS, YS)
    lines = [(x + 4, y + 12, end - 4, y + 42) for y in YS[:-1] for x, end in zip(XS, XS[1:])]
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    image[55, 138:201] = 240
    assert printed_grid(image, BOX) is not None
    assert reconcile_cells(cells, image, BOX, lines) == cells


def test_two_intervals_cannot_hide_a_double_height_row():
    cells = predictions(XS, [20, 100, 180, 260])
    image = drawing(XS, [20, 180, 260])
    lines = [(x + 10, y, x + 50, y + 30) for y in (120, 200) for x in XS[:-1]]
    assert reconcile_cells(cells, image, (20, 20, 420, 260), lines) == cells


def test_unruled_rows_cannot_collapse_into_one():
    cells = predictions(XS, [20, 95, 240])
    image = drawing(XS, [20, 240])
    lines = [(x + 6, 35, x + 34, 70) for x in XS[:-1]]
    assert reconcile_cells(cells, image, BOX, lines) == cells


def test_two_missing_dividers_in_consecutive_rows_lack_a_junction():
    image = totals()
    image[97:159, 299:302] = 255
    cells = predictions(XS, YS)
    assert reconcile_cells(cells, image, BOX, [LABEL, (325, 110, 405, 138)]) == cells


def test_a_detached_vertical_mark_is_not_evidence_of_a_crossing_label():
    image = totals()
    image[190:202, 300] = 0
    image[192:199, 255:285] = 0
    image[192:199, 315:341] = 0
    cells = predictions(XS, YS)
    assert reconcile_cells(cells, image, BOX, [(245, 180, 370, 212)]) == cells


def test_a_slanted_antialiased_label_crosses_the_divider():
    image = totals()
    cv2.line(image, (277, 189), (324, 211), 0, 2, cv2.LINE_AA)
    joined = reconcile_cells(predictions(XS, YS), image, BOX, [(265, 181, 336, 217)])
    assert [(c.row, c.col, c.colspan) for c in joined if c.colspan > 1] == [(2, 2, 2)]


@pytest.mark.parametrize("kind", ["crossed", "dashed", "faint", "dense"])
def test_divider_fragments_survive_even_in_a_label_box(kind):
    image = totals()
    if kind == "dense":
        image[192:200, 220:285] = image[192:200, 320:385] = image[192:200, 300] = 0
    else:
        image[196:199, 255:355] = 0
        if kind == "crossed":
            image[180:215, 300] = 0
        elif kind == "dashed":
            image[180:192, 299:302] = image[202:214, 299:302] = 0
        else:
            image[183:196, 300] = 240
    cells = predictions(XS, YS)
    assert reconcile_cells(cells, image, BOX, [(217, 178, 390, 218)]) == cells


def test_layout_and_prediction_centers_must_agree_with_the_printed_grid():
    image = totals()
    cells = predictions(XS, YS)
    assert reconcile_cells(cells, image, (6, 20, 420, 240), [LABEL]) == cells
    for misplaced in [(138, 22, 194, 89), (28, 104, 110, 132)]:
        raw = [Cell(misplaced, 0, 0), *cells[1:]]
        assert reconcile_cells(raw, image, BOX, [LABEL]) == raw


@pytest.mark.parametrize("on,off", [(6, 6), (2, 2), (1, 2), (3, 9)])
@pytest.mark.parametrize("inset", [20, 3])
def test_dotted_separator_survives_wide_text_boxes(on, off, inset):
    image = drawing(XS, YS)
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + inset, 52, end - inset, 79) for x, end in zip(XS, XS[1:])]
    lines += [(x + 10, y, x + 50, y + 24) for y in (110, 183) for x in XS[:-1]]
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    for x in range(20, 420, on + off):
        image[55, x : x + on] = 0
    assert printed_grid(image, BOX) is not None
    assert reconcile_cells(cells, image, BOX, lines) == cells


def test_short_partial_rule_is_measured_against_the_exposed_paper():
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + 24, y, end - 8, y + 26) for y in (50, 110, 185) for x, end in zip(XS, XS[1:])]
    image = drawing(XS, YS)
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    image[55, 22:39] = 0
    assert reconcile_cells(cells, image, BOX, lines) == cells


def test_wide_text_reaching_both_outer_fifths_is_not_a_dotted_rule():
    xs = [20, 320, 420]
    image = drawing(xs, YS)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 10, y + 20, end - 10, y + 54) for y in YS[:-1] for x, end in zip(xs, xs[1:])]
    # Wide, padded text with a dark baseline and several rising strokes.
    for x in (39, 69, 112, 154, 205, 249, 287):
        image[44:65, x : x + 3] = 0
        image[62:65, x : x + 15] = 0
    assert len(reconcile_cells(cells, image, BOX, lines)) == 6


def test_vertical_rule_fringes_in_a_narrow_column_are_not_a_separator():
    xs = [20, 60, 420]
    image = drawing(xs, YS)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 4, y + 20, x + 36, y + 54) for y in YS[:-1] for x in xs[:-1]]
    image[22:94, [22, 58]] = 210
    assert printed_grid(image, BOX).columns[0] == (22, 59)
    assert len(reconcile_cells(cells, image, BOX, lines)) == 6


@pytest.mark.parametrize("phase", range(6))
@pytest.mark.parametrize("text_top", [52, 62])
def test_sparse_dots_preserve_blank_row_inside_or_outside_text_boxes(phase, text_top):
    image = drawing(XS, YS)
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, end - 3, y + 24) for y in (text_top, 110, 183) for x, end in zip(XS, XS[1:])]
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    image[55, 20 + phase : 420 : 6] = 0
    assert reconcile_cells(cells, image, BOX, lines) == cells


@pytest.mark.parametrize("phase", range(6))
def test_sparse_dots_with_crossing_letters_need_only_two_openings(phase):
    xs = [20, 120, 220]
    box = (20, 20, 220, 240)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, x + 97, y + 30) for y in (45, 110, 183) for x in xs[:-1]]
    image = drawing(xs, YS)
    for x in xs[:-1]:
        for offset in (25, 49, 79):
            image[49:70, x + offset] = 0
    assert len(reconcile_cells(cells, image, box, lines)) == 6
    image[55, 20 + phase : 220 : 6] = 0
    assert printed_grid(image, box) is not None
    assert reconcile_cells(cells, image, box, lines) == cells


def keeps_blank_row(xs, image, *, right_inset=3):
    # Use the same wide detector boxes with and without the faint separator.
    box = (xs[0], YS[0], xs[-1], YS[-1])
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, end - right_inset, y + 35) for y in (45, 110, 183) for x, end in zip(xs, xs[1:])]
    assert printed_grid(image, box) is not None
    result = reconcile_cells(cells, image, box, lines)
    if result == cells:
        return True
    assert len(result) == 3 * (len(xs) - 1)
    return False


def faint_rule(xs, phase, pitch=14.5, dot_width=2):
    image = drawing(xs, YS)
    for x in np.arange(xs[0] + phase, xs[-1], pitch):
        stripe = image[54:57, int(x) : int(x) + dot_width]
        np.minimum(stripe, 232, out=stripe)
    return image


@pytest.mark.parametrize(
    "xs, pitch, dot_width, phases",
    [
        (XS, 14.5, 2, [4]),
        ([20, 50, 420], 14.5, 2, np.arange(0, 14.5, 0.5)),
        ([20, 390, 420], 14.5, 2, np.arange(0, 14.5, 0.5)),
        ([20, 48, 420], 15.8, 3, [1]),  # Two dots, one clipped to a pixel.
        ([20, 56, 420], 15.8, 3, [1]),  # Three dots clipped at both ends.
        ([20, 54, 420], 15.8, 4, [0]),  # Only one pixel of each end dot survives.
        ([20, 372, 420], 21.75, 4, [5]),
        ([20, 60, 420], 14.5, 3, [8.5]),  # Three dots with the last one clipped.
    ],
)
def test_faint_dotted_rule_with_fractional_pitch(xs, pitch, dot_width, phases):
    image = drawing(xs, YS)
    assert not keeps_blank_row(xs, image)
    for phase in phases:
        ruled = faint_rule(xs, phase, pitch, dot_width)
        assert keeps_blank_row(xs, ruled), phase


@pytest.mark.parametrize("divider, end, phase, speck", [(50, 420, 0, 201), (390, 420, 6.5, 207), (50, 140, 4, 90)])
def test_dots_above_or_below_a_rule_do_not_shift_its_pattern(divider, end, phase, speck):
    xs = [20, divider, end]
    image = faint_rule(xs, phase)
    for y in (53, 57):
        # The dot on an Arabic letter can sit two scanlines from the rule.
        labeled = image.copy()
        labeled[y : y + 2, speck : speck + 2] = 0
        assert keeps_blank_row(xs, labeled)


def test_fractional_spacing_survives_dots_absorbed_by_a_label():
    xs = [20, 50, 420]
    image = faint_rule(xs, 0)
    # Two strokes touch the rule, leaving 44 pixels between isolated dots.
    image[57:68, [223, 237]] = 0
    assert keeps_blank_row(xs, image)


def test_an_edge_speck_does_not_complete_a_train_of_taller_dots():
    xs = [20, 70, 120]
    image = drawing(xs, YS)
    for left in (23, 73):
        image[55, left] = 232
        image[54:58, left + 13 : left + 17] = 232
        image[54:58, left + 30 : left + 34] = 232
    assert not keeps_blank_row(xs, image)


@pytest.mark.parametrize("pitch, keep", [(18, True), (20, False)])
def test_a_single_wide_dot_cannot_give_a_run_two_pitches(pitch, keep):
    xs = [20, 62, 420]
    image = drawing(xs, YS)
    # The two edge marks are one pixel wide. Only the middle dot is five.
    image[54:57, [23, 59]] = 232
    image[54:57, 39:44] = 232
    for x in range(70, 417, pitch):
        image[54:57, x : x + 2] = 232
    assert keeps_blank_row(xs, image) is keep


def test_clipped_dots_too_far_apart_do_not_match_a_leader():
    xs = [20, 48, 420]
    image = drawing(xs, YS)
    image[54:57, [23, 45]] = 232
    for x in range(55, 414, 21):
        image[54:57, x : x + 4] = 232
    # At full width the edge dots would be 25 pixels apart. The leader repeats every 21.
    assert not keeps_blank_row(xs, image, right_inset=2)


@pytest.mark.parametrize("gap, keep", [(12, False), (14, True)])
def test_a_break_in_the_longer_run_cannot_reset_the_spacing_of_a_pair(gap, keep):
    xs = [20, 50, 132]
    image = drawing(xs, YS)
    # The longer run has gaps of 14, 15, 22 and 14 pixels.
    for x in [28, 28 + gap, 56, 70, 85, 107, 121]:
        image[54:57, x : x + 2] = 232
    assert keeps_blank_row(xs, image) is keep


@pytest.mark.parametrize(
    "dots, keep",
    [
        ([(34, 54, 2, 3)], True),  # The only visible position on the neighboring pattern.
        ([(28, 54, 2, 3), (43, 54, 2, 3)], True),  # Two dots can restart at a divider.
        ([], False),
        ([(36, 54, 2, 3)], False),  # A clean, central dot off the expected pattern.
        ([(34, 56, 2, 3)], False),
        ([(34, 55, 1, 1)], False),
        ([(33, 54, 4, 4)], False),
        ([(33, 53, 3, 4)], False),  # A centered Amiri Bold ٠ beside 2 × 3 dots.
        ([(26, 48, 2, 14), (34, 54, 2, 3)], False),  # ١٠ beside a dotted leader.
        ([(27, 56, 2, 8), (34, 54, 2, 3)], False),  # Stroke across the dot's bottom.
        ([(27, 57, 2, 8), (34, 54, 2, 3)], True),  # Text strictly below the dot.
        ([(27, 54, 2, 3), (34, 54, 2, 3)], False),
        ([(28, 54, 4, 3), (43, 54, 2, 3)], False),
        ([(28, 54, 2, 3), (43, 54, 2, 3), (35, 56, 1, 1)], False),
    ],
)
def test_a_leader_needs_matching_ink_in_the_narrow_column(dots, keep):
    xs = [20, 50, 420]
    image = drawing(xs, YS)
    for x in np.arange(63.5, 417, 14.5):
        image[54:57, int(x) : int(x) + 2] = 232
    for x, y, w, h in dots:
        image[y : y + h, x : x + w] = 232
    assert keeps_blank_row(xs, image) is keep


def test_a_dark_zero_does_not_extend_a_faint_leader():
    xs = [20, 48, 420]
    image = drawing(xs, YS)
    for x in np.arange(50, 418, 14.5):
        image[54:57, int(x) : int(x) + 2] = 232
    # Same position and dimensions as a rasterized 11 px Amiri ٠.
    image[54:57, 34:37] = 232
    assert keeps_blank_row(xs, image)
    image[54:57, 34:37] = [[216, 193, 255], [113, 2, 242], [218, 128, 255]]
    assert not keeps_blank_row(xs, image)


@pytest.mark.parametrize(
    "dot, train, keep",
    [
        (34, [63, 78, 92, 107, 121], True),
        (34, [63, 78, 92, 107], False),  # Too little support for just one dot.
        (34, [63, 78, 92, 107, 121, 132, 150, 165, 179], False),  # Irregular spacing.
        (30, [58, 72, 86, 100, 114, 128], False),  # Missing another dot at x=44.
        (31, [52, 94, 115, 136, 157, 178], False),  # Clipped edge, then a gap before the train.
    ],
)
def test_lone_dot_requires_a_regular_train_and_no_missing_dots(dot, train, keep):
    xs = [20, 50, train[-1] + 12]
    image = drawing(xs, YS)
    for x in [dot, *train]:
        image[54:57, x : x + 2] = 232
    assert keeps_blank_row(xs, image) is keep


@pytest.mark.parametrize(
    "divider, pair, start",
    [
        (60, [25, 39], 67),  # Missing third dot before the divider.
        (68, [36, 50], 74),  # The column fits three complete periods.
        (50, [28, 42], 70),  # The train stops short of the divider.
    ],
)
def test_a_short_pattern_needs_both_openings_to_be_covered(divider, pair, start):
    xs = [20, divider, 420]
    image = drawing(xs, YS)
    for x in [*pair, *range(start, 417, 14)]:
        image[54:57, x : x + 2] = 232
    assert not keeps_blank_row(xs, image)


def test_two_short_patterns_cannot_establish_a_separator():
    xs = [20, 50, 80]
    image = drawing(xs, YS)
    for x in (24, 38, 53, 67):
        image[54:57, x : x + 2] = 232
    assert not keeps_blank_row(xs, image)


@pytest.mark.parametrize("left, keep", [(20, False), (18, True)])
def test_a_pair_needs_three_whole_dots_in_the_neighboring_opening(left, keep):
    xs = [left, 60, 90, 420]
    image = drawing(xs, YS)
    # Moving the frame clips the first dot to a one-pixel edge speck.
    for x in (22, 36, 50, 64, 78):
        image[54:57, x : x + 2] = 232
    assert keeps_blank_row(xs, image) is keep


def test_a_clipped_speck_of_a_different_height_cannot_change_the_pitch():
    xs = [20, 66, 420]
    image = drawing(xs, YS)
    for x in np.arange(72, 418, 18.5):
        image[55, int(x)] = 232
    # Two irregular edge fragments surround a one-pixel-high dot.
    image[54, 23] = image[53:55, 24:26] = 232
    image[55, 44:46] = 232
    image[55:57, 63] = 232
    assert not keeps_blank_row(xs, image)


def test_a_train_cannot_corroborate_dots_across_an_empty_column():
    xs = [20, 50, 150, 420]
    image = drawing(xs, YS)
    for x in [28, 42, *range(156, 417, 14)]:
        image[54:57, x : x + 2] = 232
    assert not keeps_blank_row(xs, image)


@pytest.mark.parametrize("start, keep", [(23, False), (24, True)])
def test_a_single_dot_must_clear_the_edge(start, keep):
    xs = [20, 48, 420]
    image = drawing(xs, YS)
    for x in [start, *range(start + 44, 417, 22)]:
        image[54:57, x : x + 2] = 232
    assert keeps_blank_row(xs, image) is keep


@pytest.mark.parametrize("offset,starts", [(1, 16), (2, 12), (3, 12)])
def test_sparse_rules_must_align_across_columns(offset, starts):
    image = drawing(XS, YS)
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, end - 3, y + 35) for y in (45, 110, 183) for x, end in zip(XS, XS[1:])]
    for i, (x, end) in enumerate(zip(XS, XS[1:])):
        image[55 + offset * (i % 2), x + 5 : end - 4 : 6] = 0
    assert len(reconcile_cells(cells, image, BOX, lines)) == starts


def test_dots_touching_a_label_are_distinct_from_a_long_gap_in_the_rule():
    image = drawing(XS, YS)
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, end - 3, y + 35) for y in (45, 110, 183) for x, end in zip(XS, XS[1:])]
    for x, end in zip(XS, XS[1:]):
        mid = (x + end) // 2
        image[56:70, mid - 15 : mid + 15] = 0
        image[55, x + 5 : end - 4 : 6] = 0
        image[55, mid - 15 : mid + 15] = 255
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    for x, end in zip(XS, XS[1:]):
        image[55, x + 5 : end - 4 : 6] = 0
    assert printed_grid(image, BOX) is not None
    assert reconcile_cells(cells, image, BOX, lines) == cells


@pytest.mark.parametrize("control", ["stems", "short stems", "leader", "dashes", "noise", "different pitch"])
def test_repeated_text_and_ink_in_one_opening_do_not_prove_a_divider(control):
    image = drawing(XS, YS)
    cells = predictions(XS, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, end - 3, y + 35) for y in (45, 110, 183) for x, end in zip(XS, XS[1:])]
    for i, (x, end) in enumerate(zip(XS, XS[1:])):
        if control == "stems":
            image[49:70, x + 5 : end - 4 : 6] = 0
        elif control == "short stems":
            image[54:58, x + 5 : end - 4 : 6] = 0
        elif control == "leader" and i == 1:
            image[55, x + 5 : end - 4 : 6] = 0
        elif control == "dashes":
            image[55:57, x + 22 : x + 38] = 0
        elif control == "noise":
            image[55, [x + 6, x + 14, x + 37, x + 53, x + 57, x + 68]] = 0
        elif control == "different pitch":
            image[55, x + 5 : end - 4 : 6 + 4 * (i % 2)] = 0
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12


@pytest.mark.parametrize("left_y", [54, 55])
def test_staggered_dots_cannot_hide_a_long_blank_gap_on_the_median_scanline(left_y):
    xs = [20, 120, 220, 320, 420]
    image = drawing(xs, YS)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, x + 97, y + 35) for y in (45, 110, 183) for x in xs[:-1]]
    for x in xs[:-1]:
        image[left_y, x + 5 : x + 29 : 6] = 0
        image[55, x + 29] = 0
        image[56, x + 65 : x + 95 : 6] = 0
    assert len(reconcile_cells(cells, image, BOX, lines)) == 12
    for x in xs[:-1]:
        image[55, x + 35 : x + 65 : 6] = 0
    assert reconcile_cells(cells, image, BOX, lines) == cells


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("top", [43, 56])
def test_edge_aligned_labels_can_touch_the_last_dots_of_a_rule(right, top):
    xs = [20, 170, 320]
    image = drawing(xs, YS)
    box = (20, 20, 320, 240)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, x + 147, y + 35) for y in (40, 110, 183) for x in xs[:-1]]
    for x in xs[:-1]:
        left = x + (115 if right else 5)
        image[top : top + 12, left : left + 30] = 0
    assert len(reconcile_cells(cells, image, box, lines)) == 6
    image[55, 24:320:6] = 0
    assert printed_grid(image, box) is not None
    assert reconcile_cells(cells, image, box, lines) == cells


def test_compression_specks_on_repeated_labels_do_not_bridge_an_off_pitch_gap():
    xs = [20, 170, 320]
    image = drawing(xs, YS)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, x + 147, y + 35) for y in (45, 110, 183) for x in xs[:-1]]
    # JPEG ringing around two copies of 1,240 gave gaps of 75, 21 and 21 pixels.
    for x in xs[:-1]:
        image[51:71, x + 34 : x + 85 : 20] = 0
        image[55, [x + 14, x + 89, x + 110, x + 131]] = 240
    assert len(reconcile_cells(cells, image, (20, 20, 320, 240), lines)) == 6


def test_aligned_trailing_zeros_do_not_preserve_a_surplus_row():
    xs = [20, 105, 190]
    image = drawing(xs, YS)
    cells = predictions(xs, [20, 55, 95, 160, 240])
    lines = [(x + 3, y, x + 82, y + 35) for y in (45, 110, 183) for x in xs[:-1]]
    # Two neighboring ١٠٠٠٠ readings with the measured size and pitch of the zeros.
    for x in xs[:-1]:
        image[52:68, x + 12 : x + 18] = 0
        for left in [27, 40, 54, 67]:
            image[59:63, x + left : x + left + 4] = 0
    assert len(reconcile_cells(cells, image, (20, 20, 190, 240), lines)) == 6
