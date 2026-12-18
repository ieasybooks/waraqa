"""Protect the printed separator and digit order in short table readings."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.bidi import logical_from_visual
from waraqa.book import export
from waraqa.book.analyze import build_page, detect
from waraqa.book.decimals import decisions
from waraqa.book.layout_detector import Region
from waraqa.book.render import BookRenderer
from waraqa.ocr import RECOGNIZE_WINDOW, Recognition


def token(*, frame=False):
    page = np.full((70, 100), 230, np.uint8)
    page[18:35, 22:32] = 14
    page[15:33, 59:70] = 14
    for j, left in enumerate([43, 44, 45, 45, 45, 45, 45, 45, 44, 44, 43, 42, 42, 41]):
        page[29 + j, left : left + 3] = 14
    if frame:
        page[3:67, 87:90] = 14
        page[58:61, 5:94] = 14
    return page


def mirror_frame(crop):
    # Keep the decimal hook facing the same way when testing the left edge.
    mirrored = crop[:, ::-1].copy()
    mirrored[:, 20:-20] = crop[:, 20:-20]
    return mirrored


def read(text, confidence=0.95):
    return Recognition(text, text, confidence)


class Reader:
    def __init__(self, results):
        self.output = iter(results)
        self.sizes = []

    def recognize(self, crops, *, crop, split):
        views = list(crops)
        self.sizes.append(len(views))
        return [next(self.output) for _ in views]


def retry(original, probes, image=None):
    crop = token() if image is None else image
    return next(decisions(Reader(probes), [crop], [read(original)])).reading


@pytest.mark.parametrize("value,base", [("٥٫٤", "٤ره"), ("٥٫٢", "٥٢"), ("٥٫٠", ".."), ("٥٫١", "١ر٥")])
def test_return_a_whole_agreeing_reading_from_a_framed_crop(value, base):
    image = token(frame=True)
    prior = image.copy()
    best = Recognition(value, "visual", 0.91)
    assert retry(base, [read(".."), read(value, 0.81), best], image) == best
    assert np.array_equal(image, prior)


@pytest.mark.parametrize("alternative", ["٥٬٢", "٥،٢", "٥,٢", "5.2", "٥.٢", "٥٣", "٢٥", "٢٫٥", "٥ ٫ ٣", "-٥٫٢"])
def test_do_not_override_conflicting_readings(alternative):
    good = read("٥٫٢")
    assert retry("٥٢", [good, good, read(alternative)]) is None
    assert retry(alternative, [good] * 3) is None


@pytest.mark.parametrize("visual", ["٥ر٢", "٥ ر٢", "٥ر ٢", "٥ ر ٢", " ٥ر٢ ", "٥\tر\u00a0٢", "٠ ر٥"])
def test_spaced_competing_letter_veto_requires_a_confident_probe(visual):
    good = read("٥٫٢")
    strong = Recognition(logical_from_visual(visual), visual, 0.90)
    weak = Recognition(strong.text, visual, 0.899)
    image = token(frame=True)
    result = next(decisions(Reader([strong, good, good]), [image], [read("٥٢")]))
    assert result.reading is None and result.reason == "other letter"
    assert retry("٥٢", [good, weak, good], image) == good
    assert next(decisions(Reader([good] * 3), [image], [strong])).reading == good


@pytest.mark.parametrize("visual", ["٥ ر٢٣", "٥٢ ر", "ر ٥٢"])
def test_letter_must_fall_between_digits_and_match_the_component_count(visual):
    good = read("٥٫٢")
    alternative = Recognition(logical_from_visual(visual), visual, 0.95)
    assert retry("٥٢", [good, good, alternative]) == good


@pytest.mark.parametrize(
    "visual,reason", [("٥ ر٢", "accepted"), ("١٥ ر٢", "other letter"), ("٥ر٥a", "other letter"), ("٥رa٥", "accepted")]
)
def test_letter_in_a_longer_number_requires_printed_order_and_full_glyph_count(visual, reason):
    image = token()
    image[18:35, 4:14] = 14
    good = read("١٥٫٢")
    alternative = Recognition(logical_from_visual(visual), visual, 0.95)
    result = next(decisions(Reader([good, good, alternative]), [image], [read("")]))
    assert result.reason == reason
    assert result.reading == (good if reason == "accepted" else None)


@pytest.mark.parametrize("visual", ["٥٬ ٠", "٥ ٬٠", "٥, .", "٥، .", "٥,و .", "٥ . ٠", "٥؍٠"])
def test_preserve_visible_separators_even_when_a_zero_reads_as_a_dot(visual):
    original = Recognition(logical_from_visual(visual), visual, 0.9)
    good = read("٥٫٠")
    for base, probes in [(original, [good] * 3), (read(""), [good, good, original])]:
        decision = next(decisions(Reader(probes), [token()], [base]))
        assert decision.reason == "other punctuation"


def test_a_dense_comma_cannot_be_joined_into_a_decimal_by_agreeing_probes():
    image = token()
    image[29:35, 42:48] = 14
    # Blurred commas and thousands marks can already read as a spaced ٫.
    for original in ["٥ ٫ ٥", "٥٫ ٥", "٥ر٥"]:
        base = Recognition(logical_from_visual(original), original, 0.9)
        assert next(decisions(Reader([]), [image], [base])).reason == "flooded"


@pytest.mark.parametrize(
    "rows",
    [
        # The date slash and a thinned thousands mark in Noto Naskh Bold.
        [".....#", "....##", "...###", "..####", "..###.", ".####.", ".###..", "###...", "###...", "##....", "##...."],
        ["..##..", ".####.", "#####.", ".#####", "....#.", "....#.", "....#.", "...#..", "..#...", ".#....", "#....."],
    ],
)
def test_a_diagonal_or_thinned_mark_cannot_turn_into_a_decimal(rows):
    image = np.full((70, 100), 230, np.uint8)
    image[32:48, 31:41] = image[32:48, 53:63] = 14
    image[43:54, 44:50] = [[14 if ch == "#" else 230 for ch in row] for row in rows]
    assert next(decisions(Reader([]), [image], [read("٥ر٥")])).reason == "shape"


def test_single_or_low_confidence_probe_and_wrong_glyph_count_are_insufficient():
    for answers in [[read("٥٫٢"), read("٥٫٢", 0.74), read("")], [read("٥٫٢٣")] * 3, [read("5.2")] * 3]:
        assert retry("٥٢", answers) is None


def test_abstain_on_paper_noise_flooded_mark_missing_mark_or_joined_ink():
    flooded = token()
    flooded[29:43, 41:48] = 0
    touching = token()
    touching[32, 31:44] = 0
    plain = token()
    plain[:, 33:57] = 230
    for img in [plain, flooded, touching, np.full((65, 86), 240, np.uint8), np.empty((0, 0), np.uint8)]:
        assert retry("٥٢", [], img) is None


def test_many_table_crops_stay_aligned_with_skipped_entries_and_reader_batches():
    count = RECOGNIZE_WINDOW + 5
    crops = [c for _ in range(count) for c in (token(), np.full((30, 55), 240, np.uint8))]
    expected = [f"٥٫{i}" for i in ("٠١٢٣٤٥٦٧٨٩" * count)[:count]]
    reader = Reader([read(t) for t in expected for _ in range(3)])
    result = list(decisions(reader, crops, [read("")] * len(crops)))
    assert [d.reading.text if d.reading else "" for d in result] == [s for t in expected for s in (t, "")]
    assert max(reader.sizes) <= RECOGNIZE_WINDOW


def test_identical_crops_in_prose_and_rejected_tables_are_not_retried():
    raw = Image.fromarray(np.vstack([token(), token()]))
    boxes = [(18, 9, 78, 52), (18, 79, 78, 122)]
    for score in [0.35, 0.99]:
        region = Region("table", (1, 1, 98, 64), score)
        reader = Reader([read("٥٢")] * 2 + [read("٥٫٢")] * 3)
        models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im, r=region: [r]))
        found = detect(models, raw, boxes=boxes)
        assert found.texts == found.visuals == (["٥٫٢", "٥٢"] if score == 0.99 else ["٥٢"] * 2)


def test_tilted_frame_is_removed_without_dropping_a_tall_peripheral_digit():
    image = token()
    for i in range(5, 65):
        left = 86 + i // 12
        image[i, left : left + 3] = 0
    assert retry("٥٢", [read("٥٫٢")] * 3, image).text == "٥٫٢"
    close = token()[11:48, :].copy()
    close[4:32, 6:10] = 0
    assert retry("٥٢", [read("٥٫٢")] * 3, close) is None


def test_retry_does_not_change_an_existing_decimal_or_guess_a_three_digit_group():
    assert retry("٥٫٢", []) is None
    grouped = token()
    grouped[18:34, 75:81] = 14
    grouped[17:34, 85:91] = 14
    assert retry("١٢٣٤", [], grouped) is None


@pytest.mark.parametrize("original", ["(٠ ٥٫)", "[٠ ٥٫]", "|٥٢|", "-٥٢", "٥٢−", "٥٢%", "±٥٢"])
def test_never_drop_an_explicit_sign_or_delimiter(original):
    assert retry(original, [read("٥٫٢")] * 3) is None


@pytest.mark.parametrize("kind", ["parentheses", "bars", "brackets", "joined", "digit"])
def test_peripheral_glyphs_cannot_be_removed_as_a_frame(kind):
    image = token()
    top, bottom = (5, 65) if kind in ("brackets", "parentheses") else (10, 61)
    for x in (11, 87):
        image[top:bottom, x : x + 2] = 0
        if kind == "brackets":
            image[top : top + 2, x : x + 6] = image[bottom - 2 : bottom, x : x + 6] = 0
        if kind == "parentheses":
            for j in range(top, bottom):
                image[j, x : x + 2] = 230
                offset = (j - 35) ** 2 // 100
                image[j, x + offset : x + offset + 2] = 0
    if kind == "joined":
        image[60:62, 3:97] = 0
    if kind == "digit":
        image[2:68, 11:13] = image[2:68, 87:89] = 0
        image[20:29, 13:19] = 0
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"


def test_bars_inside_a_tight_line_are_not_vertical_rules():
    image = np.pad(token(), ((0, 0), (20, 20)), constant_values=230)
    assert retry("", [read("٥٫٢")] * 3, image).text == "٥٫٢"
    # These symbols span almost the full height and lie in the outer
    # quarters of the width, just inside the text rather than the frame.
    image[2:68, 22:24] = image[2:68, 116:118] = 14
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"


def test_close_vertical_rules_must_continue_across_a_horizontal_rule():
    # The line detector can include the rules of a tightly padded cell.
    image = np.pad(token(), ((0, 0), (20, 20)), constant_values=230)
    image[2:61, 22:24] = image[2:61, 116:118] = 14
    image[59:61, 5:135] = 14
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"
    image[61:67, 22:24] = 14
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"
    image[61:67, 116:118] = 14
    assert retry("", [read("٥٫٢")] * 3, image).text == "٥٫٢"
    image[17:35, 24] = 14
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"


def test_rows_of_a_thick_crossbar_do_not_prove_a_rule_continues_past_it():
    image = token()[7:53, :75].copy()
    image[:, 51:62] = image[:, 59:70].copy()
    image[:, 62:] = 230
    # The upright ends exactly at the edge of the side band. Only its
    # own three pixels of the horizontal rule fall within that band.
    image[2:40, 15:18] = image[38:40, 15:75] = 14
    assert next(decisions(Reader([]), [image], [read("")])).reason == "shape"
    image[40:44, 15:18] = 14
    assert retry("", [read("٥٫٢")] * 3, image).text == "٥٫٢"


def test_use_the_cell_paper_color_for_all_three_margins():
    seen = []

    def recognize(crops, **options):
        seen.extend(crops)
        return [read("٥٫٢")] * len(seen)

    crop = token()
    crop[crop == 230] = 200
    decision = next(decisions(SimpleNamespace(recognize=recognize), [crop], [read("٥٢")]))
    assert decision.reading.text == "٥٫٢"
    assert len(seen) == 3 and all(np.all(view[[0, -1]] == 200) for view in seen)


def test_exact_logical_values_and_visuals_survive_the_page_and_table_export():
    values = ["٥٫٤", "٥٫٢", "٥٫٠", "٥٫٢", "٥٫١"]
    image = Image.fromarray(np.vstack([token()] * len(values)))
    boxes = [(18, y + 9, 78, y + 52) for y in range(0, image.height, 70)]
    region = Region("table", (2, 2, 98, image.height - 2), 0.99)
    readings = [read(t) for t in ["٤ره", "٥٢", "..", "٥٢", "١ر٥"]]
    reader = Reader(readings + [read(t) for t in values for _ in range(3)])
    models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im: [region]))
    found = detect(models, image, boxes=boxes)
    page = build_page("p", image, found, SimpleNamespace(pairs=lambda *args: [])).page
    assert [(line.text, line.visual) for line in page.lines] == list(zip(values, values))
    assert page.assets[0].cells == [[v] for v in values]
    table = next(b for b in export.blocks(BookRenderer().render([page])) if b.kind == "table")
    assert table.rows == [[v] for v in values]


@pytest.mark.parametrize("alternative,value", [("٥ ر٢", "٥٢"), ("", "٥٫٢")])
def test_decimal_retries_keep_recovered_dashes_with_their_original_peers(alternative, value):
    gray = np.full((200, 540), 221, np.uint8)
    for x in range(20, 521, 100):
        gray[19:182, x - 1 : x + 2] = 5
    for y in (20, 100, 180):
        gray[y - 1 : y + 2, 19:522] = 5
    for x in (60, 460):
        gray[47:76, x : x + 4] = 12
    for x in (158, 258, 358):
        gray[60:62, x : x + 24] = 10
    gray[105:175, 23:117] = token()[:, 3:-3]
    image = Image.fromarray(gray)
    boxes = [(38, 26, 100, 78), (438, 46, 500, 98), (38, 114, 98, 157)]
    region = Region("table", (20, 20, 520, 180), 0.98)
    reader = Reader([read(t) for t in ["٩", "٨", "٥٢", "٥٫٢", "٥٫٢", alternative, "-", "-", "-"]])
    models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im: [region]))
    found = detect(models, image, boxes=boxes)
    page = build_page("p", image, found, SimpleNamespace(pairs=lambda *args: [])).page
    assert [line.text for line in page.lines] == ["٩", "٨", value, "-", "-", "-"]
    rows = [["٨", "-", "-", "-", "٩"], ["", "", "", "", value]]
    assert page.assets[0].cells == rows
    assert next(b for b in export.blocks(BookRenderer().render([page])) if b.kind == "table").rows == rows


def test_nested_prose_does_not_inherit_decimal_retry_from_outer_table():
    image = Image.fromarray(token())
    regions = [Region("table", (1, 1, 98, 64), 0.99), Region("text", (12, 6, 85, 57), 0.8)]
    reader = Reader([read("٥٢")])
    models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im: regions))
    assert detect(models, image, boxes=[(18, 9, 78, 52)]).texts == ["٥٢"]
    assert reader.sizes == [1]


def test_component_count_and_separator_position_must_both_match():
    four = token()
    four[18:35, 4:14] = 14
    assert retry("", [read("٥٫٢٣")] * 3) is None
    assert retry("", [read("٥٫٢٣")] * 3, four) is None
    assert retry("", [read("٥٥٫٢")] * 3, four).text == "٥٥٫٢"


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("width,overlap", [(9, 1), (3, 0), (3, 1), (2, 0), (1, 0)])
def test_a_digit_touching_a_frame_cannot_be_discarded(left, width, overlap):
    crop = token()
    crop[3:67, 88:91] = 14
    crop[13:54, 88 + overlap - width : 88 + overlap] = 14
    if left:
        crop = mirror_frame(crop)
    assert next(decisions(Reader([]), [crop], [read("")])).reason == "shape"


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("rule", ["stepped", "rotated", "corner", "shared", "tall"])
def test_one_extra_pixel_of_ink_cannot_widen_a_frame(rule, left):
    crop = token()
    if rule == "stepped":
        for y in range(3, 67):
            x = 88 + round((y - 35) * np.tan(np.deg2rad(1.5)))
            crop[y, x : x + 3] = 14
        assert retry("", [read("٥٫٢")] * 3, crop).text == "٥٫٢"
        # A two-pixel digit overlaps the rule by one, off its midpoint.
        crop[18:35, 87:89] = 14
    elif rule == "rotated":
        crop[:, 88:91] = 14
        crop[18:38, 87:90] = 14
        crop = np.asarray(Image.fromarray(crop).rotate(0.7, resample=Image.Resampling.BILINEAR, fillcolor=230))
    elif rule == "corner":
        crop[1:57, 88:91] = crop[53:57, 5:91] = 14
        assert retry("", [read("٥٫٢")] * 3, crop).text == "٥٫٢"
        crop[1:23, 87] = 14
    elif rule == "shared":
        crop[3:67, 88:91] = crop[5:32, 87] = crop[38:65, 91] = 14
    else:
        # More than 90% of the rule is joined to a tall stroke.
        for y in range(70):
            x = 88 + round((y - 35) * np.tan(np.deg2rad(2)))
            crop[y, x : x + 3] = 14
            if 2 <= y < 68:
                crop[y, x - 1] = 14
    if left:
        crop = mirror_frame(crop)
    assert next(decisions(Reader([]), [crop], [read("")])).reason == "shape"


@pytest.mark.parametrize(
    "visual,agrees",
    [("٥ ٠", True), ("٥ ٫ ٠", True), ("٠ ٥", False), ("٠ ٫ ٥", False), ("٥ ٠ ١", False), ("٥ ٥ ٥٫ ٥", False)],
)
def test_spaces_cannot_change_the_printed_digit_order(visual, agrees):
    spaced = Recognition(logical_from_visual(visual), visual, 0.9)
    good = read("٥٫٠")
    for base, probes in [(spaced, [good] * 3), (read(""), [good, good, spaced])]:
        decision = next(decisions(Reader(probes), [token()], [base]))
        assert decision.reading == (good if agrees else None)


def test_roll_back_a_retry_that_would_reclassify_the_page_as_a_picture():
    image = Image.fromarray(np.vstack([token()] * 8))
    boxes = [(18, y + 9, 78, y + 52) for y in range(0, image.height, 70)]
    regions = [Region("table", (1, 1, 98, 64), 0.99), Region("picture", (0, 0, *image.size), 0.9)]
    original = "كلمة أخرى"
    reader = Reader([read(original)] * len(boxes) + [read("٥٫٢")] * 3)
    models = SimpleNamespace(reader=reader, english=None, layout=SimpleNamespace(detect=lambda im: regions))
    found = detect(models, image, boxes=boxes)
    assert reader.sizes == [8, 3]
    assert found.texts == found.visuals == [original] * len(boxes)
    page = build_page("p", image, found, SimpleNamespace(pairs=lambda *args: [])).page
    assert [asset.label for asset in page.assets] == ["table"]


def test_abstain_when_a_letter_and_a_decimal_can_share_the_same_lower_curve():
    image = token()
    # Both ر and a genuine ٫ can widen at the bottom in Scheherazade New.
    # Even unanimous probes cannot resolve that ambiguity.
    probes = [read("١٫٤")] * 3
    assert retry("٤ر١", probes, image).text == "١٫٤"
    image[42, 39:46] = 14
    decision = next(decisions(Reader(probes), [image], [read("٤ر١")]))
    assert decision.reason == "shape" and decision.reading is None
