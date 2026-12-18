from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book import Line, Page, PageOptions, Role
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.recovery import recover_lines
from waraqa.book.text_lines import DBSettings, PageLines, TextLineDetector
from waraqa.ocr import Recognition

KNOWN = Recognition("هذا سطر مطبوع", "عوبطم رطس اذه", 0.94)
FOUND = Recognition("كان هنا سطر آخر", "رخآ رطس انه ناك", 0.91)
FLIPPED = Recognition("حروف معكوسة", "ةسوكعم فورح", 0.76)


def _box(y, height=40):
    return (40, y - height // 2, 440, y + height // 2)


def _case(count=1, pitch=40, gray=25):
    ys = [60 + pitch * i for i in range(8 + count)]
    missing = ys[4 : 4 + count]
    pixels = np.full((ys[-1] + 60, 500), 255, dtype=np.uint8)
    for y in ys:
        pixels[y - 8 : y + 8, 50:430:3] = gray if y in missing else 25
    boxes = [_box(y) for y in ys if y not in missing]
    lines = [Line(b, KNOWN.text, KNOWN.visual) for b in boxes]
    page = Page("page", 500, len(pixels), lines, list(range(len(lines))), [], [])
    return page, pixels, boxes, [_box(y) for y in missing]


def _reader(*readings):
    calls = []

    def recognize(images, *, crop, split):
        calls.append(images)
        if readings:
            return list(readings)
        return [FOUND] * (len(images) // 2) + [FLIPPED] * (len(images) // 2)

    return SimpleNamespace(recognize=recognize, calls=calls)


@pytest.mark.parametrize("pitch", [36, 40, 60])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_recover_only_complete_short_runs(count, pitch):
    page, pixels, boxes, weak = _case(count, pitch)
    page.lines[3].start = True
    before = page.to_dict()
    reader = _reader()
    added = recover_lines(page, reader, pixels, boxes, weak[::-1], [], [])
    if count > 2:
        assert not added and not reader.calls and page.to_dict() == before
        return
    assert added == weak
    assert page.order == [0, 1, 2, 3, *range(8, 8 + count), 4, 5, 6, 7]
    assert page.to_dict()["lines"][:8] == before["lines"]
    assert page.lines[8:] == [Line(b, FOUND.text, FOUND.visual) for b in weak]
    assert Page.from_dict(page.to_dict()) == page
    (strips,) = reader.calls
    for j in range(count):
        assert strips[j].shape == (pitch, 400)
        assert np.array_equal(strips[j][:, ::-1], strips[count + j])


@pytest.mark.parametrize(
    "kind",
    [
        "entry",
        "pair",
        "role",
        "english",
        "margin",
        "footnote",
        "column",
        "reversed",
        "sparse",
        "duplicate",
        "fragment",
        "other gap",
        "shifted",
    ],
)
def test_ambiguous_or_unreliable_anchors_do_not_request_an_extra_read(kind):
    page, pixels, boxes, weak = _case()
    if kind == "entry":
        page.entries = [(2, 3)]
    elif kind == "pair":
        page.pairs = [(4, 5)]
    elif kind == "role":
        page.lines[3].role = Role.MATN
    elif kind == "english":
        page.lines[4].reader = "english"
    elif kind in ("margin", "footnote"):
        boxes.append((460, 215, 480, 230))
        page.lines.append(Line(boxes[-1], "ح", "ح", Role.MARGINALIA if kind == "margin" else Role.FOOTNOTE))
        page.order.insert(4, 8)
    elif kind == "column":
        weak[0] = (280, 200, 500, 240)
    elif kind == "reversed":
        page.order.reverse()
    elif kind == "sparse":
        page.order = [3, 4, 5]
    elif kind == "duplicate":
        weak.append(weak[0])
    elif kind == "fragment":
        weak.append((50, 234, 70, 244))
    elif kind == "other gap":
        weak[0] = _box(234)
    elif kind == "shifted":
        page.lines[4].box = _box(275)
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


@pytest.mark.parametrize("protected", [(50, 288, 80, 296), (30, 271, 90, 279)])
def test_check_both_candidate_box_and_actual_strip(protected):
    page, pixels, boxes, weak = _case(pitch=60)
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [protected], [])
    assert not reader.calls


def test_low_contrast_rejects_show_through_before_ocr():
    page, pixels, boxes, weak = _case(gray=130)
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


@pytest.mark.parametrize(
    "text,confidence,reverse",
    [
        ("هذا سطر آخر", 0.91, 0.86),
        ("هذا سطر آخر", 0.91, 0.97),
        ("هذا سطر آخر", 0.68, 0.3),
        ("كلمة", 0.91, 0.3),
        ("جاء في ٣", 0.96, 0.2),
        ("هذا نص Latin", 0.96, 0.2),
        ("دار المعارف", 0.96, 0.2),
    ],
)
def test_one_failed_reading_rejects_both_insertions(text, confidence, reverse):
    page, pixels, boxes, weak = _case(2)
    reader = _reader(FOUND, Recognition(text, text, confidence), FLIPPED, Recognition("مقلوب", "مقلوب", reverse))
    before = page.to_dict()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert reader.calls and page.to_dict() == before


@pytest.mark.parametrize(
    "text, start",
    [
        ("٨١٣ - المؤمن كالغريب في الدنيا", True),
        ("كتاب الأسرار(٢)، وبعضهم بعنوان كتاب الأسرى(٣)", False),
        ("عن خبره كما قال الدارقطني [ر: ١٤٢٤]", False),
    ],
)
def test_recovery_accepts_numbered_prose_and_marks_new_entries(text, start):
    page, pixels, boxes, weak = _case()
    reader = _reader(Recognition(text, text[::-1], 0.95), FLIPPED)
    assert recover_lines(page, reader, pixels, boxes, weak, [], []) == weak
    line = page.in_order()[4]
    assert (line.text, line.visual, line.start) == (text, text[::-1], start)


@pytest.mark.parametrize("text", ["حدثنا أحمد ١٢٣٤", "دار المعارف ٣", "١٢٣٤٥٦", "قول محمد ٢"])
def test_recovery_rejects_number_heavy_readings_and_credits(text):
    page, pixels, boxes, weak = _case()
    reader = _reader(Recognition(text, text, 0.99), FLIPPED)
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])


@pytest.mark.parametrize("pitch", [36, 40, 60])
def test_a_single_undetected_row_uses_the_read_strip_as_its_box(pitch):
    page, pixels, boxes, _ = _case(pitch=pitch)
    reader = _reader()
    before = page.lines.copy()
    y = 60 + 4 * pitch
    expected = _box(y, pitch)
    assert recover_lines(page, reader, pixels, boxes, [], [], []) == [expected]
    assert page.lines[:-1] == before
    assert page.in_order()[4].box == expected
    ((strip, mirror),) = reader.calls
    assert np.array_equal(strip, pixels[expected[1] : expected[3], 40:440])
    assert np.array_equal(strip[:, ::-1], mirror)


@pytest.mark.parametrize(
    "problem",
    ["blank", "short", "rule", "edges", "two_rows", "paragraph", "fragment", "asset", "label", "few", "narrow"],
)
def test_a_double_gap_alone_cannot_trigger_recognition(problem):
    page, pixels, boxes, _ = _case(count=2 if problem == "two_rows" else 1)
    weak, excluded, labels = [], [], []
    if problem == "blank":
        pixels[200:240] = 255
    elif problem == "short":
        pixels[200:240, :155] = 255
    elif problem == "rule":
        pixels[200:240] = 255
        pixels[218:222, 40:440] = 25
    elif problem == "edges":
        pixels[200:210, 40:440] = 25
    elif problem == "paragraph":
        page.lines[4].start = True
    elif problem == "fragment":
        weak.append((320, 208, 350, 230))
    elif problem == "asset":
        excluded.append((40, 198, 50, 202))
    elif problem == "label":
        labels.append((_box(220), Role.MARGINALIA))
    elif problem == "few":
        page.order = page.order[2:-1]
    elif problem == "narrow":
        boxes[4] = page.lines[4].box = (90, 240, 440, 280)
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, excluded, labels)
    assert not reader.calls


@pytest.mark.parametrize(
    "text, confidence, reverse", [(FOUND.text, 0.69, 0.2), (FOUND.text, 0.95, 0.87), ("كلام جيد", 0.95, 0.4)]
)
def test_inferred_row_still_needs_confident_non_mirrored_prose(text, confidence, reverse):
    page, pixels, boxes, _ = _case()
    before = page.to_dict()
    reader = _reader(Recognition(text, text, confidence), Recognition(text, text, reverse))
    assert not recover_lines(page, reader, pixels, boxes, [], [], [])
    assert reader.calls and page.to_dict() == before


def _models():
    _, pixels, boxes, weak = _case()
    reads = _reader()

    def recognize(images, **kwargs):
        if len(images) == len(boxes):
            return [KNOWN] * len(images)
        return reads.recognize(images, **kwargs)

    return Models(
        reader=SimpleNamespace(recognize=recognize),
        lines=SimpleNamespace(detect=lambda im: boxes, detect_page=lambda im: PageLines(boxes, weak)),
        layout=SimpleNamespace(detect=lambda im: []),
        couplets=SimpleNamespace(pairs=lambda *args: []),
    ), Image.fromarray(pixels)


def test_default_and_dense_only_preserve_the_original_batch():
    models, image = _models()
    detect_page = models.lines.detect_page
    del models.lines.detect_page
    default = analyze_page(models, "page", image).page
    dense = analyze_page(models, "page", image, options=PageOptions(dense_lines=True)).page
    assert len(default.lines) == 8 and default == dense
    models.lines.detect_page = detect_page
    for both in [False, True]:
        result = analyze_page(models, "page", image, options=PageOptions(recover_lines=True, dense_lines=both)).page
        assert result.lines[:-1] == default.lines
        assert result.in_order()[4].text == FOUND.text


def test_page_recovery_works_even_if_the_detector_has_no_weak_boxes():
    models, image = _models()
    boxes = models.lines.detect(None)
    models.lines.detect_page = lambda im: PageLines(boxes, [])
    default = analyze_page(models, "page", image).page
    result = analyze_page(models, "page", image, options=PageOptions(recover_lines=True)).page
    assert result.lines[:-1] == default.lines
    assert result.in_order()[4].text == FOUND.text


def test_recovered_line_keeps_its_position_after_resizing_and_reload():
    models, image = _models()
    original = image.resize((2 * image.width, 2 * image.height), Image.Resampling.NEAREST)
    options = PageOptions(recover_lines=True, max_image_side=image.width)
    page = analyze_page(models, "page", original, options=options).page
    saved = Page.from_dict(page.to_dict())
    row = saved.in_order()[4]
    assert row.text == FOUND.text
    assert row.box == (80, 400, 880, 480)
    assert saved.layout_page().in_order()[4].box == _box(220)


def _detector(monkeypatch, **settings):
    from waraqa.book import text_lines

    prob = np.zeros((1, 1, 320, 320), np.float32)
    for i, score in enumerate((0.42, 0.53, 0.85, 0.92)):
        prob[0, 0, 40 + i * 60 : 60 + i * 60, 40:280] = score
    calls = []

    def run(outputs, inputs):
        calls.append(inputs)
        return [prob]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="image")], run=run)
    monkeypatch.setattr(text_lines, "session", lambda *args, **kwargs: session)
    return TextLineDetector("stub", **settings), calls


def test_detector_partitions_one_probability_map_without_changing_primary_boxes(monkeypatch):
    detector, calls = _detector(monkeypatch)
    pixels = np.zeros((320, 320), np.uint8)
    groups = detector.detect_page(pixels)
    assert len(calls) == 1 and len(groups.boxes) == 2 and len(groups.weak) == 1
    assert groups.boxes == detector.detect(pixels)
    only_skew = detector.detect_page(pixels, recover=False)
    assert only_skew.boxes == groups.boxes and not only_skew.weak
    assert len(only_skew.quads) == 2
    custom, _ = _detector(monkeypatch, settings=DBSettings(box_threshold=0.9, recovery_threshold=0.5))
    more = custom.detect_page(pixels)
    assert len(more.boxes) == 1 and len(more.weak) == 2
    assert more.boxes == custom.detect(pixels)


@pytest.mark.parametrize("threshold", [0.45, 0.4])
def test_custom_primary_cutoff_below_the_recovery_band_keeps_all_primary_boxes(monkeypatch, threshold):
    detector, calls = _detector(monkeypatch, settings=DBSettings(box_threshold=threshold))
    pixels = np.zeros((320, 320), np.uint8)
    rows = detector.detect_page(pixels)
    assert len(calls) == 1 and not rows.weak
    assert len(rows.quads) == len(rows.boxes) > 0
    assert rows.boxes == detector.detect(pixels)


@pytest.mark.parametrize("floor", [0, 1.1, float("nan")])
def test_invalid_floor_does_not_lower_the_reliable_cutoff(monkeypatch, floor):
    detector, calls = _detector(monkeypatch, settings=DBSettings(recovery_threshold=floor))
    with pytest.raises(ValueError, match="recovery_threshold"):
        detector.detect_page(np.zeros((320, 320), np.uint8))
    assert not calls
    assert detector.detect_page(np.zeros((320, 320), np.uint8), recover=False).boxes


@pytest.mark.parametrize("angle,turn", [(90, Image.Transpose.ROTATE_270), (270, Image.Transpose.ROTATE_90)])
def test_only_the_selected_orientation_supplies_weak_rows(angle, turn):
    models, image = _models()
    upright = np.asarray(image)
    detect = models.lines.detect_page
    models.lines.detect_page = lambda pixels: (
        detect(pixels) if np.array_equal(pixels, upright) else PageLines([], [_box(99)])
    )
    read = models.reader.recognize
    models.reader.recognize = lambda images, **kw: [KNOWN] * 5 if len(images) == 5 else read(images, **kw)
    page = analyze_page(models, "page", image.transpose(turn), options=PageOptions(recover_lines=True)).page
    assert page.rotation == angle and page.in_order()[4].text == FOUND.text


def test_page_pitch_rejects_one_proposal_spanning_two_rows():
    page, pixels, boxes, _ = _case(count=2)
    pixels[230:250, 50:430:3] = 25
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, [_box(240, 74)], [], [])
    assert not reader.calls


def test_dense_retry_uses_the_inserted_neighbor_only_when_both_options_are_on():
    models, image = _models()
    low = Recognition("سطر صعب", "بعص رطس", 0.4)
    retry = Recognition("سطر صحيح بعد المحاولة", "صحيح", 0.9)

    def recognize(images, **kwargs):
        return {8: [KNOWN] * 3 + [low] + [KNOWN] * 4, 2: [FOUND, FLIPPED], 1: [retry]}[len(images)]

    models.reader.recognize = recognize
    for dense, recover, expected in [(True, False, low), (False, True, low), (True, True, retry)]:
        opts = PageOptions(dense_lines=dense, recover_lines=recover)
        page = analyze_page(models, "page", image, options=opts).page
        assert page.lines[3].text == expected.text
        assert len(page.lines) == 8 + recover


def test_cli_requests_recovery_without_implicitly_retrying_dense_lines(monkeypatch, tmp_path):
    import importlib

    from waraqa import cli

    conversion = importlib.import_module("waraqa.book.convert")
    models, image = _models()
    low = Recognition("سطر صعب", "بعص رطس", 0.4)

    def recognize(images, **kwargs):
        return {8: [KNOWN] * 3 + [low] + [KNOWN] * 4, 2: [FOUND, FLIPPED], 1: [FOUND]}[len(images)]

    models.reader.recognize = recognize
    src, out = tmp_path / "sample.png", tmp_path / "out"
    image.save(src)
    monkeypatch.setattr(conversion, "resolve_model_paths", lambda **kwargs: object())
    monkeypatch.setattr(conversion, "load_models_from_paths", lambda *args, **kwargs: models)
    assert cli.main([str(src), "--page", "--recover-lines", "-o", str(out)]) == 0
    (page,) = conversion.load_pages(out)
    assert page.in_order()[4].text == FOUND.text
    assert page.lines[3].text == low.text
    assert FOUND.text in (out / "book.txt").read_text()


@pytest.mark.parametrize(
    "label",
    [
        "section_header",
        "caption",
        "marginalia",
        "matn",
        "footnote",
        "title",
        "page_header",
        "page_footer",
        "code",
        "picture",
        "formula",
        "ornament",
        "table",
    ],
)
def test_inserting_a_body_row_cannot_override_a_conflicting_region(label):
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region(label, _box(220), 0.99)]
    page = analyze_page(models, "page", image, options=PageOptions(recover_lines=True)).page
    assert all(line.text != FOUND.text for line in page.lines)


@pytest.mark.parametrize("label", ["text", "sharh"])
def test_compatible_body_hints_allow_recovery_on_a_plain_prose_page(label):
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region(label, _box(220), 0.99)]
    page = analyze_page(models, "page", image, options=PageOptions(recover_lines=True)).page
    assert page.in_order()[4].text == FOUND.text and page.in_order()[4].role == Role.BODY


def test_two_independent_gaps_keep_their_places_in_reading_order():
    page, pixels, boxes, weak = _case()
    weak.append(boxes.pop(1))
    page.lines.pop(1)
    page.order = list(range(len(page.lines)))
    recover_lines(page, _reader(), pixels, boxes, weak, [], [])
    assert [line.box for line in page.in_order()] == [_box(y) for y in range(60, 400, 40)]


def test_small_commentary_does_not_set_the_pitch_of_larger_main_text():
    page, pixels, boxes, weak = _case(pitch=60)
    for line in page.lines:
        line.role = Role.MATN
    for y in range(640, 1000, 30):
        boxes.append(_box(y, 28))
        page.order.append(len(page.lines))
        page.lines.append(Line(boxes[-1], KNOWN.text, KNOWN.visual, Role.SHARH))
    pixels = np.pad(pixels, ((0, 430), (0, 0)), constant_values=255)
    page.height = len(pixels)
    assert recover_lines(page, _reader(), pixels, boxes, weak, [], []) == weak
    assert page.in_order()[4].role == Role.MATN


@pytest.mark.parametrize("role", [Role.HEADING, Role.FOOTNOTE, Role.TABLE, Role.POETRY, Role.CAPTION])
def test_matching_nonprose_anchors_cannot_authorize_an_insertion(role):
    page, pixels, boxes, weak = _case()
    for line in page.lines:
        line.role = role
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_unrelated_roles_cannot_supply_missing_spacing_evidence():
    page, pixels, boxes, weak = _case()
    for line in page.lines[3:6]:
        line.role = Role.MATN
    boxes[5] = page.lines[5].box = _box(280)
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_competing_detection_at_upper_anchor_is_ambiguous_from_below():
    page, pixels, boxes, weak = _case()
    weak.append(_box(172))
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_an_unrelated_margin_note_outside_the_strip_does_not_block_recovery():
    page, pixels, boxes, weak = _case()
    note = (445, 215, 480, 230)
    assert recover_lines(page, _reader(), pixels, boxes, [*weak, note], [], []) == weak


def test_protected_ink_in_an_anchor_blocks_a_clear_candidate_strip():
    page, pixels, boxes, weak = _case()
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [(50, 165, 80, 175)], [])


def test_pale_page_cannot_satisfy_the_contrast_gate_by_ratio_alone():
    page, pixels, boxes, weak = _case()
    pixels[pixels < 255] = 225
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_recovery_requires_complete_reader_output():
    page, pixels, boxes, weak = _case()
    with pytest.raises(ValueError, match="mirrored crop"):
        recover_lines(page, _reader(FOUND), pixels, boxes, weak, [], [])


def test_short_image_uses_the_usual_padded_detector_without_weak_rows(monkeypatch):
    detector, calls = _detector(monkeypatch)
    pixels = np.zeros((100, 320), np.uint8)
    result = detector.detect_page(pixels)
    assert len(calls) == 1 and not result.weak and not result.quads
    assert result.boxes == detector.detect(pixels)


@pytest.mark.parametrize("text", ["", "Hello", "١٢٣٤", "من"])
@pytest.mark.parametrize("anchor", [3, 4])
def test_each_anchor_needs_arabic_letters(anchor, text):
    page, pixels, boxes, weak = _case()
    page.lines[anchor].text = text
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


@pytest.mark.parametrize("label", ["footnote", "matn", "caption", "marginalia", "section_header"])
def test_smaller_body_region_cannot_hide_conflicting_hint(label):
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region(label, (30, 197, 460, 243), 0.98), Region("text", _box(220), 0.31)]
    page = analyze_page(models, "page", image, options=PageOptions(recover_lines=True)).page
    assert all(line.text != FOUND.text for line in page.lines)


@pytest.mark.parametrize("left,other", [(200, None), (200, "weak"), (200, "reliable"), (60, "weak"), (60, "reliable")])
def test_partial_detection_or_split_row_cannot_supply_a_whole_line(left, other):
    page, pixels, boxes, _ = _case()
    weak = [(left, 200, 440, 240)]
    part = (40, 200, left - 2, 240)
    if other == "weak":
        weak.append(part)
    elif other == "reliable":
        page.order.append(len(boxes))
        boxes.append(part)
        page.lines.append(Line(part, "كلمة", "ةملك"))
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


def test_slightly_short_contour_reads_and_protects_the_full_shared_width():
    page, pixels, boxes, _ = _case()
    weak = [(60, 200, 440, 240)]
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [(40, 205, 54, 225)], [])
    assert not reader.calls
    assert recover_lines(page, reader, pixels, boxes, weak, [], []) == weak
    assert np.array_equal(reader.calls[0][0], pixels[200:240, 40:440])


def test_weak_row_cannot_extend_into_a_margin_even_if_the_center_is_in_the_body():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    original = models.lines.detect_page

    def detect(gray):
        rows = original(gray)
        return PageLines(rows.boxes, [(7, 200, 440, 240)])

    models.lines.detect_page = detect
    models.layout.detect = lambda img: [Region("marginalia", (0, 140, 32, 300), 0.94)]
    page = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert len(page.lines) == 8


def test_shared_prose_regions_keep_the_role_chosen_for_both_anchors():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda img: [
        Region("sharh", (20, 20, 460, 410), 0.94),
        Region("matn", (20, 20, 460, 410), 0.58),
    ]
    page = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert page.in_order()[4].text == FOUND.text
    assert page.in_order()[4].role == page.in_order()[3].role == page.in_order()[5].role == Role.BODY


def test_short_upper_anchor_cannot_authorize_a_new_paragraph():
    page, pixels, boxes, weak = _case()
    page.lines[3].box = boxes[3] = (200, 160, 440, 200)
    page.lines[4].start = True
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_another_column_cannot_supply_the_required_spacing_evidence():
    page, pixels, boxes, weak = _case()
    for i in (0, 1, 2, 5, 6, 7):
        x, y, r, b = boxes[i]
        page.lines[i].box = boxes[i] = (x + 500, y, r + 500, b)
    page.width = 1000
    pixels = np.tile(pixels, (1, 2))
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_overwide_row_cannot_absorb_an_undetected_margin():
    page, pixels, boxes, weak = _case()
    assert not recover_lines(page, _reader(), pixels, boxes, [(0, 200, 500, 240)], [], [])


@pytest.mark.parametrize("fragment", [True, False])
def test_short_lower_anchor_cannot_hide_the_end_of_a_split_row(fragment):
    page, pixels, boxes, _ = _case()
    boxes[4] = page.lines[4].box = (200, 240, 440, 280)
    weak = [(200, 200, 440, 240)]
    if fragment:
        weak.append((40, 200, 195, 240))
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_low_score_code_still_protects_the_candidate():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region("code", _box(220), 0.31)]
    result = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert len(result.lines) == 8


def test_body_regions_on_the_anchors_do_not_override_matn_at_the_candidate():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [
        Region("matn", (20, 150, 460, 285), 0.94),
        Region("text", _box(180), 0.95),
        Region("text", _box(260), 0.95),
    ]
    result = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert len(result.lines) == 8


def test_regular_spacing_needs_independent_support_not_an_interpolated_median():
    page, pixels, boxes, weak = _case()
    for i, y in zip([1, 2, 3, 4, 5], [140, 158, 180, 260, 320], strict=True):
        boxes[i] = page.lines[i].box = _box(y)
    page.order = [1, 2, 3, 4, 5]
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_a_staggered_column_cannot_lend_an_interval_through_an_intermediate_row():
    page, pixels, boxes, weak = _case()
    page.width = 700
    pixels = np.pad(pixels, ((0, 0), (0, 200)), constant_values=255)
    boxes[1] = page.lines[1].box = (260, 80, 660, 120)
    boxes[2] = page.lines[2].box = (150, 120, 550, 160)
    page.order = [1, 2, 3, 4]
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_fragment_just_beyond_the_strip_can_still_belong_to_a_tall_detection():
    page, pixels, boxes, _ = _case()
    weak = [_box(220, 80), (50, 237, 90, 247)]
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


@pytest.mark.parametrize(("left", "right"), [(200, 440), (40, 280), (0, 500)])
@pytest.mark.parametrize("fragment", [False, True])
def test_matching_neighbors_and_candidate_must_fit_the_surrounding_column(left, right, fragment):
    page, pixels, boxes, _ = _case()
    for i in (3, 4):
        _, top, _, bottom = boxes[i]
        boxes[i] = page.lines[i].box = (left, top, right, bottom)
    weak = [(left, 200, right, 240)]
    if fragment:
        weak.append((40, 200, 190, 240) if left > 40 else (290, 200, 440, 240))
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


def test_a_small_shared_indent_cannot_hide_a_competing_fragment():
    page, pixels, boxes, _ = _case()
    for i in (3, 4):
        _, top, _, bottom = boxes[i]
        boxes[i] = page.lines[i].box = (65, top, 440, bottom)
    weak = [(65, 200, 440, 240)]
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, [*weak, (40, 200, 60, 240)], [], [])
    assert not reader.calls
    assert recover_lines(page, reader, pixels, boxes, weak, [], []) == weak
    assert np.array_equal(reader.calls[0][0], pixels[200:240, 40:440])


@pytest.mark.parametrize("fragment", [True, False])
def test_median_column_with_no_matching_support_cannot_authorize_a_partial_line(fragment):
    page, pixels, boxes, _ = _case()
    # The two independent rows start at 200 and 40. Both neighbors start at
    # their midpoint, which would hide the left end of a split row.
    page.order = [2, 3, 4, 5]
    for i, left in zip(page.order, [200, 120, 120, 40], strict=True):
        _, top, right, bottom = boxes[i]
        boxes[i] = page.lines[i].box = (left, top, right, bottom)
    weak = [(120, 200, 440, 240)]
    if fragment:
        weak.append((40, 200, 115, 240))
    reader = _reader()
    assert not recover_lines(page, reader, pixels, boxes, weak, [], [])
    assert not reader.calls


def test_a_recovered_row_cannot_enable_dense_retry_at_an_unrelated_column_edge():
    left = [_box(y) for y in (60, 100, 180, 220)]
    right = [(550, y - 25, 950, y + 25) for y in (60, 96, 136)]
    boxes = left + right
    weak = [_box(140, 50)]
    pixels = np.full((300, 1000), 255, np.uint8)
    for x, top, r, bottom in boxes + weak:
        y = (top + bottom) // 2
        pixels[y - 8 : y + 8, x + 10 : r - 10 : 3] = 25
    low = Recognition("نص صعب", "بعص صن", 0.4)
    primary = [KNOWN] * len(boxes)
    primary[5] = low

    def recognize(images, **kwargs):
        return {7: primary, 2: [FOUND, FLIPPED], 1: [FOUND]}[len(images)]

    models, _ = _models()
    models.reader.recognize = recognize
    models.lines = SimpleNamespace(detect=lambda im: boxes, detect_page=lambda im: PageLines(boxes, weak))
    for recover in (False, True):
        opts = PageOptions(dense_lines=True, recover_lines=recover)
        page = analyze_page(models, "p", Image.fromarray(pixels), options=opts).page
        assert len(page.lines) == len(boxes) + recover
        assert page.lines[5].text == low.text


def test_a_role_transition_cannot_be_filled_even_with_enough_spacing_on_both_sides():
    page, pixels, boxes, weak = _case()
    for line in page.lines[4:]:
        line.role = Role.MATN
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_duplicate_prose_labels_confined_to_the_gap_still_conflict():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region("text", _box(220), 0.99), Region("matn", _box(220), 0.95)]
    result = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert len(result.lines) == 8


def test_only_one_independent_interval_even_with_two_supporting_rows():
    page, pixels, boxes, weak = _case()
    page.order = [0, 1, 2, 3, 4]
    page.lines[2].role = Role.FOOTNOTE
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_spacing_in_another_column_cannot_displace_a_supported_gap():
    page, pixels, boxes, weak = _case()
    pixels = np.pad(pixels, ((0, 0), (0, 500)), constant_values=255)
    page.width = 1000
    for y in range(60, 400, 24):
        b = (540, y - 15, 940, y + 15)
        page.order.append(len(boxes))
        boxes.append(b)
        page.lines.append(Line(b, KNOWN.text, KNOWN.visual))
    assert recover_lines(page, _reader(), pixels, boxes, weak, [], []) == weak


def test_a_short_lower_anchor_must_still_overlap_most_of_the_column():
    page, pixels, boxes, weak = _case()
    boxes[4] = page.lines[4].box = (240, 240, 440, 280)
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


@pytest.mark.parametrize("width,height", [(400, 96), (300, 80)])
def test_tall_detections_need_similar_neighbors_and_a_line_shaped_contour(width, height):
    page, pixels, boxes, _ = _case()
    for i, (x, top, _, bottom) in enumerate(boxes):
        boxes[i] = page.lines[i].box = (x, top, x + width, bottom)
    weak = [(40, 220 - height // 2, 40 + width, 220 + height // 2)]
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


@pytest.mark.parametrize("above,below", [(29, 44), (35, 53), (30, 50)])
def test_displaced_proposal_must_fit_the_spacing_on_both_sides(above, below):
    page, pixels, boxes, _ = _case()
    y = 180 + above
    for i in range(4, 8):
        boxes[i] = page.lines[i].box = _box(y + below + (i - 4) * 40)
    pixels[200:] = 255
    for center in (y, y + below):
        pixels[center - 8 : center + 8, 50:430:3] = 25
    assert not recover_lines(page, _reader(), pixels, boxes, [_box(y)], [], [])


def test_sparse_lines_are_too_far_apart_for_dense_missing_row_recovery():
    page, pixels, boxes, weak = _case(pitch=72)
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_intermediate_height_cannot_bridge_two_different_text_sizes():
    page, pixels, boxes, weak = _case()
    boxes[3] = page.lines[3].box = _box(180, 24)
    boxes[4] = page.lines[4].box = _box(260, 60)
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [])


def test_proposed_gap_cannot_raise_the_median_of_a_short_column():
    page, pixels, boxes, weak = _case()
    boxes[0] = page.lines[0].box = _box(20)
    page.order = [0, 1, 2, 3, 4]
    assert recover_lines(page, _reader(), pixels, boxes, weak, [], []) == weak


@pytest.mark.parametrize("left,right", [(240, 180), (180, 240)])
def test_an_interval_with_one_end_in_another_column_cannot_change_the_pitch(left, right):
    page, pixels, boxes, weak = _case()
    page.width = 660
    pixels = np.pad(pixels, ((0, 0), (0, 160)), constant_values=255)
    boxes[0] = page.lines[0].box = (left, 0, left + 400, 40)
    boxes[1] = page.lines[1].box = (right, 80, right + 400, 120)
    page.lines[2].role = Role.FOOTNOTE
    boxes[7] = page.lines[7].box = _box(420)
    assert recover_lines(page, _reader(), pixels, boxes, weak, [], []) == weak


def test_rejected_picture_does_not_act_as_a_prose_label():
    from waraqa.book.layout_detector import Region

    models, image = _models()
    models.layout.detect = lambda im: [Region("picture", _box(220), 0.31)]
    result = analyze_page(models, "p", image, options=PageOptions(recover_lines=True)).page
    assert result.in_order()[4].text == FOUND.text


def test_commentary_stays_distinct_from_body_when_main_text_is_present():
    page, pixels, boxes, weak = _case()
    page.lines[0].role = Role.MATN
    assert not recover_lines(page, _reader(), pixels, boxes, weak, [], [(weak[0], Role.SHARH)])
