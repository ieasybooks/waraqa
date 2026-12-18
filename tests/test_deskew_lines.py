from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from waraqa.bidi import visual_label
from waraqa.book import Line, Page, PageOptions, Role
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.deskew import page_skew, retry_deskewed_lines
from waraqa.book.text_lines import PageLines, axis_box
from waraqa.ocr import Recognition


def _read(text, confidence=0.9):
    return Recognition(text, visual_label(text), confidence)


OLD = _read("هذا سطر", 0.45)
BETTER = _read("هذا سطر صحيح")
DENSE = _read("قراءة أقرب إلى الأصل")
NUMBERED = _read("رقم ٣")
OPTS = PageOptions(deskew_lines=True)


def _print(angles):
    pixels = np.full((80 + 34 * len(angles), 500), 255, np.uint8)
    quads = []
    for i, angle in enumerate(angles):
        y = 54 + i * 34
        drop = round(210 * np.tan(np.radians(angle)))
        quads.append(
            np.array([[40, y - drop - 12], [460, y + drop - 12], [460, y + drop + 12], [40, y - drop + 12]], np.int32)
        )
        cv2.line(pixels, (40, y - drop), (460, y + drop), 0, 2)
    return pixels, PageLines([axis_box(q) for q in quads], [], quads)


def _models(pixels, rows, *, primary=OLD, retry=BETTER):
    calls = []

    def detect_page(gray, *, recover=True):
        if np.array_equal(gray, pixels):
            return rows
        return PageLines([], [])

    def recognize(images, *, crop, split):
        assert not crop and not split
        calls.append(images)
        if len(images) == len(rows.boxes):
            return [primary if i == 3 else NUMBERED for i in range(len(images))]
        if len(images) == 5:
            return [NUMBERED] * 5
        assert len(images) == 1
        return [retry(images[0]) if callable(retry) else retry]

    models = Models(
        reader=SimpleNamespace(recognize=recognize),
        lines=SimpleNamespace(detect=lambda im: rows.boxes, detect_page=detect_page),
        layout=SimpleNamespace(detect=lambda im: []),
        couplets=SimpleNamespace(pairs=lambda *args: []),
    )
    return models, calls


@pytest.mark.parametrize("angle", [-8, -3, 1, 4, 8])
def test_only_the_reread_is_leveled_and_keeps_both_ends_of_the_print(angle):
    pixels, rows = _print([angle] * 8)
    assert page_skew(rows, 500) == pytest.approx(angle, abs=0.15)
    image = Image.fromarray(pixels)
    models, calls = _models(pixels, rows)
    original = analyze_page(models, "page", image).page
    assert len(calls) == 1
    retried = analyze_page(models, "page", image, options=OPTS).page
    assert len(calls) == 3 and np.array_equal(calls[0][3], calls[1][3])
    y, x = np.where(calls[2][0] < 90)
    assert max(y) - min(y) <= 3 and max(x) - min(x) >= 418
    original.lines[3].text, original.lines[3].visual = BETTER.text, BETTER.visual
    assert retried == original and np.array_equal(image, pixels)


@pytest.mark.parametrize("angles", [[4] * 4, [0.5] * 8, [10] * 8, [3] * 6 + [-3] * 2, [2] * 4 + [3.4] * 4])
def test_abstain_without_a_consistent_printed_slope(angles):
    pixels, rows = _print(angles)
    models, calls = _models(pixels, rows)
    page = analyze_page(models, "page", Image.fromarray(pixels), options=OPTS).page
    assert len(calls) == 1 and page.lines[3].text == OLD.text


@pytest.mark.parametrize("marker,accept", [("(٣)", True), ("(٤)", False), ("٣", False), ("", False)])
def test_deskew_can_improve_numbered_prose_only_with_the_same_reference(marker, accept):
    pixels, rows = _print([4] * 8)
    primary = _read("المتن رقم (٣)", 0.45)
    retry = _read("هذا هو المتن رقم " + marker)
    models, calls = _models(pixels, rows, primary=primary, retry=retry)
    result = analyze_page(models, "page", Image.fromarray(pixels), options=OPTS).page
    assert len(calls) == 2
    expected = retry if accept else primary
    assert (result.lines[3].text, result.lines[3].visual) == (expected.text, expected.visual)


def test_short_fragments_cannot_vote_and_one_disagreeing_row_is_skipped():
    pixels, rows = _print([4] * 8)
    assert not page_skew(rows, 1500)
    pixels, rows = _print([4] * 3 + [-2] + [4] * 4)
    assert page_skew(rows, 500) == pytest.approx(4, abs=0.15)
    models, calls = _models(pixels, rows)
    analyze_page(models, "page", Image.fromarray(pixels), options=OPTS)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "text", ["قال ١", "رواية 3", "قال Latin", "قال ٪", "قال %", "قال §", "﴿قال﴾", "قال ۞", "قال ۚ", "دار المعارف"]
)
def test_protect_sensitive_print_on_both_readings(text):
    pixels, rows = _print([4] * 8)
    for before, after in [(_read(text, 0.3), BETTER), (OLD, _read(text + " كذلك"))]:
        models, calls = _models(pixels, rows, primary=before, retry=after)
        page = analyze_page(models, "page", Image.fromarray(pixels), options=OPTS).page
        assert len(calls) == (1 if before != OLD else 2)
        assert page.lines[3].text == before.text


@pytest.mark.parametrize(
    "before,after",
    [
        (OLD, _read("أحسن من ذي قبل", 0.59)),
        (_read("ورجله", 0.94), _read("ورجه", 0.98)),
        (_read("هذا نص", 0.83), _read("كلام صحيح", 0.86)),
        (_read("قال", 0.25), _read("عاد", 0.90)),
    ],
)
def test_confidence_and_length_both_matter(before, after):
    pixels, rows = _print([4] * 8)
    models, calls = _models(pixels, rows, primary=before, retry=after)
    page = analyze_page(models, "page", Image.fromarray(pixels), options=OPTS).page
    assert len(calls) == 2 and page.lines[3].text == before.text


def _retry(pixels, rows, primary, page, excluded=()):
    calls = []

    def recognize(images, **kw):
        calls.extend(images)
        return [BETTER] * len(images)

    retry_deskewed_lines(
        page, SimpleNamespace(recognize=recognize), pixels, rows, primary, list(excluded), page_skew(rows, page.width)
    )
    return calls


def _page(rows):
    primary = [OLD] * len(rows.boxes)
    lines = [Line(tuple(map(round, box)), OLD.text, OLD.visual) for box in rows.boxes]
    return primary, Page("sample", 500, 80 + 34 * len(lines), lines, list(range(len(lines))), [], [])


def test_numbered_footnotes_and_possible_folios_skip_deskew():
    pixels, rows = _print([4] * 8)
    primary, page = _page(rows)
    primary[3] = _read("( ١٩ — أول مجمع الزوائد )", 0.4)
    page.lines[3].text, page.lines[3].visual = primary[3].text, primary[3].visual
    page.lines[3].role = Role.FOOTNOTE
    assert len(_retry(pixels, rows, primary, page)) == 7
    assert page.lines[3].text == primary[3].text


def test_appended_marks_and_changed_primary_readings_keep_their_original_indices():
    pixels, rows = _print([3] * 14)
    primary, page = _page(rows)
    page.lines[0].role = Role.TABLE
    page.lines[1].reader = "english"
    page.lines[2].text = "قراءة أخرى"
    page.lines[3].visual = "صن"
    page.lines[4].box = page.lines[3].box
    page.entries = [(5, 6)]
    page.pairs = [(7, 8)]
    page.lines[10].role = Role.FOOTNOTE
    page.lines[11].role = Role.SHARH
    page.lines[12].role = Role.MATN
    page.lines[13].role = Role.HEADING
    page.lines.append(Line((1, 2, 3, 4), "-", "-", Role.TABLE))
    page.order.append(14)
    expected = Page.from_dict(page.to_dict())
    for i in range(9, 13):
        expected.lines[i].text, expected.lines[i].visual = BETTER.text, BETTER.visual
    assert len(_retry(pixels, rows, primary, page)) == 4
    assert page == expected


@pytest.mark.parametrize("turn", [90, 270])
def test_quads_follow_the_chosen_orientation(turn):
    pixels, rows = _print([-4] * 8)
    models, calls = _models(pixels, rows)
    page = analyze_page(models, "p", Image.fromarray(pixels).rotate(-turn, expand=True), options=OPTS).page
    assert page.rotation == turn and page.lines[3].text == BETTER.text
    assert [len(batch) for batch in calls] == [5, 8, 1]


@pytest.mark.parametrize("angle", [1.1, 3.5])
@pytest.mark.parametrize("reject_first", [False, True])
def test_priority_applies_per_unchanged_reading(angle, reject_first):
    pixels, rows = _print([angle] * 8)
    sequence = []

    def retry(crop):
        choice = DENSE if crop.shape == (34, 420) else BETTER
        sequence.append(choice)
        return OLD if reject_first and len(sequence) == 1 else choice

    models, _ = _models(pixels, rows, retry=retry)
    page = analyze_page(
        models, "page", Image.fromarray(pixels), options=replace(OPTS, dense_lines=True, recover_lines=True)
    ).page
    first, second = (DENSE, BETTER) if angle < 1.5 else (BETTER, DENSE)
    assert sequence == ([first, second] if reject_first else [first])
    assert page.lines[3].text == sequence[-1].text


@pytest.mark.parametrize("text", ["نص", "ـَُّ", ""])
def test_short_original_is_not_retried(text):
    pixels, rows = _print([3] * 8)
    models, calls = _models(pixels, rows, primary=_read(text))
    analyze_page(models, "page", Image.fromarray(pixels), options=OPTS)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "region",
    [
        (230, 129, 240, 131),  # Raw box above the neighbor-clamped source crop.
        (28, 155, 29, 157),  # Original crop to the left of the leveled crop.
        (462, 184, 464, 188),  # Only the leveled crop reaches this corner.
        (30, 126, 32, 129),  # Just inside the allowance for rounding and interpolation.
    ],
)
def test_protected_ink_at_either_crop_boundary_blocks_the_retry(region):
    pixels, rows = _print([4] * 8)
    primary, page = _page(rows)
    _retry(pixels, rows, primary, page, [region])
    assert page.lines[3].text == OLD.text
    assert page.lines[6].text == BETTER.text


def test_real_contours_keep_slope_and_primary_order_in_one_pass(monkeypatch):
    from waraqa.book import text_lines

    prob = np.zeros((1, 1, 384, 512), np.float32)
    for y in range(50, 355, 50):
        cv2.line(prob[0, 0], (70, y - 14), (450, y + 14), 0.97, 12)
    calls = []

    def run(outputs, inputs):
        calls.append(inputs)
        return [prob]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="image")], run=run)
    monkeypatch.setattr(text_lines, "session", lambda *args, **kwargs: session)
    detector = text_lines.TextLineDetector("stub")
    pixels = np.zeros((768, 1024), np.uint8)
    rows = detector.detect_page(pixels, recover=False)
    assert len(calls) == 1
    assert [axis_box(q) for q in rows.quads] == rows.boxes == detector.detect(pixels)
    assert page_skew(rows, 1024) == pytest.approx(4.2, abs=0.2)


def test_cli_retries_at_the_limited_size_and_saves_native_geometry(monkeypatch, tmp_path):
    import importlib

    from waraqa import cli
    from waraqa.book import load_pages

    conversion = importlib.import_module("waraqa.book.convert")
    pixels, rows = _print([3] * 8)
    image = Image.fromarray(pixels).resize((1000, 704))
    source, out = tmp_path / "slope.png", tmp_path / "out"
    image.save(source)
    image.thumbnail((500, 500))
    models, calls = _models(np.asarray(image), rows)
    monkeypatch.setattr(conversion, "resolve_model_paths", lambda **kw: object())
    monkeypatch.setattr(conversion, "load_models_from_paths", lambda *args, **kwargs: models)
    assert cli.main([str(source), "--page", "--deskew-lines", "--max-image-side", "500", "-o", str(out)]) == 0
    (page,) = load_pages(out)
    assert len(calls) == 2
    assert page.width == 1000 and page.height == 704
    assert page.lines[3].box == tuple(2 * x for x in rows.boxes[3])
    assert page.lines[3].text == BETTER.text and page.lines[3].visual == BETTER.visual
    assert BETTER.text in (out / "book.txt").read_text()


def test_searchable_text_changes_without_moving_the_scan(tmp_path):
    import pypdfium2 as pdfium

    from waraqa.book import searchable_pdf
    from waraqa.book.page import Source

    pixels, rows = _print([-4] * 8)
    image = Image.fromarray(pixels)
    source, out = tmp_path / "slope.pdf", tmp_path / "searchable.pdf"
    image.save(source, resolution=72)
    models, _ = _models(pixels, rows)
    page = analyze_page(models, "p", image, Source(str(source), 0, 1), options=OPTS).page
    assert searchable_pdf.write_searchable_pdf([page], tmp_path, out) == 1
    with pdfium.PdfDocument(source) as original, pdfium.PdfDocument(out) as searchable:
        assert original[0].render().to_pil().tobytes() == searchable[0].render().to_pil().tobytes()
        text = searchable[0].get_textpage().get_text_bounded()
        assert BETTER.text in text


def test_skip_infeasible_confidence_gains():
    pixels, rows = _print([4] * 8)
    models, calls = _models(pixels, rows, primary=_read(OLD.text, 0.99))
    analyze_page(models, "page", Image.fromarray(pixels), options=OPTS)
    assert len(calls) == 1


def test_quads_do_not_break_equality_for_independent_detector_results():
    _, a = _print([4] * 8)
    _, b = _print([4] * 8)
    assert a == b
    b.boxes.pop()
    assert a != b
