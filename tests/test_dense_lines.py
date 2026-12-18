from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from waraqa.book import PageOptions
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.layout_detector import Region
from waraqa.ocr import Recognition

ROWS = [(20, y, 300, y + 50) for y in (50, 90, 130)]
PRIMARY = Recognition("هذا سطر", "رطس اذه", 0.45)
RETRY = Recognition("هذا سطر واضح", "حضاو رطس اذه", 0.92)


def _fixture(*, boxes=ROWS, original=PRIMARY, alternate=RETRY, regions=(), english=None):
    gray = np.full((240, 360), 255, dtype=np.uint8)
    gray[:, 20] = np.arange(240)
    crops = []

    def recognize(images, *, crop, split):
        crops.append(images)
        if len(crops) == 1:
            strong = Recognition("يقول الكاتب", "بتاكلا لوقي", 0.98)
            return [original if i == 1 else strong for i in range(len(boxes))]
        return [alternate] * len(images)

    models = Models(
        reader=SimpleNamespace(recognize=recognize),
        lines=SimpleNamespace(detect=lambda image: list(boxes)),
        layout=SimpleNamespace(detect=lambda image: list(regions)),
        couplets=SimpleNamespace(pairs=lambda *args: []),
        english=english,
    )
    return models, Image.fromarray(gray), crops


def _run(*, dense=True, **kwargs):
    models, image, crops = _fixture(**kwargs)
    page = analyze_page(models, "page", image, options=PageOptions(dense_lines=dense)).page
    return page, crops


def test_dense_reading_keeps_layout_and_only_sees_the_middle_strip():
    normal, original = _run(dense=False)
    result, attempts = _run()
    assert normal.lines[1].text == PRIMARY.text
    assert result.lines[1].text == RETRY.text and result.lines[1].visual == RETRY.visual
    normal.lines[1].text, normal.lines[1].visual = RETRY.text, RETRY.visual
    assert result.to_dict() == normal.to_dict()
    assert np.array_equal(original[0][1], attempts[0][1])
    [[strip]] = attempts[1:]
    assert strip.shape == (40, 280)
    assert np.array_equal(strip[:, 0], np.arange(95, 135))


@pytest.mark.parametrize(
    "boxes",
    [
        ROWS[:2],
        [*ROWS[:2], (305, 130, 600, 180)],
        [(0, 50, 160, 100), ROWS[1], (160, 130, 320, 180)],
        [ROWS[0], ROWS[1], (20, 169, 300, 219)],
        [*ROWS, ROWS[1]],
        [*ROWS, (3, 91, 355, 141)],
        [*ROWS, (145, 110, 165, 121)],
        [*ROWS, (25, 53, 293, 103)],
        [(20, y, 210, y + 50) for y in (50, 90, 130)],
        [(20, 57, 300, 107), ROWS[1], (20, 147, 300, 197)],
        [(20, 29, 300, 79), ROWS[1], (20, 151, 300, 201)],
        [(0, 50, 184, 100), ROWS[1], (136, 130, 320, 180)],
        [(20, 65, 300, 85), *ROWS[1:]],
    ],
)
def test_ambiguous_neighbors_and_column_edges_skip_extra_inference(boxes):
    result, attempts = _run(boxes=boxes)
    assert result.lines[1].text == PRIMARY.text
    assert len(attempts) == 1


@pytest.mark.parametrize("label", ["code", "picture", "formula", "table", "ornament"])
def test_protected_layout_regions(label):
    result, _ = _run(regions=[Region(label, (85, 108, 110, 132), 0.95)])
    assert result.lines[1].text == PRIMARY.text


@pytest.mark.parametrize(
    "text,confidence",
    [("ح", 0.1), ("(٣)", 0.35), ("كتاب ABC", 0.3), ("قال النبي ﷺ", 0.4), ("دار المعارف", 0.32), ("هذا سطر", 0.93)],
)
def test_ineligible_readings_skip_the_second_pass(text, confidence):
    result, attempts = _run(original=Recognition(text, text, confidence))
    assert result.lines[1].text == text
    assert len(attempts) == 1


@pytest.mark.parametrize(
    "original, text, confidence",
    [
        ("هذا سطر", "هذا سطر جديد", 0.68),
        ("كلمة نادرة مكتملة", "هذا سطر", 0.99),
        ("قول المؤلف (٣)", "قول المؤلف كامل", 0.98),
        ("قول المؤلف ٣", "قول المؤلف ٤", 0.98),
        ("قول المؤلف", "قول المؤلف ٩", 0.97),
        ("هذا سطر", "هذا سطر D", 0.99),
        ("هذا سطر", "هذا سطر جديد", 0.705),
        ("قال", "كلام", 0.99),
    ],
)
def test_confidence_alone_cannot_replace_reading(original, text, confidence):
    result, _ = _run(original=Recognition(original, "قديم", 0.61), alternate=Recognition(text, "بديل", confidence))
    assert result.lines[1].text == original and result.lines[1].visual == "قديم"


def test_english_fallback_decides_on_the_primary_crop():
    seen = []

    def read(crop):
        seen.append(crop)
        return "The English line", 0.86

    result, attempts = _run(english=SimpleNamespace(read=read))
    assert len(attempts) == 1 and np.array_equal(seen[0], attempts[0][1])
    assert result.lines[1].reader == "english"
    assert result.lines[1].text == "The English line"


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("dense", [False, True])
def test_cli_exports_the_selected_reading(monkeypatch, tmp_path, workers, dense):
    import concurrent.futures
    import importlib

    from waraqa import cli

    conversion = importlib.import_module("waraqa.book.convert")
    models, image, _ = _fixture()
    src, out = tmp_path / "page.png", tmp_path / "out"
    image.save(src)
    monkeypatch.setattr(conversion, "resolve_model_paths", lambda **kwargs: object())
    monkeypatch.setattr(conversion, "load_models_from_paths", lambda *args, **kwargs: models)
    monkeypatch.setattr(conversion, "_WORKER_MODELS", models)
    monkeypatch.setattr(conversion, "_worker_init", lambda paths: None)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    flags = ["--dense-lines"] if dense else []
    assert cli.main([str(src), "--page", "--workers", str(workers), "-o", str(out), *flags]) == 0
    (page,) = conversion.load_pages(out)
    assert page.lines[1].text == (RETRY if dense else PRIMARY).text


@pytest.mark.parametrize("protection", ["footnote", "entry", "reordered"])
def test_does_not_replace_a_protected_or_reassigned_line(protection):
    from waraqa.book.dense import retry_dense_lines
    from waraqa.book.roles import Role

    page, _ = _run(dense=False)
    if protection == "footnote":
        page.lines[1].role = Role.FOOTNOTE
    elif protection == "entry":
        page.entries = [(1, 2)]
    else:
        page.lines[1].box = (20, 91, 300, 141)
    reader = SimpleNamespace(recognize=lambda *a, **k: [RETRY])
    strong = Recognition("يقول الكاتب", "بتاكلا لوقي", 0.98)
    retry_dense_lines(
        page, reader, np.full((240, 360), 255, dtype=np.uint8), ROWS, [strong, PRIMARY, strong], [], set()
    )
    assert page.lines[1].text == PRIMARY.text


@pytest.mark.parametrize(("before", "after"), [("١٢٫٥٠٠", "١٢٬٥٠٠"), ("-٣", "٣"), ("٣٪", "٣")])
def test_readings_with_numeric_values_keep_signs_and_separators(before, after):
    primary = Recognition(f"ورد في الحساب {before}", "قديم", 0.44)
    retry = Recognition(f"ورد في الحساب {after}", "جديد", 0.96)
    result, _ = _run(original=primary, alternate=retry)
    assert result.lines[1].text == primary.text


@pytest.mark.parametrize("pattern", ["٢٤٣٨ - {}", "{}(١)", "{} [ر: 1424]", "{} (۳)"])
def test_numbered_prose_can_improve_without_changing_the_reference(pattern):
    old = pattern.format("حدثنا محمد بن بشار")
    new = pattern.format("حَدَّثَنَا محمد بن بشار عن يحيى")
    original = Recognition(old, old[::-1], 0.4)
    alternate = Recognition(new, new[::-1], 0.98)
    page, calls = _run(original=original, alternate=alternate)
    assert len(calls) == 2
    assert (page.lines[1].text, page.lines[1].visual) == (new, new[::-1])


@pytest.mark.parametrize(
    "text",
    ["قال لنا (١)", "باب المسألة ١٢٣٤٥", "أبجد هوزطي ١٢٣", "حدثنا محمد بن بشار ²", "دار المعارف ٤", "ورد في كتابه ٤ A"],
)
def test_numbers_need_substantial_arabic_prose(text):
    _, calls = _run(original=Recognition(text, text, 0.3))
    assert len(calls) == 1


@pytest.mark.parametrize("marker", ["", "١", "(١٢)", "(٢١)", "(٢) (١)", "(1) (2)", "[١] [٢]"])
@pytest.mark.parametrize("visual", [False, True])
def test_a_retry_cannot_rewrite_a_number_in_either_order(marker, visual):
    old = "حدثنا محمد بن بشار (١) (٢)"
    changed = "حدثنا محمد بن بشار عن يحيى " + marker
    new = Recognition(old, changed, 0.98) if visual else Recognition(changed, old, 0.98)
    page, calls = _run(original=Recognition(old, old, 0.4), alternate=new)
    assert len(calls) == 2
    assert page.lines[1].text == page.lines[1].visual == old


def test_midpoint_does_not_extend_into_formula():
    boxes = [(20, 27, 300, 77), ROWS[1], (20, 140, 300, 190)]
    page, attempts = _run(boxes=boxes, regions=[Region("formula", (60, 84, 280, 89), 0.98)])
    assert page.lines[1].text == PRIMARY.text and len(attempts) == 1


def test_retry_cannot_turn_a_column_edge_into_a_repeated_header():
    from waraqa.book.book_rules import fix_book

    boxes = [(20, 50, 230, 100), (20, 80, 230, 130), (20, 122, 230, 172)]
    different = Recognition("حرف صعب", "بعص فرح", 0.44)
    pages = [_run(boxes=boxes, original=primary)[0] for primary in (RETRY, different, RETRY)]
    fix_book(pages)
    assert [page.lines[1].text for page in pages] == [RETRY.text, different.text, RETRY.text]
    assert all(page.lines[1].role == "body" for page in pages)


def test_low_confidence_alternative_with_large_gain_is_still_uncertain():
    result, attempts = _run(alternate=Recognition("هذا سطر جديد", "بديل", 0.65))
    assert len(attempts) == 2 and result.lines[1].text == PRIMARY.text


def test_table_mark_appended_after_primary_reads_stays_intact():
    from waraqa.book import Line, Role
    from waraqa.book.dense import retry_dense_lines

    page, _ = _run(dense=False)
    mark = Line((335, 170, 350, 190), "-", "-", Role.TABLE)
    page.lines.append(mark)
    strong = Recognition("يقول الكاتب", "بتاكلا لوقي", 0.98)
    reader = SimpleNamespace(recognize=lambda *a, **k: [RETRY])
    retry_dense_lines(
        page, reader, np.full((240, 360), 255, dtype=np.uint8), [*ROWS, mark.box], [strong, PRIMARY, strong], [], set()
    )
    assert page.lines[1].text == RETRY.text
    assert page.lines[-1].text == "-" and page.lines[-1].role == Role.TABLE


def test_book_rules_use_corrected_interior_text_when_identifying_headers():
    from waraqa.book.book_rules import fix_book

    boxes = [(20, y, 230, y + 50) for y in (50, 90, 130)]

    def book(dense):
        pages = []
        for i, words in enumerate(["يقول الكاتب", "كلام جديد آخر", "في هذا الباب"]):
            original = Recognition(words, words[::-1], 0.45 if i == 0 else 0.98)
            page, _ = _run(dense=dense, boxes=boxes, original=original)
            page.lines[-1].text = ["في فضل العلم", "في زمن قريب", "كلمات أخيرة"][i]
            pages.append(page)
        fix_book(pages)
        return pages

    assert all(page.lines[0].role == "body" for page in book(False))
    assert all(page.lines[0].role == "header" for page in book(True))


def test_dense_crops_use_the_scaled_frame_before_export():
    models, image, crops = _fixture()
    result = analyze_page(
        models, "scan", image.resize((720, 480)), options=PageOptions(dense_lines=True, max_image_side=360)
    )
    assert crops[-1][0].shape == (40, 280)
    assert result.page.lines[1].text == RETRY.text and result.page.lines[1].box == (40, 180, 600, 280)
