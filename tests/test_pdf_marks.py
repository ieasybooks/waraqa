"""Reader regressions for Arabic OCR in the invisible PDF layer."""

import re
import shutil
import struct
import subprocess
from dataclasses import replace
from itertools import product
from unicodedata import category, normalize

import pikepdf
import pypdfium2 as pdfium
import pytest

from waraqa.bidi import visual_label
from waraqa.book import Line, Page, searchable_pdf
from waraqa.book.page import Source

QUOTE = "شَاةً والداً، فَأَنْتَجَ هذَانِ وَوَلَّدَ هَذَا، فَكانَ لِهذَا وَادٍ مِنَ الإِبلِ"
CITATION = "[النِسَاء: ٨٥]"


def _page(tmp_path, *texts, native=False, pdf_rotation=0, rotation=0, pitch=7):
    src = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as doc:
        page = doc.add_blank_page(page_size=(760, 760))
        page.CropBox = pikepdf.Array([10, 15, 740, 745])
        page.Rotate = pdf_rotation
        page.contents_add(b"0.5 g 30 420 400 70 re f\n")
        if native:
            page.Resources.Font = pikepdf.Dictionary(
                FVW=pikepdf.Dictionary(
                    Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica
                )
            )
            page.contents_add(b"BT /FVW 14 Tf 50 680 Td (Visible) Tj ET\n")
        doc.save(src)
    lines = []
    for i, text in enumerate(texts):
        y = 110 + 50 * i
        lines.append(Line((40, y, 40 + round(pitch * len(text)), y + 40), text, visual_label(text)))
    return Page("p1", 730, 730, lines, [], [], [], source=Source(str(src), 0, 1), rotation=rotation)


def _export(tmp_path, page, name="out.pdf"):
    out = tmp_path / name
    assert searchable_pdf.write_searchable_pdf([page], tmp_path, out) == 1
    return out


def _read(path):
    with pdfium.PdfDocument(path) as doc:
        page = doc[0]
        return page.get_textpage().get_text_bounded(), page.render().to_pil().tobytes()


def _copied_lines(text):
    # A final mark may have a single space as its anchor.
    return [
        line[:-1] if line.endswith(" ") and len(line) > 1 and category(line[-2]) == "Mn" else line
        for line in text.splitlines()
    ]


def _glyphs(path):
    """Read the Unicode mapping of each displayed glyph in content-stream order."""
    with pikepdf.open(path) as pdf:
        page = pdf.pages[0]
        (font,) = page.Resources.Font.values()
        cmap = font.ToUnicode.read_bytes().decode()
        mapping = {
            int(cid, 16): bytes.fromhex(value).decode("utf-16-be")
            for cid, value in re.findall(r"^<([0-9A-F]{4})> <([0-9A-F]+)>$", cmap, re.M)
            if cid != "0000"
        }
        glyphs = []
        for operands, operator in pikepdf.parse_content_stream(page):
            if str(operator) == "TJ":
                for token in operands[0]:
                    if isinstance(token, pikepdf.String):
                        glyphs.extend(mapping[cid] for (cid,) in struct.iter_unpack(">H", bytes(token)))
        return glyphs


@pytest.mark.parametrize(
    "text",
    [
        "قَالَ عَبْدُ اللهِ الْفَاكِهِيُّ.",
        "هَذَا - بَابٌ.",
        "ثُمَّ فِي الْبَيْتِ.",
        "ثُمَّ  فِي الْبَيْتِ.",
    ],
)
def test_word_boundaries_survive_both_glyph_and_character_reversal(tmp_path, text):
    glyphs = _glyphs(_export(tmp_path, _page(tmp_path, text)))
    assert "".join(glyphs)[::-1] == text
    assert "".join(reversed(glyphs)) == text


@pytest.mark.parametrize("trailing", ["", " "])
def test_only_the_line_end_can_share_one_space_with_marks(tmp_path, trailing):
    text = "قَالَ عَبْدُ اللهِ الْفَاكِهِيُّ"
    glyphs = _glyphs(_export(tmp_path, _page(tmp_path, text + trailing)))
    assert glyphs[0] == " " + text[-2:][::-1]
    assert all(len(g) == 1 for g in glyphs[1:])
    assert "".join(glyphs)[::-1] == text + " "


def test_heading_and_marked_hyphen_keep_all_characters(tmp_path):
    text = "٢- بَابُ الصَّلَاةِ َ- تَمْهِيد."
    glyphs = _glyphs(_export(tmp_path, _page(tmp_path, text)))
    assert "".join(glyphs) == visual_label(text)


def test_glyph_reversal_keeps_a_final_mark_before_a_spaced_hyphen(tmp_path):
    text = "كِتَابٌ - بَابٌ."
    glyphs = _glyphs(_export(tmp_path, _page(tmp_path, text)))
    assert "".join(glyphs)[::-1] == text
    assert "".join(reversed(glyphs)).split()[0] == "كِتَابٌ"


@pytest.mark.skipif(not shutil.which("pdftotext"), reason="Poppler is unavailable")
def test_poppler_keeps_word_breaks_on_compressed_lines(tmp_path):
    text = "قَالَ عَبْدُ"
    out = _export(tmp_path, _page(tmp_path, "مقدمة", text, pitch=1))
    assert text in subprocess.check_output(["pdftotext", str(out), "-"]).decode()


def test_mupdf_quote_and_final_marks_stay_on_their_own_lines(tmp_path):
    mu = pytest.importorskip("pymupdf")
    texts = ["الكلام الطيب", QUOTE, "ثُمَّ انْطَلِقْ", "قَالَ رَسُولُ الله - عَلَيهِ السَّلَامُ", "سَلَامٌ عَلَيْكُمْ"]
    page = _page(tmp_path, *texts)
    with mu.open(_export(tmp_path, page)) as doc:
        p = doc[0]
        assert _copied_lines(p.get_text()) == texts
        hits = p.search_for(QUOTE)
        x, y, end, bottom = page.lines[1].box
        assert hits and all(x <= r.x0 <= r.x1 <= end + 0.1 and y <= r.y0 <= r.y1 <= bottom for r in hits)
        covered = 0
        right = x
        for r in sorted(hits, key=lambda rect: rect.x0):
            covered += max(0, r.x1 - max(r.x0, right))
            right = max(right, r.x1)
        assert covered > 0.95 * (end - x)
        final = p.search_for("انْطَلِقْ")
        neighbor = p.search_for("ثُمَّ")
        x, y, _, bottom = page.lines[2].box
        assert final and neighbor
        boundary = min(r.x0 for r in neighbor)
        assert all(x <= r.x0 <= r.x1 < boundary and y <= r.y0 <= r.y1 <= bottom for r in final)


@pytest.mark.parametrize("native", [False, True])
def test_marked_text_survives_reexport_without_duplicate_or_visible_ink(tmp_path, native):
    texts = ["نَصٌّ عَرَبِيٌّ قَصِيرٌ", CITATION, "قَالَ ١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٠"]
    page = _page(tmp_path, *texts, native=native)
    source = _read(page.source.pdf)
    first = _export(tmp_path, page)
    second = _export(tmp_path, replace(page, source=Source(str(first), 0, 1)), "second.pdf")
    for path in [first, second]:
        text, image = _read(path)
        assert image == source[1]
        assert [normalize("NFC", s) for s in _copied_lines(text)] == [
            *source[0].splitlines(),
            *(normalize("NFC", t) for t in texts),
        ]
        with pikepdf.open(path) as doc:
            fonts = doc.pages[0].Resources.Font
            assert "/FGL" not in fonts
            if native:
                assert fonts.FVW.BaseFont == pikepdf.Name.Helvetica
            assert not doc.pages[0].Resources.get("/XObject")


@pytest.mark.parametrize("pdf_rotation,rotation", list(product((0, 90, 180, 270), (0, 90, 270)))[1:])
def test_rotated_marks_keep_the_fixed_width_font(tmp_path, pdf_rotation, rotation):
    page = _page(tmp_path, "قَالَ اللهُ تَعَالَى", "ثُمَّ انْطَلِقْ", pdf_rotation=pdf_rotation, rotation=rotation, pitch=4)
    out = _export(tmp_path, page)
    assert _read(out)[1] == _read(page.source.pdf)[1]
    with pikepdf.open(out) as doc:
        assert set(doc.pages[0].Resources.Font.keys()) == {"/FGL"}


@pytest.mark.parametrize(
    "text",
    [
        "كتاب ١٢٣",
        "بَابٌ test 42",
        "2024-10-15 قَالَ",
        "قَالَ ۱۲٫۳۴ عَامًا",
        "بَابٌ\u200f كِتَابٌ",
        "قَالَ 😀",
        "َِّْ",
        "ܒܲܝܬܵܐ",
        "تِلْمِيذٌ -  عَامًا",
        "تِلْمِيذٌ  - عَامًا",
        "جَمِيلٌ          جِدًّا",
        "ك" + "َ" * 8 + "تاب",
    ],
)
def test_plain_and_unsupported_lines_keep_their_visual_text(tmp_path, text):
    page = _page(tmp_path, text)
    with pikepdf.open(_export(tmp_path, page)) as pdf:
        stream = pdf.pages[0].Contents[-1].read_bytes()
        assert visual_label(text).encode("utf-16-be").hex().upper().encode() in stream
        assert set(pdf.pages[0].Resources.Font.keys()) == {"/FGL"}


def test_half_em_mark_overlap_falls_back_to_fixed_width_font(tmp_path):
    text = "كِتَابٌ وَمُجَلَّدٌ ١٢٣٤٥٦"
    for pitch, expected in [(7, "/FVW"), (12, "/FGL")]:
        page = _page(tmp_path, text, pitch=pitch)
        with pikepdf.open(_export(tmp_path, page, f"width-{pitch}.pdf")) as doc:
            assert expected in doc.pages[0].Resources.Font


@pytest.mark.parametrize("text", ["ثُمَّ باب", "ثُمَّ - باب"])
def test_wide_word_boundaries_keep_mark_rewinds_below_half_an_em(tmp_path, text):
    out = _export(tmp_path, _page(tmp_path, "مقدمة", text, pitch=17))
    with pikepdf.open(out) as pdf:
        horizontal = matrix_x = 1
        rewinds = []
        for operands, operator in pikepdf.parse_content_stream(pdf.pages[0]):
            if str(operator) == "Tz":
                horizontal = float(operands[0]) / 100
            elif str(operator) == "Tm":
                matrix_x = float(operands[0])
            elif str(operator) == "TJ":
                for token in operands[0]:
                    if not isinstance(token, pikepdf.String):
                        rewinds.append(float(token) * horizontal * matrix_x / 1000)
        assert rewinds and all(0 < r < 0.5 for r in rewinds)


def test_mupdf_finds_a_wide_word_with_stacked_final_marks(tmp_path):
    mu = pytest.importorskip("pymupdf")
    text = "ثُمَّ باب"
    with mu.open(_export(tmp_path, _page(tmp_path, "مقدمة", text, pitch=17))) as doc:
        assert doc[0].search_for(text)


def test_pdfium_selects_each_digit_once_inside_marked_line(tmp_path):
    digits = "١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩٠"
    page = _page(tmp_path, f"قَالَ {digits} ثُمَّ")
    with pdfium.PdfDocument(_export(tmp_path, page)) as doc:
        text = doc[0].get_textpage()
        matches = text.search(digits)
        start, length = matches.get_next()
        assert length == len(digits)
        assert matches.get_next() is None
        boxes = [text.get_charbox(i) for i in range(start, start + length)]
        assert all(x1 - x0 > 4 for x0, _, x1, _ in boxes)
        assert all(a[2] <= b[0] + 0.1 for a, b in zip(boxes, boxes[1:]))


def test_mupdf_keeps_quranic_marks_and_spaced_hyphen_in_reading_order(tmp_path):
    mu = pytest.importorskip("pymupdf")
    texts = [
        "مقدمة",
        "٢- بَابُ الصَّلَاةِ",
        "سَبِيلِ ٱللَّهِ - لَهُ عِلْمٌ",
        "وَزِدْنِي عِلْمًاۖ",
        "كَلِمَةٌ - أُخْرَى",
        "قَالَ - - عَبْدُ",
        "٢- - بَابُ الصَّلَاةِ",
    ]
    with mu.open(_export(tmp_path, _page(tmp_path, *texts))) as pdf:
        assert _copied_lines(pdf[0].get_text()) == texts


def test_mupdf_can_drag_across_word_and_final_mark_without_selecting_hyphen(tmp_path):
    mu = pytest.importorskip("pymupdf")
    word = "كِتَابٌ"
    page = _page(tmp_path, "مقدمة", f"{word} - بَابٌ")
    with mu.open(_export(tmp_path, page)) as doc:
        p = doc[0]
        hits = p.search_for(word)
        text = p.get_textpage()
        y = (hits[0].y0 + hits[0].y1) / 2
        start = mu.mupdf.FzPoint(max(r.x1 for r in hits) + 0.01, y)
        left = min(r.x0 for r in hits)
        hyphen = p.search_for("-")[0].x0
        # A search hit alone cannot tell whether dragging skips directly
        # from the last letter to the mark and the following hyphen.
        assert any(
            mu.mupdf.fz_copy_selection(text.this, start, mu.mupdf.FzPoint(x, y), 0).strip() == word
            for x in (left, (left + hyphen) / 2, hyphen)
        )


def test_pdfium_keeps_first_letter_on_sparse_page(tmp_path):
    page = _page(tmp_path, "مقدمة", "قَالَ", pitch=5)
    with pdfium.PdfDocument(_export(tmp_path, page)) as doc:
        text = doc[0].get_textpage()
        assert _copied_lines(text.get_text_bounded()) == ["مقدمة", "قَالَ"]
        assert text.search("قَالَ").get_next() is not None


def test_pdfium_selection_excludes_following_spaced_hyphen(tmp_path):
    page = _page(tmp_path, "مقدمة", "كِتَابٌ - بَابٌ")
    with pdfium.PdfDocument(_export(tmp_path, page)) as doc:
        text = doc[0].get_textpage()
        start, count = text.search("كِتَابٌ").get_next()
        rects = [text.get_rect(i) for i in range(text.count_rects(start, count))]
        left, bottom, right, top = zip(*rects)
        assert text.get_text_bounded(min(left), min(bottom), max(right), max(top)).strip() == "كِتَابٌ"


def test_pdfium_preserves_short_marked_cells_across_columns(tmp_path):
    rows = [
        ["الاسْمُ", "العُمْرُ", "البَلَدُ"],
        ["مُحَمَّدٌ", "٣٠", "مَكَّةُ"],
        ["عَلِيٌّ", "٢٥", "المَدِينَةُ"],
    ]
    lines = []
    for row, cells in enumerate(rows):
        y = 60 + 45 * row
        for right, word in zip((700, 480, 260), cells, strict=True):
            lines.append(Line((right - 7 * len(word), y, right, y + 40), word, visual_label(word)))
    page = replace(_page(tmp_path), lines=lines)
    with pdfium.PdfDocument(_export(tmp_path, page)) as doc:
        text = doc[0].get_textpage().get_text_bounded()
        assert _copied_lines(normalize("NFC", text)) == [normalize("NFC", " ".join(row)) for row in rows]
