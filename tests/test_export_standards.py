"""Regression tests for DOCX footnotes (#12), EPUB 3.3 / DAISY Ace (#28), and PDF/UA metadata (#29)."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from pikepdf import Name

from waraqa.bidi import visual_label
from waraqa.book.epub import write_epub
from waraqa.book.export import blocks, docx_bytes
from waraqa.book.page import Line, Page, Source
from waraqa.book.render import BookRenderer
from waraqa.book.roles import Role
from waraqa.book.searchable_pdf import write_searchable_pdf
from waraqa.book.toc import table_of_contents

W_MAIN = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def test_docx_exports_native_word_footnotes_and_preserves_marginalia() -> None:
    chunk_p1 = (
        "<p>المتن الأول من الكتاب.</p>"
        '<aside class="margin">طرّة جانبية.</aside>'
        '<aside class="fn">(١) حاشية أولى في أسفل الصفحة.</aside>'
        '<aside class="fn">(٢) حاشية ثانية مع Latin ref.</aside>'
        "<p>المتن الثاني بعد الحاشية.</p>"
    )
    chunk_p2 = '<aside class="fn">(١) حاشية يتيمة في أعلى الصفحة الثانية.</aside><p>فقرة الصفحة الثانية.</p>'
    items = blocks([chunk_p1, chunk_p2], page_breaks=True, page_numbers=[10, 11])
    data = docx_bytes(items, {}, "كتاب تجريبي", ".")

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        assert "word/footnotes.xml" in names
        content_types = z.read("[Content_Types].xml").decode("utf-8")
        rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
        doc_xml = z.read("word/document.xml").decode("utf-8")
        fn_xml = z.read("word/footnotes.xml").decode("utf-8")
        styles_xml = z.read("word/styles.xml").decode("utf-8")

    assert 'PartName="/word/footnotes.xml"' in content_types
    assert 'Target="footnotes.xml"' in rels

    ET.fromstring(content_types)
    ET.fromstring(rels)
    doc_root = ET.fromstring(doc_xml)
    fn_root = ET.fromstring(fn_xml)
    ET.fromstring(styles_xml)

    # Footnotes must live in word/footnotes.xml, not inline as body paragraphs.
    assert "حاشية أولى في أسفل الصفحة." not in doc_xml
    assert "حاشية أولى في أسفل الصفحة." in fn_xml
    assert "حاشية ثانية مع" in fn_xml
    assert "حاشية يتيمة في أعلى الصفحة الثانية." in fn_xml

    # Marginalia remains a styled Marginalia paragraph in the document body.
    assert "طرّة جانبية." in doc_xml
    assert '<w:pStyle w:val="Marginalia"/>' in doc_xml

    ref_ids = [el.attrib[f"{W_MAIN}id"] for el in doc_root.iter(f"{W_MAIN}footnoteReference")]
    assert ref_ids == ["1", "2", "3"]

    fn_entries = [el for el in fn_root.findall(f"{W_MAIN}footnote") if f"{W_MAIN}type" not in el.attrib]
    assert [el.attrib[f"{W_MAIN}id"] for el in fn_entries] == ["1", "2", "3"]

    # Page-2 orphan footnote (#3) must appear AFTER the page break, not attached back onto page 1.
    assert doc_xml.index('<w:br w:type="page"/>') < doc_xml.index('w:footnoteReference w:id="3"')


def test_epub_passes_epub33_css_direction_and_daisy_ace_semantics(tmp_path: Path) -> None:
    p1 = Page(
        "p0001",
        800,
        1200,
        [
            Line((120, 80, 680, 120), "كتاب الإيمان", "كتاب الإيمان", Role.HEADING, start=True),
            Line((100, 150, 700, 190), "نص المتن العربي الأول.", "نص المتن العربي الأول.", Role.BODY, start=True),
            Line((120, 230, 680, 270), "فصل في الإخلاص", "فصل في الإخلاص", Role.HEADING, start=True),
            Line((100, 310, 500, 350), "print('salaam')", "print('salaam')", Role.CODE, start=True),
            Line((10, 240, 85, 280), "حاشية يمنى أولى", "حاشية يمنى أولى", Role.MARGINALIA, start=True),
            Line((10, 310, 85, 350), "حاشية يمنى ثانية", "حاشية يمنى ثانية", Role.MARGINALIA, start=True),
            Line((100, 1050, 700, 1090), "(١) أخرجه البخاري.", "(١) أخرجه البخاري.", Role.FOOTNOTE, start=True),
            Line((100, 1100, 700, 1140), "(٢) أخرجه مسلم.", "(٢) أخرجه مسلم.", Role.FOOTNOTE, start=True),
        ],
        [0, 1, 2, 3, 4, 5, 6, 7],
        [],
        [],
    )
    renderer = BookRenderer()
    chunks = renderer.render([p1])
    toc = table_of_contents(renderer.headings, len(chunks))
    epub_path = tmp_path / "book.epub"
    write_epub(epub_path, "رياض الصالحين", chunks, toc, {"fig.png": b"\x89PNG\r\n\x1a\n"})

    with zipfile.ZipFile(epub_path) as z:
        css = z.read("OEBPS/style.css").decode("utf-8")
        opf = z.read("OEBPS/content.opf").decode("utf-8")
        nav = z.read("OEBPS/nav.xhtml").decode("utf-8")
        xhtml = z.read("OEBPS/p0000.xhtml").decode("utf-8")

    # 1. EPUBCheck CSS-001: zero `direction` or `unicode-bidi` properties in OEBPS/style.css.
    assert re.search(r"\b(?:direction|unicode-bidi)\s*:", css) is None

    # 2. Well-formed XML across OPF, nav, and page XHTML.
    ET.fromstring(opf)
    ET.fromstring(nav)
    ET.fromstring(xhtml)

    # 3. OPF package xml:lang + EPUB Accessibility 1.1 schema:* metadata.
    assert 'xml:lang="ar"' in opf
    assert "<dc:language>ar</dc:language>" in opf
    assert 'page-progression-direction="rtl"' in opf
    assert 'property="schema:accessMode">textual<' in opf
    assert 'property="schema:accessMode">visual<' in opf
    assert 'property="schema:accessibilityFeature">tableOfContents<' in opf
    assert 'property="schema:accessibilityHazard">none<' in opf
    assert 'property="schema:accessibilitySummary">' in opf

    # 4. nav.xhtml matching DPUB-ARIA role + heading.
    assert 'epub:type="toc" role="doc-toc"' in nav

    # 5. Page XHTML: LTR code dir, doc-footnote roles, unique margin labels, and h1 -> h2 hierarchy.
    assert '<pre dir="ltr">' in xhtml
    assert xhtml.count('epub:type="footnote" role="doc-footnote"') == 2
    assert 'aria-label="حاشية 1"' in xhtml and 'aria-label="حاشية 2"' in xhtml
    assert '<h1 id="h0">كتاب الإيمان</h1>' in xhtml
    assert '<h2 id="h1">فصل في الإخلاص</h2>' in xhtml


def test_searchable_pdf_populates_lang_title_outlines_and_explicit_fgl_bfchar(tmp_path: Path) -> None:
    src_pdf = tmp_path / "riyadh_scan.pdf"
    with pikepdf.Pdf.new() as doc:
        p0 = doc.add_blank_page(page_size=(500, 700))
        p0.contents_add(b"0.85 g 40 80 420 560 re f\n")
        p1 = doc.add_blank_page(page_size=(500, 700))
        p1.contents_add(b"0.85 g 40 80 420 560 re f\n")
        doc.save(src_pdf)

    h1 = "كتاب المقدمات"
    b1 = "حديث إنما الأعمال بالنيات 123"
    h2 = "فصل في الشفاعة"
    b2 = "حديث الشفاعة العظمى ABC"
    pages = [
        Page(
            "p0001",
            500,
            700,
            [
                Line((80, 90, 420, 125), h1, visual_label(h1), Role.HEADING),
                Line((60, 180, 440, 215), b1, visual_label(b1), Role.BODY),
            ],
            [0, 1],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
        ),
        Page(
            "p0002",
            500,
            700,
            [
                Line((80, 95, 420, 130), h2, visual_label(h2), Role.HEADING),
                Line((60, 185, 440, 220), b2, visual_label(b2), Role.BODY),
            ],
            [0, 1],
            [],
            [],
            source=Source(str(src_pdf), 1, 1.0, has_text=False, scan=True),
        ),
    ]

    out_pdf = tmp_path / "searchable.pdf"
    assert write_searchable_pdf(pages, tmp_path, out_pdf, title="رياض الصالحين") == 2

    with pikepdf.open(out_pdf) as pdf:
        assert str(pdf.Root.get(Name("/Lang"))) == "ar"
        assert bool(pdf.Root[Name("/ViewerPreferences")][Name("/DisplayDocTitle")]) is True
        assert Name("/Metadata") in pdf.Root
        assert str(pdf.docinfo[Name.Title]) == "رياض الصالحين"

        with pdf.open_outline() as outline:
            assert len(outline.root) == 1
            top = outline.root[0]
            assert top.title == "كتاب المقدمات"
            assert len(top.children) == 1
            assert top.children[0].title == "فصل في الشفاعة"

        # Mixed Arabic+Latin/digits lines use /FGL; ToUnicode must use explicit bfchar, not 0000..FFFF.
        checked_fgl = 0
        for p in pdf.pages:
            fonts = p.Resources.get(Name.Font, {})
            for fobj in fonts.values():
                if str(fobj.get(Name.BaseFont)) == "/GlyphLessFont":
                    checked_fgl += 1
                    cmap = fobj[Name.ToUnicode].read_bytes().decode("latin1")
                    assert "<0000> <FFFF> <0000>" not in cmap
                    assert "beginbfchar" in cmap
        assert checked_fgl == 2

    doc = pdfium.PdfDocument(out_pdf)
    try:
        t0 = doc[0].get_textpage().get_text_bounded()
        t1 = doc[1].get_textpage().get_text_bounded()
        assert "123" in t0 and "الأعمال" in t0
        assert "ABC" in t1 and "الشفاعة" in t1
    finally:
        doc.close()
