"""Tests for Arabic book pipeline: classical turath roles, reading order, exports, TOC, rhyme, and rules."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np

from waraqa.book import rules
from waraqa.book.book_rules import fix_book
from waraqa.book.convert import build_outputs
from waraqa.book.couplets import N_FEATURES, N_PAIRWISE
from waraqa.book.couplets import features as couplet_features
from waraqa.book.export import blocks, docx_bytes, heading_levels, markdown
from waraqa.book.footnotes import apply_separator_rule
from waraqa.book.layout_detector import Region
from waraqa.book.page import Asset, Line, Page
from waraqa.book.render import BookRenderer
from waraqa.book.roles import Role
from waraqa.book.toc import table_of_contents


def _sample_turath_page(name: str = "p0001") -> Page:
    # Vertical layout: Header -> Matn -> Sharh -> Marginalia (left column) -> Footnote -> Page number
    boxes = [
        (350, 30, 650, 55),  # 0: running header
        (280, 100, 920, 140),  # 1: matn line 1
        (280, 150, 920, 190),  # 2: matn line 2
        (280, 240, 920, 275),  # 3: sharh heading
        (280, 300, 920, 335),  # 4: sharh line 1
        (280, 345, 920, 380),  # 5: sharh line 2
        (50, 120, 240, 150),  # 6: marginalia line 1
        (50, 160, 240, 190),  # 7: marginalia line 2
        (280, 820, 920, 845),  # 8: footnote 1
        (480, 930, 520, 955),  # 9: page number
    ]
    texts = [
        "شرح ابن عقيل على ألفية ابن مالك",
        "قَالَ الْمُصَنِّفُ ؒ: وَأَقْسَامُ الْكَلَامِ ثَلَاثَةٌ.",
        "اسْمٌ وَفِعْلٌ وَحَرْفٌ جَاءَ لِمَعْنًى.",
        "باب الكلام وما يتألف منه",
        "قوله: وأقسام الكلام ثلاثة أي الكلمات التي يتألف منها الكلام.",
        "وقد أشار ابن مالك إلى ذلك في ألفيته المشهورة.",
        "قوله: بالاستقراء التام أي تتبع كلام العرب.",
        "انظر حاشية الصبان ج١ ص٤٢.",
        "(١) أخرجه البخاري في صحيحه رقم ١.",
        "١٢",
    ]
    hints = {
        0: Role.HEADER,
        1: Role.MATN,
        2: Role.MATN,
        3: Role.HEADING,
        4: Role.SHARH,
        5: Role.SHARH,
        6: Role.MARGINALIA,
        7: Role.MARGINALIA,
        8: Role.FOOTNOTE,
        9: Role.PAGE_NUMBER,
    }
    lay = rules.layout(boxes, texts, width=1000, height=1000, hints=hints)
    lines = [
        Line(
            box=b,
            text=t,
            visual=t[::-1],
            role=lay.roles[i],
            start=i in lay.starts,
        )
        for i, (b, t) in enumerate(zip(boxes, texts))
    ]
    return Page(name=name, width=1000, height=1000, lines=lines, order=lay.order, pairs=[], assets=[])


def test_turath_reading_order_matn_before_sharh_before_marginalia_and_footnotes():
    page = _sample_turath_page()
    ordered_roles = [page.lines[i].role for i in page.order]
    assert ordered_roles == [
        Role.HEADER,
        Role.MATN,
        Role.MATN,
        Role.HEADING,
        Role.SHARH,
        Role.SHARH,
        Role.MARGINALIA,
        Role.MARGINALIA,
        Role.FOOTNOTE,
        Role.PAGE_NUMBER,
    ]
    # JSON round-trip preserves new turath roles
    restored = Page.from_dict(page.to_dict())
    assert [ln.role for ln in restored.lines] == [ln.role for ln in page.lines]


def test_turath_render_and_all_exports(tmp_path: Path):
    page = _sample_turath_page()
    # Add a small table with merged cell to verify Arabic table export too
    page.assets.append(
        Asset(
            label="table",
            box=(280, 420, 920, 560),
            file="p0001_00_table.png",
            score=0.95,
            cells=[["العنوان الكامل"], ["المؤلف", "الكتاب"]],
            spans=[[[1, 2]], [[1, 1], [1, 1]]],
        )
    )
    (tmp_path / "assets").mkdir()
    res = build_outputs([page], tmp_path, title="شرح تجريبي")

    html = res.html.read_text(encoding="utf-8")
    assert 'lang="ar" dir="rtl"' in html
    assert '<blockquote class="matn">' in html
    assert '<p class="sharh">' in html
    assert '<aside class="margin">' in html
    assert '<aside class="fn">' in html
    assert 'colspan="2"' in html

    md = res.markdown.read_text(encoding="utf-8")
    assert "> **[متن]**" in md
    assert "> **[حاشية]**" in md
    assert "(١) أخرجه البخاري" in md

    # Verify EPUB structure & Arabic metadata
    with zipfile.ZipFile(res.epub) as z:
        opf = z.read("OEBPS/content.opf").decode("utf-8")
        assert "<dc:language>ar</dc:language>" in opf
        assert 'page-progression-direction="rtl"' in opf
        xhtml = z.read("OEBPS/p0000.xhtml").decode("utf-8")
        assert 'xml:lang="ar" dir="rtl"' in xhtml
        assert '<blockquote class="matn">' in xhtml

    # Verify DOCX XML validity & Arabic/turath styles
    with zipfile.ZipFile(res.docx) as z:
        doc_xml = z.read("word/document.xml").decode("utf-8")
        styles_xml = z.read("word/styles.xml").decode("utf-8")
        core_xml = z.read("docProps/core.xml").decode("utf-8")
        ET.fromstring(doc_xml)
        ET.fromstring(styles_xml)
        assert 'w:bidi="ar-SA"' in styles_xml
        assert 'w:styleId="Matn"' in styles_xml
        assert 'w:styleId="Marginalia"' in styles_xml
        assert '<w:pStyle w:val="Matn"/>' in doc_xml
        assert '<w:pStyle w:val="Marginalia"/>' in doc_xml
        assert "<dc:language>ar</dc:language>" in core_xml


def test_arabic_verse_rhyme_detection_qasida_and_prose():
    qasida_texts = [
        "عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ",
        "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ",
        "وَتَعْظُمُ فِي عَيْنِ الصَّغِيرِ صِغَارُهَا",
        "وَتَصْغُرُ فِي عَيْنِ الْعَظِيمِ الْعَظَائِمُ",
        "يُكَلِّفُ سَيْفُ الدَّوْلَةِ الْجَيْشَ هَمَّهُ",
        "وَقَدْ عَجَزَتْ عَنْهُ الْجُيُوشُ الْخَضَارِمُ",
        "وَيَطْلُبُ عِنْدَ النَّاسِ مَا عِنْدَ نَفْسِهِ",
        "وَذَلِكَ مَا لَا تَدَّعِيهِ الضَّرَاغِمُ",
    ]
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert rules.is_verse(pairs, qasida_texts) is True

    prose_texts = [
        "بدأت الدراسة الميدانية في عام ألفين",
        "واعتمد الباحثون على منهج وصفي دقيق",
        "ثم جمعوا البيانات من المدارس المختلفة",
        "وحللوا النتائج باستخدام الجداول الإحصائية",
        "وقد أظهرت المقارنة فروقاً واضحة جداً",
        "بين المجموعة الأولى والمجموعة الثانية هنا",
        "وفي الختام أوصت اللجنة بتوسيع المشروع",
        "ليشمل بقية المحافظات في المرحلة القادمة",
    ]
    assert rules.is_verse(pairs, prose_texts) is False


def test_arabic_toc_hierarchy_and_book_rules():
    pages = []
    for k in range(4):
        lines = [
            Line((350, 30, 650, 55), "شَرْحُ ابْنِ عَقِيلٍ" if k % 2 == 0 else "سرح اٮن عٯىل", "", Role.BODY),
            Line(
                (250, 120, 750, 160),
                f"كتاب الطهارة {k + 1}" if k == 0 else f"فصل في المسألة {k}",
                "",
                Role.HEADING,
                start=True,
            ),
            Line((100, 220, 900, 260), "هذا نص عربي طويل في صلب الصفحة.", "", Role.BODY, start=True),
            Line((350, 900, 650, 925), "المكتبة الوقفية www.waqfeya.net", "", Role.HEADING),
        ]
        pages.append(Page(f"p{k}", 1000, 1000, lines, [0, 1, 2, 3], [], []))

    fix_book(pages)
    # Running header matched across pages despite dot/tashkeel differences
    assert all(p.lines[0].role == Role.HEADER for p in pages)
    # Repeated Waqfeya credit stamp filtered out as OTHER
    assert all(p.lines[3].role == Role.OTHER for p in pages)

    renderer = BookRenderer()
    chunks = renderer.render(pages)
    toc = table_of_contents(renderer.headings, len(chunks))
    assert toc[0].level == 1
    assert toc[1].level == 2


def test_separator_rule_preserves_marginalia_and_couplet_feature_shape():
    # Grayscale page with a thin horizontal footnote separator at y=700
    gray = np.full((1000, 800), 250, dtype=np.uint8)
    gray[700:702, 500:720] = 10
    boxes = [
        (250, 100, 720, 140),  # matn
        (250, 300, 720, 340),  # sharh
        (40, 720, 200, 745),  # marginalia (below y=700, must STAY marginalia!)
        (250, 730, 720, 755),  # footnote (shorter than body, below rule -> promoted to FOOTNOTE)
    ]
    roles = {0: Role.MATN, 1: Role.SHARH, 2: Role.MARGINALIA, 3: Role.BODY}
    updated = apply_separator_rule(roles, boxes, gray)
    assert updated[0] == Role.MATN
    assert updated[2] == Role.MARGINALIA
    assert updated[3] == Role.FOOTNOTE

    # Couplet features must match book/couplets.onnx exact dimensions (59, 10) even with turath roles
    lay = rules.layout(boxes, ["متن", "شرح", "حاشية", "(١) هامش"], 800, 1000, hints=roles)
    regions = [
        Region("matn", boxes[0], 0.9),
        Region("sharh", boxes[1], 0.9),
        Region("marginalia", boxes[2], 0.9),
    ]
    f, g = couplet_features(boxes, ["متن", "شرح", "حاشية", "(١) هامش"], 800, 1000, regions, lay)
    assert f.shape == (4, N_FEATURES)
    assert g.shape == (4, 4, N_PAIRWISE)
    # Extra check: blocks/markdown/docx helpers stay consistent
    b = blocks(['<blockquote class="matn">متن</blockquote><aside class="margin">حاشية</aside>'])
    assert [x.kind for x in b] == ["matn", "marginalia"]
    assert heading_levels([]) == {}
    assert len(docx_bytes(b, {}, "اختبار", ".")) > 100
    assert "**[متن]**" in markdown(b)


def test_neighbor_safe_line_crop_prevents_vertical_bleed():
    from waraqa.book.analyze import line_crop

    gray = np.full((120, 400), 250, dtype=np.uint8)
    # Two tightly-spaced lines: line A at y=20..40, line B at y=41..61
    gray[24:36, 100:350] = 15
    gray[45:57, 100:350] = 15
    boxes = [(100.0, 20.0, 350.0, 40.0), (100.0, 41.0, 350.0, 61.0)]
    crop_a = line_crop(gray, boxes[0], neighbors=boxes)
    crop_b = line_crop(gray, boxes[1], neighbors=boxes)
    # Bottom edge of crop_a and top edge of crop_b must be clean paper (no neighbor bleed)
    assert crop_a[-1, :].min() > 200
    assert crop_b[0, :].min() > 200


def test_pipeline_guards_header_couplets_prose_table_and_english_fallback():
    from waraqa.book.analyze import _couplets, _prose_seen_as_tables
    from waraqa.book.english import looks_english, maybe_english

    # 1. Header guard: a mis-tagged page_header below body lines stays in vertical order
    boxes = [
        (200, 50, 600, 90),  # top heading
        (200, 120, 600, 160),  # body
        (200, 260, 600, 300),  # late false page_header
        (200, 350, 600, 390),  # body
        (200, 900, 600, 940),  # bottom body (sets page span)
    ]
    hints = {0: Role.HEADING, 1: Role.BODY, 2: Role.HEADER, 3: Role.BODY, 4: Role.BODY}
    lay = rules.layout(boxes, ["عنوان", "سطر أول", "سطر ثالث", "سطر رابع", "سطر خامس"], 800, 1000, hints=hints)
    assert lay.order == [0, 1, 2, 3, 4]

    # 2. Couplet guard: bilingual Arabic + French side-by-side lines must NOT pair as poetry
    base = rules.Layout()
    pairs = _couplets([(0, 1)], [Role.BODY, Role.BODY], base, ["كلية العلوم الاقتصادية", "Faculté des Sciences"])
    assert pairs == []

    # 3. False table guard: single-column full-width prose enclosed in a table box is demoted
    prose_boxes = [(50.0, 100.0 + i * 50.0, 750.0, 135.0 + i * 50.0) for i in range(6)]
    tbl_region = Region("table", (40.0, 90.0, 760.0, 420.0), 0.95)
    assert id(tbl_region) in _prose_seen_as_tables([tbl_region], prose_boxes)

    # 4. Accented French and low-confidence noisy Latin trigger English fallback
    assert looks_english("République Algérienne Démocratique")
    assert maybe_english("hreهعR ه صiظraوotه", confidence=0.51)
    assert not maybe_english("الجمهورية الجزائرية الديمقراطية", confidence=0.95)


def test_release_defaults_and_parallel_chunk_planning(tmp_path: Path):
    from waraqa.book.convert import _plan_chunks
    from waraqa.ocr import DEFAULT_VERSION, HUB_REPO, LINE_HEIGHT

    assert HUB_REPO == "ieasybooks-org/waraqa"
    assert DEFAULT_VERSION == "v1"
    assert LINE_HEIGHT == 64

    imgs = [tmp_path / f"p{i}.png" for i in range(3)]
    for p in imgs:
        p.write_bytes(b"")
    tasks, total = _plan_chunks(imgs, pages=None)
    assert total == 3
    assert [idxs for _, _, idxs in tasks] == [[0], [1], [2]]


def test_quantize_fp16_weights_restamps_version(tmp_path: Path):
    import pytest

    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from train.quantize import export_fp16_weights

    w = np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32)
    init = numpy_helper.from_array(w, name="W")
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 64])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 64])
    node = helper.make_node("MatMul", inputs=["X", "W"], outputs=["Y"])
    graph = helper.make_graph([node], "tiny", [x], [y], [init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    prop = model.metadata_props.add()
    prop.key, prop.value = "version", "dev-draft"

    src = tmp_path / "src.onnx"
    dst = tmp_path / "dst.onnx"
    onnx.save(model, str(src))
    export_fp16_weights(src, dst, version="v1", min_elems=1024)

    out = onnx.load(str(dst))
    meta = {p.key: p.value for p in out.metadata_props}
    assert meta["version"] == "v1"
    assert dst.stat().st_size < src.stat().st_size


def test_page_helpers_jsonl_txt_and_opt_in_page_breaks(tmp_path: Path):
    import json
    import zipfile

    from waraqa.book.page import Source

    p1 = Page(
        name="book_p0050",
        width=800,
        height=1200,
        lines=[
            Line((250, 30, 550, 60), "كتاب الأم", "", Role.HEADER, False),
            Line((80, 30, 140, 60), "٥٠", "", Role.PAGE_NUMBER, False),
            Line((200, 120, 650, 160), "باب الطهارة", "", Role.HEADING, True),
            Line((120, 200, 700, 240), "الماء طهور لا ينجسه شيء.", "", Role.MATN, True),
            Line((420, 300, 700, 340), "قفا نبك من ذكرى حبيب ومنزل", "", Role.POETRY, True),
            Line((100, 300, 380, 340), "بسقط اللوى بين الدخول فحومل", "", Role.POETRY, False),
            Line((40, 420, 140, 460), "حاشية هامشية", "", Role.MARGINALIA, True),
            Line((120, 960, 700, 1000), "بداية فقرة طويلة تمتد إلى الصفحة", "", Role.SHARH, True),
            Line((120, 1060, 700, 1100), "(١) أخرجه البخاري.", "", Role.FOOTNOTE, True),
        ],
        order=list(range(9)),
        pairs=[(4, 5)],
        assets=[Asset("table", (120, 520, 700, 720), "t1.png", 0.9, cells=[["أ", "ب"], ["١", "٢"]])],
        source=Source("book.pdf", 49, 2.0, True, False),
    )
    p2 = Page(
        name="book_p0051",
        width=800,
        height=1200,
        lines=[
            Line((250, 30, 550, 60), "كتاب الأم", "", Role.HEADER, False),
            Line((80, 30, 140, 60), "٥١", "", Role.PAGE_NUMBER, False),
            Line((120, 140, 700, 180), "التالية دون انقطاع في المعنى.", "", Role.SHARH, False),
        ],
        order=[0, 1, 2],
        pairs=[],
        assets=[],
        source=Source("book.pdf", 50, 2.0, True, False),
    )

    # 1. Page helpers
    assert p1.page_number == 50
    assert p1.printed_page == "٥٠"
    assert "كتاب الأم" not in p1.text
    assert "كتاب الأم" in p1.plain_text(include_headers=True)
    assert "أ | ب" in p1.text
    parts = p1.parts()
    assert parts["headers"] == ["كتاب الأم"]
    assert parts["headings"] == ["باب الطهارة"]
    assert parts["matn"] == ["الماء طهور لا ينجسه شيء."]
    assert parts["poetry"] == [["قفا نبك من ذكرى حبيب ومنزل", "بسقط اللوى بين الدخول فحومل"]]
    assert parts["marginalia"] == ["حاشية هامشية"]
    assert parts["footnotes"] == ["(١) أخرجه البخاري."]
    assert parts["tables"] == [[["أ", "ب"], ["١", "٢"]]]

    # 2. Default mode (page_breaks=False): flowing DOCX/MD, strict JSONL + configurable TXT
    out_flow = tmp_path / "flow"
    out_flow.mkdir()
    res_flow = build_outputs(
        [Page.from_dict(p1.to_dict()), Page.from_dict(p2.to_dict())],
        out_flow,
        "كتاب تجريبي",
        page_separator="=== [{page}/{printed_page}] ===",
    )
    assert res_flow.jsonl and res_flow.jsonl.exists()
    assert res_flow.text and res_flow.text.exists()

    records = [json.loads(ln) for ln in res_flow.jsonl.read_text(encoding="utf-8").splitlines()]
    assert [r["page"] for r in records] == [50, 51]
    assert [r["printed_page"] for r in records] == ["٥٠", "٥١"]
    assert "بداية فقرة طويلة" in records[0]["text"]
    assert "التالية دون انقطاع" not in records[0]["text"]
    assert "التالية دون انقطاع" in records[1]["text"]

    txt = res_flow.text.read_text(encoding="utf-8")
    assert "=== [50/٥٠] ===" in txt and "=== [51/٥١] ===" in txt

    md_flow = res_flow.markdown.read_text(encoding="utf-8")
    assert "<!-- page" not in md_flow
    assert "بداية فقرة طويلة تمتد إلى الصفحة التالية دون انقطاع" in md_flow
    with zipfile.ZipFile(res_flow.docx) as z:
        doc_xml = z.read("word/document.xml").decode("utf-8")
    assert '<w:br w:type="page"/>' not in doc_xml

    # 3. Opt-in page_breaks=True: strict physical pages in MD, DOCX, HTML, and EPUB
    out_strict = tmp_path / "strict"
    out_strict.mkdir()
    res_strict = build_outputs(
        [Page.from_dict(p1.to_dict()), Page.from_dict(p2.to_dict())],
        out_strict,
        "كتاب تجريبي",
        page_breaks=True,
        page_separator="",
    )
    md_strict = res_strict.markdown.read_text(encoding="utf-8")
    assert "<!-- page 50 -->" in md_strict
    assert "---\n\n<!-- page 51 -->" in md_strict
    assert "بداية فقرة طويلة تمتد إلى الصفحة التالية" not in md_strict

    html_strict = res_strict.html.read_text(encoding="utf-8")
    assert 'data-page="50"' in html_strict and 'data-page="51"' in html_strict

    with zipfile.ZipFile(res_strict.docx) as z:
        doc_xml_strict = z.read("word/document.xml").decode("utf-8")
    assert doc_xml_strict.count('<w:br w:type="page"/>') == 1

    with zipfile.ZipFile(res_strict.epub) as z:
        ep1 = z.read("OEBPS/p0000.xhtml").decode("utf-8")
        ep2 = z.read("OEBPS/p0001.xhtml").decode("utf-8")
    assert "بداية فقرة طويلة" in ep1 and "التالية دون انقطاع" not in ep1
    assert "التالية دون انقطاع" in ep2 and "بداية فقرة طويلة" not in ep2

    # Empty page_separator omits separator banner cleanly
    assert "--- ص" not in res_strict.text.read_text(encoding="utf-8")


def _make_pdf_page(pdf, width: float, height: float, content: bytes = b"", *, add_helvetica: bool = False):
    import pikepdf

    resources = pikepdf.Dictionary()
    if add_helvetica:
        resources["/Font"] = pikepdf.Dictionary(
            {
                "/F1": pikepdf.Dictionary(
                    {
                        "/Type": pikepdf.Name.Font,
                        "/Subtype": pikepdf.Name.Type1,
                        "/BaseFont": pikepdf.Name.Helvetica,
                    }
                )
            }
        )
    page = pikepdf.Dictionary(
        {
            "/Type": pikepdf.Name.Page,
            "/MediaBox": [0, 0, width, height],
            "/Resources": resources,
        }
    )
    if content:
        page["/Contents"] = pdf.make_stream(content)
    pdf.pages.append(pikepdf.Page(page))


def test_searchable_pdf_preserves_digital_pages_in_mixed_pdf(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "mixed.pdf"
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800)  # page 0: scan
        _make_pdf_page(
            pdf,
            600,
            800,
            b"BT /F1 18 Tf 72 700 Td (Digital Middle Page Kept Intact) Tj ET",
            add_helvetica=True,
        )  # page 1: digital text
        _make_pdf_page(pdf, 600, 800)  # page 2: scan
        pdf.save(src_pdf)

    pages = [
        Page(
            "p0001",
            600,
            800,
            [Line((100, 100, 500, 140), "صفحة أولى ممسوحة", "ةحوسمم ىلوأ ةحفص", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
        ),
        Page(
            "p0002",
            600,
            800,
            [
                Line(
                    (100, 100, 500, 140),
                    "Digital Middle Page Kept Intact",
                    "Digital Middle Page Kept Intact",
                    Role.BODY,
                )
            ],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 1, 1.0, has_text=True, scan=False),
        ),
        Page(
            "p0003",
            600,
            800,
            [Line((100, 100, 500, 140), "صفحة ثالثة ممسوحة", "ةحوسمم ةثلاث ةحفص", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 2, 1.0, has_text=False, scan=True),
        ),
    ]
    out_pdf = tmp_path / "searchable.pdf"
    written = write_searchable_pdf(pages, tmp_path, out_pdf)
    assert written == 3

    doc = pdfium.PdfDocument(out_pdf)
    try:
        assert len(doc) == 3
        p0_text = doc[0].get_textpage().get_text_bounded()
        p1_text = doc[1].get_textpage().get_text_bounded()
        p2_text = doc[2].get_textpage().get_text_bounded()
    finally:
        doc.close()

    assert "أولى" in p0_text or "صفحة" in p0_text
    assert "Digital Middle Page Kept Intact" in p1_text
    assert "ثالثة" in p2_text or "صفحة" in p2_text


def test_searchable_pdf_preserves_visible_text_and_strips_old_invisible_ocr(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "overlay.pdf"
    stream = (
        b"BT 0 Tr /F1 16 Tf 72 740 Td (VisibleHeaderStamp) Tj ET\n"
        b"BT 3 Tr /F1 12 Tf 72 600 Td (StaleInvisibleOCR) Tj ET\n"
        b"BT 0 Tr /F1 14 Tf 72 480 Td (MixedVisibleText) Tj 3 Tr 0 -24 Td (MixedInvisibleOCR) Tj ET\n"
    )
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800, stream, add_helvetica=True)
        pdf.save(src_pdf)

    page = Page(
        "p0001",
        600,
        800,
        [Line((100, 200, 480, 240), "نص عربي حديث", "ثيدح يبرع صن", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
    )
    out_pdf = tmp_path / "out.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1

    doc = pdfium.PdfDocument(out_pdf)
    try:
        extracted = doc[0].get_textpage().get_text_bounded()
    finally:
        doc.close()

    assert "VisibleHeaderStamp" in extracted
    assert "MixedVisibleText" in extracted
    assert "StaleInvisibleOCR" not in extracted
    assert "MixedInvisibleOCR" not in extracted
    assert "عربي" in extracted or "حديث" in extracted


def _text_token_box(pdf_path: Path, token: str) -> tuple[float, float, float, float]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_path)
    try:
        tp = doc[0].get_textpage()
        n = tp.count_chars()
        chars = [tp.get_text_range(i, 1) for i in range(n)]
        joined = "".join(chars)
        start = joined.index(token)
        boxes = [tp.get_charbox(i) for i in range(start, start + len(token))]
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
    finally:
        doc.close()


def test_searchable_pdf_mixed_bt_without_leading_tr_and_invisible_prefix_preserves_coordinates(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    # 1. Mixed BT..ET without a leading `0 Tr` + invisible-prefix/visible-suffix with Td and quote `'` resets.
    src_safe = tmp_path / "mixed_safe.pdf"
    safe_stream = (
        b"BT\n"
        b"/F1 12 Tf\n"
        b"72 700 Td\n"
        b"(VisibleHeader) Tj\n"
        b"3 Tr\n"
        b"0 -24 Td\n"
        b"(StaleOCR) Tj\n"
        b"ET\n"
        b"BT\n"
        b"3 Tr\n"
        b"/F1 12 Tf\n"
        b"72 620 Td\n"
        b"(InvisiblePrefix) Tj\n"
        b"0 Tr\n"
        b"0 -24 Td\n"
        b"(VisibleSuffix) Tj\n"
        b"ET\n"
        b"BT\n"
        b"3 Tr\n"
        b"/F1 12 Tf\n"
        b"24 TL\n"
        b"72 520 Td\n"
        b"(InvisibleQuote) '\n"
        b"0 Tr\n"
        b"(VisibleAfterQuote) '\n"
        b"ET\n"
    )
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800, safe_stream, add_helvetica=True)
        pdf.save(src_safe)

    expected_boxes = {
        token: _text_token_box(src_safe, token) for token in ("VisibleHeader", "VisibleSuffix", "VisibleAfterQuote")
    }

    page = Page(
        "p0001",
        600,
        800,
        [Line((100, 200, 480, 240), "نص عربي حديث", "ثيدح يبرع صن", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_safe), 0, 1.0, has_text=False, scan=True),
    )
    out_safe = tmp_path / "out_safe.pdf"
    assert write_searchable_pdf([page], tmp_path, out_safe) == 1

    doc = pdfium.PdfDocument(out_safe)
    try:
        extracted = doc[0].get_textpage().get_text_bounded()
    finally:
        doc.close()

    for keep in ("VisibleHeader", "VisibleSuffix", "VisibleAfterQuote"):
        assert keep in extracted
        actual = _text_token_box(out_safe, keep)
        for a, b in zip(actual, expected_boxes[keep]):
            assert abs(a - b) <= 0.5, f"{keep} shifted: {actual} vs {expected_boxes[keep]}"
    for dropped in ("StaleOCR", "InvisiblePrefix", "InvisibleQuote"):
        assert dropped not in extracted
    assert "عربي" in extracted or "حديث" in extracted

    # 2. Same-line invisible prefix directly before visible suffix (no Td/Tm/T* reset):
    #    falls back cleanly to raster so VisibleInline keeps its exact pixel x-position and StaleInline is gone.
    src_inline = tmp_path / "mixed_inline.pdf"
    inline_stream = b"BT\n/F1 18 Tf\n72 700 Td\n3 Tr (WWWWWWWWWW) Tj\n0 Tr (VisibleInline) Tj\nET\n"
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800, inline_stream, add_helvetica=True)
        pdf.save(src_inline)

    def _ink_x_bounds(pdf_path: Path) -> tuple[int, int]:
        d = pdfium.PdfDocument(pdf_path)
        try:
            arr = np.asarray(d[0].render(scale=1.0).to_pil().convert("L"))
            xs = np.where((arr < 200).any(axis=0))[0]
            return int(xs[0]), int(xs[-1])
        finally:
            d.close()

    orig_x0, orig_x1 = _ink_x_bounds(src_inline)
    assert orig_x0 > 180  # shifted right past the invisible WWWWWWWWWW prefix

    inline_page = Page(
        "p0002",
        600,
        800,
        [Line((100, 200, 480, 240), "نص بديل", "ليدب صن", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_inline), 0, 1.0, has_text=False, scan=True),
    )
    out_inline = tmp_path / "out_inline.pdf"
    assert write_searchable_pdf([inline_page], tmp_path, out_inline) == 1

    doc = pdfium.PdfDocument(out_inline)
    try:
        inline_text = doc[0].get_textpage().get_text_bounded()
    finally:
        doc.close()
    assert "WWWWWWWWWW" not in inline_text
    assert "بديل" in inline_text or "نص" in inline_text
    out_x0, out_x1 = _ink_x_bounds(out_inline)
    assert abs(out_x0 - orig_x0) <= 2 and abs(out_x1 - orig_x1) <= 2


def test_searchable_pdf_preserves_inherited_text_state_across_dropped_invisible_bt(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "inherited_state.pdf"
    stream = b"BT /F1 18 Tf 50 Tz 3 Tr 70 640 Td (StaleOCR) Tj ET\nBT 0 Tr 72 500 Td (VISIBLE) Tj ET\n"
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800, stream, add_helvetica=True)
        pdf.save(src_pdf)

    orig_box = _text_token_box(src_pdf, "VISIBLE")
    page = Page(
        "p0001",
        600,
        800,
        [Line((100, 200, 480, 240), "نص حديث", "ثيدح صن", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
    )
    out_pdf = tmp_path / "out_inherited.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1

    doc = pdfium.PdfDocument(out_pdf)
    try:
        extracted = doc[0].get_textpage().get_text_bounded()
        rendered = np.asarray(doc[0].render(scale=1.0).to_pil().convert("L"))
    finally:
        doc.close()

    assert "VISIBLE" in extracted
    assert "StaleOCR" not in extracted
    # Visible ink must exist in the VISIBLE band (y_pdf=500 -> y_img ~ 300) and width must stay 50 Tz
    assert (rendered[270:320, 65:160] < 200).any()
    out_box = _text_token_box(out_pdf, "VISIBLE")
    for a, b in zip(out_box, orig_box):
        assert abs(a - b) <= 0.5, f"inherited Tf/Tz altered VISIBLE box: {out_box} vs {orig_box}"


def test_searchable_pdf_isolates_page_cm_transform_before_appending_ocr_layer(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "scaled_cm.pdf"
    # Unwrapped CTM scale (600x800) left active at end of page stream — previously pushed OCR glyphs off-page.
    stream = b"600 0 0 800 0 0 cm\n"
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800, stream)
        pdf.save(src_pdf)

    page = Page(
        "p0001",
        600,
        800,
        [Line((100, 200, 480, 240), "بسم الله الرحمن الرحيم", "ميحرلا نمحرلا هللا مسب", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
    )
    out_pdf = tmp_path / "out_cm.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1

    doc = pdfium.PdfDocument(out_pdf)
    try:
        tp = doc[0].get_textpage()
        extracted = tp.get_text_bounded()
        assert "بسم" in extracted or "الله" in extracted
        for k in range(tp.count_chars()):
            left, bottom, right, top = tp.get_charbox(k)
            if right > left or top > bottom:
                assert -5 <= left <= 605 and -5 <= right <= 605
                assert -5 <= bottom <= 805 and -5 <= top <= 805
    finally:
        doc.close()


def test_searchable_pdf_rotation_maps_90_and_270_boxes_to_page_coordinates(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "rotated.pdf"
    with pikepdf.Pdf.new() as pdf:
        _make_pdf_page(pdf, 600, 800)
        _make_pdf_page(pdf, 600, 800)
        pdf.save(src_pdf)

    pages = [
        Page(
            "p0001",
            800,
            600,
            [Line((100, 80, 500, 120), "بسم الله الرحمن الرحيم", "ميحرلا نمحرلا هللا مسب", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
            rotation=90,
        ),
        Page(
            "p0002",
            800,
            600,
            [Line((100, 80, 500, 120), "الحمد لله رب العالمين", "نيملاعلا بر هلل دمحلا", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 1, 1.0, has_text=False, scan=True),
            rotation=270,
        ),
    ]
    out_pdf = tmp_path / "rotated_searchable.pdf"
    assert write_searchable_pdf(pages, tmp_path, out_pdf) == 2

    doc = pdfium.PdfDocument(out_pdf)
    try:
        for idx in range(2):
            tp = doc[idx].get_textpage()
            n_chars = tp.count_chars()
            assert n_chars >= 10
            xs, ys = [], []
            for k in range(n_chars):
                left, bottom, right, top = tp.get_charbox(k)
                if right > left or top > bottom:
                    assert -5 <= left <= 605 and -5 <= right <= 605
                    assert -5 <= bottom <= 805 and -5 <= top <= 805
                    xs.extend([left, right])
                    ys.extend([bottom, top])
            # Rotated horizontal line spans far more along PDF y-axis than PDF x-axis
            assert (max(ys) - min(ys)) > 2.0 * (max(xs) - min(xs))
    finally:
        doc.close()


def test_credit_filter_preserves_arabic_scholarly_headings_and_prose():
    pages = []
    for k in range(3):
        lines = [
            Line((120, 100, 880, 140), f"تمهيد الصفحة رقم {k + 1} من المبحث.", "", Role.BODY, start=True),
            Line((200, 180, 800, 220), "جمع المؤنث السالم", "", Role.HEADING, start=True),
            Line((200, 250, 800, 290), "تحقيق المناط في الفروع", "", Role.HEADING, start=True),
            Line((120, 320, 880, 360), "تعليق الطلاق على شرط مستقبل.", "", Role.BODY, start=True),
            Line((200, 390, 800, 430), "ترجمة الراوي وتوثيقه", "", Role.HEADING, start=True),
            Line((120, 460, 880, 500), "تخريج الحديث في الصحيحين.", "", Role.BODY, start=True),
            Line((250, 520, 750, 560), "تحقيق: د. محمد عبد الله", "", Role.BODY, start=True),
            Line((300, 900, 700, 930), "الناشر: دار الكتب العلمية", "", Role.BODY),
            Line((300, 945, 700, 975), "المكتبة الوقفية www.waqfeya.net", "", Role.HEADING),
        ]
        pages.append(Page(f"p{k}", 1000, 1000, lines, list(range(len(lines))), [], []))

    fix_book(pages)
    for p in pages:
        assert p.lines[1].role == Role.HEADING  # جمع المؤنث السالم preserved as heading
        assert p.lines[2].role == Role.HEADING  # تحقيق المناط preserved as heading
        assert p.lines[3].role == Role.BODY  # تعليق الطلاق preserved
        assert p.lines[4].role == Role.HEADING  # ترجمة الراوي preserved as heading
        assert p.lines[5].role == Role.BODY  # تخريج الحديث preserved
        assert p.lines[6].role == Role.BODY  # mid-page editorial credit not deleted
        assert p.lines[7].role == Role.OTHER  # repeated bottom-edge publisher stamp filtered
        assert p.lines[8].role == Role.OTHER  # repeated scanner/web stamp filtered


def test_two_column_portrait_with_spanning_heading_preserves_column_order():
    boxes = [
        (150, 80, 850, 130),  # 0: spanning heading 1
        (540, 180, 900, 215),  # 1: right col 1 line 1
        (540, 235, 900, 270),  # 2: right col 1 line 2
        (540, 290, 900, 325),  # 3: right col 1 line 3
        (100, 180, 460, 215),  # 4: left col 1 line 1
        (100, 235, 460, 270),  # 5: left col 1 line 2
        (100, 290, 460, 325),  # 6: left col 1 line 3
        (150, 380, 850, 430),  # 7: spanning heading 2
        (540, 480, 900, 515),  # 8: right col 2 line 1
        (540, 535, 900, 570),  # 9: right col 2 line 2
        (100, 480, 460, 515),  # 10: left col 2 line 1
        (100, 535, 460, 570),  # 11: left col 2 line 2
    ]
    texts = [
        "الباب الأول في الأصول",
        "بدأت الدراسة الفقهية بمراجعة النصوص",
        "واعتمد المصنف على منهج مقارن دقيق",
        "ثم استعرض أقوال الفقهاء في المسألة",
        "وحلل الأدلة من الكتاب والسنة بوضوح",
        "وقد أظهرت المقارنة فروقاً منهجية مهمة",
        "بين المذهب الأول والمذهب الثاني هنا",
        "الباب الثاني في الفروع",
        "وفي هذا القسم تفصيل لأحكام المعاملات",
        "مع بيان شروط الصحة وأركان العقد",
        "كما تضمن الباب نماذج عملية مختارة",
        "تساعد القارئ على فهم التطبيقات المعاصرة",
    ]
    hints = {0: Role.HEADING, 7: Role.HEADING} | {i: Role.BODY for i in range(12) if i not in (0, 7)}
    lay = rules.layout(boxes, texts, width=1000, height=1400, hints=hints)
    assert lay.order == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    # Narrower centered headings (300..700 = 400px < 58% of 800px text span) must not bridge columns:
    # verify with hints, without hints (rules-only), and with a super-short gutter-centered heading.
    narrow_boxes = list(boxes)
    narrow_boxes[0] = (300, 80, 700, 130)
    narrow_boxes[7] = (300, 380, 700, 430)
    lay_narrow_hinted = rules.layout(narrow_boxes, texts, width=1000, height=1400, hints=hints)
    assert lay_narrow_hinted.order == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    # Same geometry with body-height unhinted centered headings (Role.BODY fallback via paired rows).
    unhinted_boxes = list(narrow_boxes)
    unhinted_boxes[0] = (300, 130, 700, 165)
    unhinted_boxes[7] = (300, 430, 700, 465)
    lay_unhinted = rules.layout(unhinted_boxes, texts, width=1000, height=1400, hints=None)
    assert lay_unhinted.order == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    # Super-short heading strictly inside the central gutter (470..530) still precedes both columns.
    gutter_boxes = list(boxes[:7])
    gutter_boxes[0] = (470, 80, 530, 130)
    gutter_hints = {0: Role.HEADING} | {i: Role.BODY for i in range(1, 7)}
    lay_gutter = rules.layout(gutter_boxes, texts[:7], width=1000, height=1400, hints=gutter_hints)
    assert lay_gutter.order == [0, 1, 2, 3, 4, 5, 6]

    # Column-local heading inside the right column stays in the right column (does not split left).
    local_boxes = list(boxes[1:7]) + [(600, 200, 840, 230)]
    local_boxes[1] = (540, 240, 900, 275)
    local_boxes[2] = (540, 295, 900, 330)
    local_texts = texts[1:7] + ["فصل فرعي"]
    local_hints = {i: Role.BODY for i in range(6)} | {6: Role.HEADING}
    lay_local = rules.layout(local_boxes, local_texts, width=1000, height=1400, hints=local_hints)
    assert lay_local.order == [0, 6, 1, 2, 3, 4, 5]


def test_convert_unique_page_ids_and_xml_safe_assets_for_special_filenames(tmp_path: Path, monkeypatch):
    import importlib
    import json

    import pikepdf
    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage, _safe_asset_stem

    conv = importlib.import_module("waraqa.book.convert")

    # 1. Colliding PDFs in different folders + tricky filename with &, #, spaces
    vol1 = tmp_path / "vol1"
    vol2 = tmp_path / "vol2"
    vol1.mkdir()
    vol2.mkdir()
    long_stem = "كتاب_فقهي_طويل_جدا_جدا_جدا_جدا_للبحث_والمقارنة"
    pdf1 = vol1 / f"{long_stem}_جزء1.pdf"
    pdf2 = vol2 / f"{long_stem}_جزء2.pdf"
    for p in (pdf1, pdf2):
        with pikepdf.Pdf.new() as doc:
            _make_pdf_page(doc, 400, 600)
            doc.save(p)
    tricky_img = tmp_path / 'A & B "test" #1.png'
    Image.new("RGB", (200, 300), "white").save(tricky_img)

    counter = {"n": 0}

    def fake_analyze(models, name, image, source=None, **kwargs):
        counter["n"] += 1
        idx = counter["n"]
        stem = _safe_asset_stem(name)
        asset_file = f"{stem}_00_picture.png"
        crop = Image.new("RGB", (40, 40), (200, 100, 50))
        page = Page(
            name=name,
            width=image.width,
            height=image.height,
            lines=[Line((20, 20, 180, 50), f"محتوى فريد رقم {idx}", "", Role.BODY, start=True)],
            order=[0],
            pairs=[],
            assets=[Asset("picture", (20, 80, 120, 160), asset_file, 0.95)],
            source=source,
        )
        return AnalyzedPage(page=page, crops={asset_file: crop})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)
    out_dir = tmp_path / "out"
    res = conv.convert([pdf1, pdf2, tricky_img], out_dir, models=object())

    # Distinct sequential page IDs -> zero overwrites across colliding inputs
    assert [p.name for p in res.pages] == ["p0001", "p0002", "p0003"]
    assert sorted(p.name for p in (out_dir / "pages").glob("*.json")) == ["p0001.json", "p0002.json", "p0003.json"]
    records = [json.loads(ln) for ln in res.jsonl.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in records] == ["محتوى فريد رقم 1", "محتوى فريد رقم 2", "محتوى فريد رقم 3"]

    # 2. Defense-in-depth: raw hand-crafted asset name with &, ", # still produces valid EPUB & DOCX XML
    raw_asset_name = 'fig & "quote" #1.png'
    raw_dir = tmp_path / "raw_out"
    (raw_dir / "assets").mkdir(parents=True)
    Image.new("RGB", (32, 32), "blue").save(raw_dir / "assets" / raw_asset_name)
    raw_page = Page(
        name="raw1",
        width=400,
        height=600,
        lines=[Line((20, 20, 300, 50), "نص مع صورة", "", Role.BODY, start=True)],
        order=[0],
        pairs=[],
        assets=[Asset("picture", (20, 80, 200, 200), raw_asset_name, 0.9)],
    )
    raw_res = build_outputs([raw_page], raw_dir, title='كتاب & "اختبار"')
    with zipfile.ZipFile(raw_res.epub) as z:
        for member in z.namelist():
            if member.endswith((".xhtml", ".opf", ".xml")):
                ET.fromstring(z.read(member).decode("utf-8"))
    with zipfile.ZipFile(raw_res.docx) as z:
        assert "word/media/image1.png" in z.namelist()
        for member in z.namelist():
            if member.endswith((".xml", ".rels")):
                ET.fromstring(z.read(member).decode("utf-8"))


def test_benchmark_pages_missing_guard_and_train_empty_val_guard(tmp_path: Path):
    import json

    import pytest

    from eval import benchmark

    pred_dir = tmp_path / "pred"
    truth_dir = tmp_path / "truth"
    (pred_dir / "pages").mkdir(parents=True)
    truth_dir.mkdir()

    # Empty truth dir -> exit code 2
    assert benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)]) == 2

    # 2 truth pages, only 1 predicted -> exit code 1 unless --allow-missing
    (truth_dir / "p1.txt").write_text("السلام عليكم", encoding="utf-8")
    (truth_dir / "p2.txt").write_text("ورحمة الله", encoding="utf-8")
    (pred_dir / "pages" / "p1.json").write_text(
        json.dumps({"order": [0], "lines": [{"text": "السلام عليكم", "role": "body"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)]) == 1
    assert benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir), "--allow-missing"]) == 0

    # train/reader.py evaluate_lines rejects empty val list (instead of returning fake 0.0% CER)
    pytest.importorskip("torch")
    from train.reader import Reader, evaluate_lines

    tiny = Reader(n_classes=10, d=32, layers=1, heads=2, line_height=32)
    with pytest.raises(ValueError, match="at least one validation sample"):
        evaluate_lines(tiny, [], ["ا"], 32, "cpu", 1024)


def test_convert_to_benchmark_pages_matches_exported_dataset_names_without_renaming(
    tmp_path: Path, monkeypatch, capsys
):
    import importlib
    import json

    from PIL import Image

    from eval import benchmark
    from waraqa.book.analyze import AnalyzedPage
    from waraqa.book.convert import load_pages

    conv = importlib.import_module("waraqa.book.convert")

    img_dir = tmp_path / "hindawi_pages" / "images"
    truth_dir = tmp_path / "hindawi_pages" / "truth"
    img_dir.mkdir(parents=True)
    truth_dir.mkdir(parents=True)

    samples = [
        ("hindawi_0000", "بسم الله الرحمن الرحيم"),
        ("hindawi_0001", "اللغة العربية لغة جميلة"),
    ]
    image_paths: list[Path] = []
    for idx, (stem, truth_text) in enumerate(samples):
        img_path = img_dir / f"{stem}.png"
        # Encode sample index in pixel intensity so fake_analyze returns deterministic per-image text.
        Image.new("L", (200, 100), color=240 - idx * 20).save(img_path)
        (truth_dir / f"{stem}.txt").write_text(truth_text + "\n", encoding="utf-8")
        image_paths.append(img_path)

    def fake_analyze(models, name, image, source=None, **kwargs):
        pixel = image.getpixel((0, 0))
        idx = round((240 - pixel) / 20)
        text = samples[idx][1]
        page = Page(
            name=name,
            width=image.width,
            height=image.height,
            lines=[Line((10, 10, 190, 40), text, text, Role.BODY, start=True)],
            order=[0],
            pairs=[],
            assets=[],
            source=source,
        )
        return AnalyzedPage(page=page, crops={})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)

    pred_dir = tmp_path / "pred"
    res = conv.convert(image_paths, pred_dir, models=object())

    # Artifacts keep safe sequential IDs while source identity is preserved in pages and manifest.json.
    assert [p.name for p in res.pages] == ["p0001", "p0002"]
    assert [p.source_name for p in res.pages] == ["hindawi_0000", "hindawi_0001"]
    assert sorted(p.name for p in (pred_dir / "pages").glob("*.json")) == ["p0001.json", "p0002.json"]
    assert res.manifest == pred_dir / "manifest.json"
    manifest = json.loads(res.manifest.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["pages"] == [
        {"id": "p0001", "source_name": "hindawi_0000"},
        {"id": "p0002", "source_name": "hindawi_0001"},
    ]
    assert "manifest.json" not in manifest["artifact_digests"]
    assert {"pages/p0001.json", "pages/p0002.json", "book.epub", "book.txt"} <= set(manifest["artifact_digests"])

    # load_pages loads strictly via manifest.json v1 and round-trips source_name/source_path.
    loaded = load_pages(pred_dir)
    assert [(p.name, p.source_name) for p in loaded] == [("p0001", "hindawi_0000"), ("p0002", "hindawi_0001")]

    # Evaluator matches hindawi_0000.txt & hindawi_0001.txt automatically without manual renaming.
    assert benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)]) == 0
    captured = capsys.readouterr()
    assert "Pages scored: 2/2 (missing: 0) | Page error: 0.00%" in captured.out

    # Fallback: even if manifest.json is absent, page JSON source_name still resolves matches.
    res.manifest.unlink()
    assert benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)]) == 0
    captured = capsys.readouterr()
    assert "Pages scored: 2/2 (missing: 0) | Page error: 0.00%" in captured.out

    # Ambiguous duplicate source stems from different folders fail cleanly instead of silently mismatching.
    dup_a = tmp_path / "a" / "hindawi_0000.png"
    dup_b = tmp_path / "b" / "hindawi_0000.png"
    dup_a.parent.mkdir()
    dup_b.parent.mkdir()
    Image.new("L", (200, 100), color=240).save(dup_a)
    Image.new("L", (200, 100), color=220).save(dup_b)
    dup_out = tmp_path / "dup_pred"
    conv.convert([dup_a, dup_b], dup_out, models=object())
    assert benchmark.main(["pages", "--pred-dir", str(dup_out), "--truth-dir", str(truth_dir)]) == 1
    captured = capsys.readouterr()
    assert "Ambiguous predictions (1): hindawi_0000" in captured.err


def test_low_confidence_picture_and_table_regions_do_not_drop_recognized_lines():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    gray = Image.new("L", (800, 600), 255)
    boxes = [(100.0, 100.0, 700.0, 140.0), (100.0, 200.0, 700.0, 240.0), (100.0, 300.0, 700.0, 340.0)]
    texts = ["السطر الأول من الصفحة", "السطر الأوسط المهم جداً", "السطر الأخير من الصفحة"]
    for label in ("picture", "table"):
        det = Detections(
            boxes=boxes,
            texts=texts,
            visuals=texts,
            english=set(),
            regions=[Region(label, (80.0, 185.0, 720.0, 255.0), score=0.4)],
        )
        res = build_page("p0001", gray, det, _NoCouplets())
        assert res.page.assets == []
        assert res.page.lines[1].role == Role.BODY
        assert "السطر الأوسط المهم جداً" in res.page.text
        html = "\n".join(BookRenderer().render([res.page]))
        assert "السطر الأوسط المهم جداً" in html


def test_transparent_page_images_composite_onto_white(tmp_path: Path):
    import numpy as np
    from PIL import Image

    from waraqa.book.source import colour_or_gray, iter_pages

    # Opaque black ink bar on transparent black (0, 0, 0, 0) — previously became uniform black.
    rgba = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
    for x in range(20, 100):
        for y in range(30, 50):
            rgba.putpixel((x, y), (0, 0, 0, 255))
    rgba_path = tmp_path / "transparent_rgba.png"
    rgba.save(rgba_path)

    la = Image.new("LA", (120, 80), (0, 0))
    for x in range(20, 100):
        for y in range(30, 50):
            la.putpixel((x, y), (0, 255))

    pal = Image.new("P", (120, 80), 0)
    pal.putpalette([0, 0, 0, 10, 10, 10] + [0] * (254 * 3))
    for x in range(20, 100):
        for y in range(30, 50):
            pal.putpixel((x, y), 1)
    pal.info["transparency"] = 0

    page_img = next(iter_pages(rgba_path)).image
    for converted in (page_img, colour_or_gray(la), colour_or_gray(pal)):
        arr = np.asarray(converted.convert("L"))
        assert arr[5, 5] >= 250, "transparent background must composite to white"
        assert arr[40, 60] <= 15, "opaque ink must stay dark"


def test_searchable_pdf_avoids_fgl_font_key_collision(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "fgl_collision.pdf"
    with pikepdf.Pdf.new() as doc:
        _make_pdf_page(doc, 400, 600)
        page = doc.pages[-1]
        page.Resources = Dictionary(
            Font=Dictionary(FGL=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        page.Contents = doc.make_stream(b"BT /FGL 24 Tf 40 500 Td (KEEP_VISIBLE) Tj ET\n")
        doc.save(src_pdf)

    out_pdf = tmp_path / "out.pdf"
    page_obj = Page(
        "p0001",
        400,
        600,
        [Line((40, 260, 220, 290), "OCR_TEXT", "OCR_TEXT", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
    )
    assert write_searchable_pdf([page_obj], tmp_path, out_pdf) == 1

    with pikepdf.open(out_pdf) as out_doc:
        fonts = out_doc.pages[0].Resources.Font
        assert str(fonts[Name("/FGL")].BaseFont) == "/Helvetica"
        assert Name("/FGL1") in fonts
        assert str(fonts[Name("/FGL1")].BaseFont) == "/GlyphLessFont"

    pdf = pdfium.PdfDocument(out_pdf)
    try:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert "KEEP_VISIBLE" in txt
        assert "OCR_TEXT" in txt
        arr = np.asarray(pdf[0].render(scale=1.0).to_pil().convert("L"))
        # Visible text rendered near y=600-500=100 must remain dark (not erased by glyphless font replacement)
        assert arr[60:120, 30:240].min() < 100
    finally:
        pdf.close()


def test_searchable_pdf_cropbox_and_rotate_for_non_scan_and_scan_pages(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    for scan in (False, True):
        for pdf_rot in (0, 90, 180, 270):
            src_pdf = tmp_path / f"crop_rot_{scan}_{pdf_rot}.pdf"
            with pikepdf.Pdf.new() as doc:
                _make_pdf_page(doc, 500, 700)
                page = doc.pages[-1]
                # Visible CropBox is 300x400 offset away from MediaBox origin
                page.CropBox = Array([100, 150, 400, 550])
                if pdf_rot:
                    page.Rotate = pdf_rot
                doc.save(src_pdf)

            vw, vh = (400, 300) if pdf_rot in (90, 270) else (300, 400)
            out_pdf = tmp_path / f"out_{scan}_{pdf_rot}.pdf"
            page_obj = Page(
                "p0001",
                vw,
                vh,
                [
                    Line((10, 40, 120, 70), "FINDME", "FINDME", Role.BODY),
                    Line((20, 120, 180, 150), "العربية", "ةيبرعلا", Role.BODY),
                ],
                [0, 1],
                [],
                [],
                source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=scan),
            )
            assert write_searchable_pdf([page_obj], tmp_path, out_pdf) == 1
            pdf = pdfium.PdfDocument(out_pdf)
            try:
                p = pdf[0]
                tp = p.get_textpage()
                txt = tp.get_text_bounded()
                assert "FINDME" in txt, f"missing FINDME for scan={scan}, rot={pdf_rot}: {txt!r}"
                assert "العربية" in txt or "ةيبرعلا" in txt, f"missing Arabic for scan={scan}, rot={pdf_rot}: {txt!r}"
                # Verify FINDME falls near the top-left of the visible CropBox (not shifted off-crop)
                pw, ph = p.get_size()
                assert abs(pw - vw) < 1 and abs(ph - vh) < 1
                # Verify the first character box lies within the visible CropBox bounds in user space.
                left, bottom, right, top = tp.get_charbox(0)
                assert 95 <= left <= 405 and 145 <= bottom <= 555, (left, bottom, right, top, pdf_rot)
                assert 95 <= right <= 405 and 145 <= top <= 555, (left, bottom, right, top, pdf_rot)
            finally:
                pdf.close()


def test_source_detects_tiled_scans_and_ignores_invisible_ocr_text(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name, Stream

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    src_pdf = tmp_path / "tiled_and_invisible.pdf"
    with pikepdf.Pdf.new() as doc:
        # Page 1: two half-page scanned image tiles + stale invisible OCR text (>20 chars)
        _make_pdf_page(doc, 400, 600)
        p1 = doc.pages[-1]
        img_stream = Stream(
            doc,
            bytes([240] * (10 * 10)),
            Type=Name.XObject,
            Subtype=Name.Image,
            Width=10,
            Height=10,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
        )
        p1.Resources = Dictionary(
            XObject=Dictionary(Im1=img_stream, Im2=img_stream),
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
        )
        p1.Contents = doc.make_stream(
            b"q 400 0 0 300 0 0 cm /Im1 Do Q\n"
            b"q 400 0 0 300 0 300 cm /Im2 Do Q\n"
            b"BT /F1 18 Tf 3 Tr 40 500 Td (STALE INVISIBLE OCR LAYER OVER TILED SCAN) Tj ET\n"
        )

        # Page 2: non-scan page whose only text is invisible 3 Tr text (>20 chars)
        _make_pdf_page(doc, 400, 600)
        p2 = doc.pages[-1]
        p2.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p2.Contents = doc.make_stream(
            b"BT /F1 18 Tf 3 Tr 40 500 Td (ONLY INVISIBLE TEXT SHOULD NOT COUNT AS DIGITAL) Tj ET\n"
        )

        # Page 3: real digital page with visible 0 Tr text (>20 chars)
        _make_pdf_page(doc, 400, 600)
        p3 = doc.pages[-1]
        p3.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p3.Contents = doc.make_stream(b"BT /F1 18 Tf 0 Tr 40 500 Td (GENUINE VISIBLE DIGITAL PAGE TEXT LAYER) Tj ET\n")
        doc.save(src_pdf)

    extracted = list(iter_pages(src_pdf))
    assert len(extracted) == 3
    assert extracted[0].source.scan is True and extracted[0].source.has_text is False
    assert extracted[1].source.scan is False and extracted[1].source.has_text is False
    assert extracted[2].source.scan is False and extracted[2].source.has_text is True

    # Confirm tiled scan replaces stale OCR layer in searchable.pdf
    out_pdf = tmp_path / "out.pdf"
    p_obj = Page(
        "p0001",
        extracted[0].image.width,
        extracted[0].image.height,
        [Line((40, 80, 300, 120), "FRESH_OCR", "FRESH_OCR", Role.BODY)],
        [0],
        [],
        [],
        source=extracted[0].source,
    )
    assert write_searchable_pdf([p_obj], tmp_path, out_pdf) == 1
    pdf = pdfium.PdfDocument(out_pdf)
    try:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert "FRESH_OCR" in txt
        assert "STALE INVISIBLE" not in txt
    finally:
        pdf.close()


def test_searchable_pdf_does_not_duplicate_short_visible_digital_text(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "short_digital.pdf"
    with pikepdf.Pdf.new() as doc:
        _make_pdf_page(doc, 400, 600)
        p = doc.pages[-1]
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        # Short visible digital text (<= 20 chars) at y_pdf=500 (image y ≈ 85..105)
        p.Contents = doc.make_stream(b"BT /F1 20 Tf 0 Tr 50 500 Td (VISIBLE) Tj ET\n")
        doc.save(src_pdf)

    out_pdf = tmp_path / "out.pdf"
    page_obj = Page(
        "p0001",
        400,
        600,
        [
            Line((48, 82, 130, 106), "VISIBLE", "VISIBLE", Role.BODY),
            Line((48, 280, 220, 306), "SCANNED_BODY", "SCANNED_BODY", Role.BODY),
        ],
        [0, 1],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
    )
    assert write_searchable_pdf([page_obj], tmp_path, out_pdf) == 1

    pdf = pdfium.PdfDocument(out_pdf)
    try:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert txt.count("VISIBLE") == 1, f"expected VISIBLE once, got: {txt!r}"
        assert txt.count("SCANNED_BODY") == 1, f"expected SCANNED_BODY once, got: {txt!r}"
    finally:
        pdf.close()


def test_searchable_pdf_form_xobject_caller_tr_and_no_shared_mutation(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    src_pdf = tmp_path / "shared_form.pdf"
    with pikepdf.Pdf.new() as doc:
        font_dict = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        shared_form = doc.make_stream(
            b"BT /F1 18 Tf 40 500 Td (SHARED_FORM_TEXT) Tj ET\n",
            Type=Name.XObject,
            Subtype=Name.Form,
            BBox=Array([0, 0, 400, 600]),
            Resources=Dictionary(Font=font_dict),
        )
        # Page 1: scanned page invoking shared_form under caller `3 Tr` (invisible) + also once under `0 Tr` (visible)
        _make_pdf_page(doc, 400, 600)
        p1 = doc.pages[-1]
        p1.Resources = Dictionary(XObject=Dictionary(Fm=shared_form), Font=font_dict)
        p1.Contents = doc.make_stream(b"q 3 Tr /Fm Do Q\n")

        # Page 2: digital page invoking the EXACT SAME indirect Form XObject visibly (`0 Tr`)
        _make_pdf_page(doc, 400, 600)
        p2 = doc.pages[-1]
        p2.Resources = Dictionary(XObject=Dictionary(Fm=shared_form), Font=font_dict)
        p2.Contents = doc.make_stream(b"q 0 Tr /Fm Do Q\n")

        # Page 3: single scanned page invoking the same Form once visibly and once invisibly
        _make_pdf_page(doc, 400, 600)
        p3 = doc.pages[-1]
        p3.Resources = Dictionary(XObject=Dictionary(Fm=shared_form), Font=font_dict)
        p3.Contents = doc.make_stream(b"q 0 Tr /Fm Do Q\nq 3 Tr 0 -100 cm /Fm Do Q\n")
        doc.save(src_pdf)

    out_pdf = tmp_path / "out.pdf"
    pages = [
        Page(
            "p0001",
            400,
            600,
            [Line((40, 260, 220, 290), "FRESH_P1", "FRESH_P1", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
        ),
        Page(
            "p0002",
            400,
            600,
            [],
            [],
            [],
            [],
            source=Source(str(src_pdf), 1, 1.0, has_text=True, scan=False),
        ),
        Page(
            "p0003",
            400,
            600,
            [Line((40, 260, 220, 290), "FRESH_P3", "FRESH_P3", Role.BODY)],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 2, 1.0, has_text=False, scan=True),
        ),
    ]
    assert write_searchable_pdf(pages, tmp_path, out_pdf) == 3

    pdf = pdfium.PdfDocument(out_pdf)
    try:
        txt1 = pdf[0].get_textpage().get_text_bounded()
        txt2 = pdf[1].get_textpage().get_text_bounded()
        txt3 = pdf[2].get_textpage().get_text_bounded()
        # Page 1: invisible Form XObject under `3 Tr` stripped; fresh OCR kept
        assert "SHARED_FORM_TEXT" not in txt1, f"invisible form text leaked on p1: {txt1!r}"
        assert "FRESH_P1" in txt1
        # Page 2: digital page's shared Form XObject must remain completely untouched!
        assert "SHARED_FORM_TEXT" in txt2, f"shared form on digital p2 was mutated: {txt2!r}"
        # Page 3: visible invocation preserved once, invisible invocation stripped, fresh OCR kept
        assert txt3.count("SHARED_FORM_TEXT") == 1, f"expected 1 visible form copy on p3: {txt3!r}"
        assert "FRESH_P3" in txt3
    finally:
        pdf.close()


def test_searchable_pdf_bounds_open_source_pdf_file_descriptors(tmp_path: Path):
    import subprocess
    import sys

    import pikepdf
    import pypdfium2 as pdfium

    src_pdfs: list[Path] = []
    for i in range(48):
        p = tmp_path / f"part_{i:02d}.pdf"
        with pikepdf.Pdf.new() as doc:
            _make_pdf_page(doc, 300, 400)
            doc.save(p)
        src_pdfs.append(p)

    out_pdf = tmp_path / "merged_48.pdf"
    script = (
        "import resource, sys\n"
        "from pathlib import Path\n"
        "from waraqa.book.page import Line, Page, Role, Source\n"
        "from waraqa.book.searchable_pdf import write_searchable_pdf\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 32), hard))\n"
        "td = Path(sys.argv[1])\n"
        "pages = [\n"
        "    Page(f'p{i + 1:04d}', 300, 400, [Line((20, 40, 200, 70), f'PAGE_{i}', f'PAGE_{i}', Role.BODY)],\n"
        "         [0], [], [], source=Source(str(td / f'part_{i:02d}.pdf'), 0, 1.0, has_text=False, scan=True))\n"
        "    for i in range(48)\n"
        "]\n"
        "written = write_searchable_pdf(pages, td, td / 'merged_48.pdf')\n"
        "assert written == 48, written\n"
    )
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"

    pdf = pdfium.PdfDocument(out_pdf)
    try:
        assert len(pdf) == 48
        assert "PAGE_0" in pdf[0].get_textpage().get_text_bounded()
        assert "PAGE_47" in pdf[47].get_textpage().get_text_bounded()
    finally:
        pdf.close()


def test_split_spread_rejects_landscape_single_column_wide_lines():
    from waraqa.book.rules import layout, split_spread

    # Six full-width lines on a 1000x600 landscape page whose midpoints alternate around x=500.
    boxes = [
        (120, 60, 860, 90),  # cx = 490
        (140, 110, 880, 140),  # cx = 510
        (120, 160, 860, 190),  # cx = 490
        (140, 210, 880, 240),  # cx = 510
        (120, 260, 860, 290),  # cx = 490
        (140, 310, 880, 340),  # cx = 510
    ]
    texts = [f"السطر رقم {i} في صفحة أفقية بعمود واحد فقط" for i in range(6)]
    assert split_spread(boxes, 1000, 600) is None
    res = layout(boxes, texts, 1000, 600)
    assert res.spread is False
    assert res.order == [0, 1, 2, 3, 4, 5]

    # Genuine two-page landscape spread still splits right page then left page.
    spread_boxes = [
        (560, 60, 940, 90),
        (560, 110, 940, 140),
        (560, 160, 940, 190),
        (60, 60, 440, 90),
        (60, 110, 440, 140),
        (60, 160, 440, 190),
    ]
    spread = split_spread(spread_boxes, 1000, 600)
    assert spread == ([0, 1, 2], [3, 4, 5])


def test_two_column_staggered_and_unhinted_gutter_headings_keep_reading_order():
    from waraqa.book.rules import layout

    # 1. Staggered two-column layout (zero same-y rows!) with an unhinted narrow centered heading (300..700).
    staggered_boxes = [
        (300, 40, 700, 72),  # 0: unhinted bridging centered heading
        (540, 100, 900, 130),  # 1: right 1
        (540, 170, 900, 200),  # 2: right 2
        (540, 240, 900, 270),  # 3: right 3
        (100, 135, 460, 165),  # 4: left 1 (staggered)
        (100, 205, 460, 235),  # 5: left 2 (staggered)
        (100, 275, 460, 305),  # 6: left 3 (staggered)
    ]
    staggered_texts = [f"السطر {i}" for i in range(7)]
    # Pass empty hints dict so rules_only=False and every line defaults to Role.BODY (unhinted).
    res_stag = layout(staggered_boxes, staggered_texts, 1000, 1400, hints={})
    assert res_stag.order == [0, 1, 2, 3, 4, 5, 6]

    # 2. Unhinted narrow gutter-centered heading (470..530) above two columns.
    gutter_boxes = [
        (470, 40, 530, 72),  # 0: narrow unhinted heading strictly inside gutter (width 60 >= 1.2 * 30)
        (540, 110, 900, 140),  # 1: right 1
        (540, 155, 900, 185),  # 2: right 2
        (540, 200, 900, 230),  # 3: right 3
        (100, 110, 460, 140),  # 4: left 1
        (100, 155, 460, 185),  # 5: left 2
        (100, 200, 460, 230),  # 6: left 3
    ]
    prose = [
        "الباب الأول",
        "يبدأ الكلام عن تاريخ المدن",
        "وكيف نشأت المدارس في الشرق",
        "وتنوعت علوم اللغة والأدب",
        "ثم انتقلت المعرفة عبر البحر",
        "وأسس الباحثون مكتبات كبرى",
        "وحفظت المخطوطات عبر القرون",
    ]
    res_gut = layout(gutter_boxes, prose, 1000, 1400, hints={})
    assert res_gut.order == [0, 1, 2, 3, 4, 5, 6]

    # 3. Two unhinted narrow gutter headings separating two 2-column sections.
    two_sec_boxes = [
        (470, 40, 530, 72),  # 0: section 1 gutter heading
        (540, 110, 900, 140),  # 1: s1 right 1
        (540, 155, 900, 185),  # 2: s1 right 2
        (100, 110, 460, 140),  # 3: s1 left 1
        (100, 155, 460, 185),  # 4: s1 left 2
        (470, 250, 530, 282),  # 5: section 2 gutter heading
        (540, 320, 900, 350),  # 6: s2 right 1
        (540, 365, 900, 395),  # 7: s2 right 2
        (100, 320, 460, 350),  # 8: s2 left 1
        (100, 365, 460, 395),  # 9: s2 left 2
    ]
    two_prose = [
        "الفصل الأول",
        "يبدأ الكلام عن تاريخ المدن",
        "وكيف نشأت المدارس في الشرق",
        "ثم انتقلت المعرفة عبر البحر",
        "وأسس الباحثون مكتبات كبرى",
        "الفصل الثاني",
        "تطورت صناعة الورق في بغداد",
        "وانتشرت الوراقة في الأندلس",
        "فازدهرت الترجمة في كل مجال",
        "وبقي أثرها واضحا حتى اليوم",
    ]
    res_two = layout(two_sec_boxes, two_prose, 1000, 1400, hints={})
    assert res_two.order == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_rejected_preliminary_couplets_reset_to_body_and_recompute_reading_order():
    import numpy as np

    from waraqa.book.analyze import structure

    class _RejectCouplets:
        def pairs(self, *args, **kwargs):
            return []

    # Two side-by-side rows (<3 pairs -> is_verse returns None, so rules.layout tentatively tags POETRY).
    boxes = [
        (540.0, 120.0, 880.0, 150.0),  # 0: right 1
        (540.0, 170.0, 880.0, 200.0),  # 1: right 2
        (120.0, 120.0, 460.0, 150.0),  # 2: left 1
        (120.0, 170.0, 460.0, 200.0),  # 3: left 2
    ]
    texts = ["العمود الأيمن أولا", "العمود الأيمن ثانيا", "العمود الأيسر أولا", "العمود الأيسر ثانيا"]
    gray = np.full((600, 1000), 255, dtype=np.uint8)
    s = structure(boxes, texts, [], gray, _RejectCouplets())
    assert s.pairs == []
    assert all(r == Role.BODY for r in s.roles)
    # Column-first reading order (right column then left column), NOT couplet pair order [0, 2, 1, 3]
    assert s.order == [0, 1, 2, 3]


def test_empty_predicted_table_grid_falls_back_to_image_crop(tmp_path: Path):
    from PIL import Image

    from waraqa.book.export import write_docx, write_markdown
    from waraqa.book.page import Asset
    from waraqa.book.render import BookRenderer
    from waraqa.book.tables import Cell, grid_table

    # 1. grid_table returns None when no cell has non-whitespace text.
    cells = [Cell((0, 0, 100, 40), 0, 0), Cell((100, 0, 200, 40), 0, 1)]
    assert grid_table(cells, [], []) is None
    assert grid_table(cells, [(10, 10, 80, 30)], ["   "]) is None

    # 2. Even if an Asset carries an all-empty cells grid, HTML/Markdown/DOCX fall back to its image crop.
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    Image.new("RGB", (80, 40), (220, 220, 220)).save(assets_dir / "tbl.jpg")
    page = Page(
        "p0001",
        400,
        600,
        [Line((40, 40, 360, 70), "مقدمة قبل الجدول", "لودجلا لبق ةمدقم", Role.BODY, start=True)],
        [0],
        [],
        [Asset("table", (40, 120, 360, 300), "tbl.jpg", 0.9, cells=[["", "  "], ["", ""]])],
    )
    chunks = BookRenderer().render([page])
    assert "<table" not in chunks[0]
    assert '<figure><img src="assets/tbl.jpg"' in chunks[0]
    assert page.parts()["tables"] == []

    md_path = tmp_path / "book.md"
    write_markdown(md_path, chunks, [], "كتاب")
    assert "assets/tbl.jpg" in md_path.read_text(encoding="utf-8")

    docx_path = tmp_path / "book.docx"
    write_docx(docx_path, chunks, [], "كتاب", tmp_path)
    assert docx_path.exists() and docx_path.stat().st_size > 0


def test_plain_text_and_jsonl_emit_tables_inline_in_reading_order(tmp_path: Path):
    import json

    from waraqa.book.export import write_jsonl, write_text
    from waraqa.book.page import Asset

    page = Page(
        "p0001",
        600,
        800,
        [
            Line((40, 60, 560, 90), "الفقرة قبل الجدول", "لودجلا لبق ةرقفلا", Role.BODY, start=True),
            Line((40, 360, 560, 390), "الفقرة بعد الجدول", "لودجلا دعب ةرقفلا", Role.BODY, start=True),
            Line((40, 680, 560, 710), "(١) حاشية أسفل الصفحة", "ةحفصلا لفسأ ةيشاح (١)", Role.FOOTNOTE, start=True),
        ],
        [0, 1, 2],
        [],
        [
            Asset(
                "table",
                (40, 160, 560, 300),
                "tbl.jpg",
                0.95,
                cells=[["العمود الأول", "العمود الثاني"], ["قيمة أ", "قيمة ب"]],
            )
        ],
    )
    txt_lines = page.text.splitlines()
    assert txt_lines == [
        "الفقرة قبل الجدول",
        "العمود الأول | العمود الثاني",
        "قيمة أ | قيمة ب",
        "الفقرة بعد الجدول",
        "(١) حاشية أسفل الصفحة",
    ]

    txt_path = tmp_path / "book.txt"
    jsonl_path = tmp_path / "book.jsonl"
    write_text(txt_path, [page])
    write_jsonl(jsonl_path, [page])
    rec = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert rec["text"].splitlines() == txt_lines
    assert txt_path.read_text(encoding="utf-8").index("قيمة أ | قيمة ب") < txt_path.read_text(encoding="utf-8").index(
        "الفقرة بعد الجدول"
    )


def test_numeric_table_cells_near_content_edges_are_not_classified_as_page_numbers():
    from waraqa.book.rules import layout

    # Table sitting in the upper-middle of a 1200px page with numeric cells at its bottom edge.
    boxes = [
        (100, 140, 700, 175),  # 0: heading
        (500, 220, 700, 250),  # 1: table header col 1
        (200, 220, 400, 250),  # 2: table header col 2
        (500, 270, 700, 300),  # 3: table row label
        (200, 270, 400, 300),  # 4: numeric table cell at content bottom!
    ]
    texts = ["بيان المصروفات", "البند", "القيمة", "الإجمالي", "2024"]
    hints = {0: Role.HEADING, 1: Role.TABLE, 2: Role.TABLE, 3: Role.TABLE, 4: Role.TABLE}
    res = layout(boxes, texts, 1000, 1200, hints=hints)
    assert res.roles[4] == Role.TABLE

    # Even without layout hints, a numeric cell at y=300 on a 1200px page is NOT a bottom page number.
    res_unhinted = layout(boxes, texts, 1000, 1200, hints=None)
    assert res_unhinted.roles[4] != Role.PAGE_NUMBER

    # Real bottom-margin page number at y=1110..1140 IS still classified as PAGE_NUMBER.
    boxes_with_pn = [*boxes, (470, 1110, 530, 1140)]
    texts_with_pn = [*texts, "١٢"]
    res_pn = layout(boxes_with_pn, texts_with_pn, 1000, 1200, hints=hints)
    assert res_pn.roles[4] == Role.TABLE
    assert res_pn.roles[5] == Role.PAGE_NUMBER


def test_epub_renderer_avoids_empty_page1_chunk_and_splits_noncontiguous_pdf_pages(tmp_path: Path):
    import zipfile

    from waraqa.book.epub import write_epub
    from waraqa.book.page import Source
    from waraqa.book.render import BookRenderer
    from waraqa.book.toc import table_of_contents

    # 1. Cross-page paragraph starting on page 1 and continuing onto page 2 must not leave chunk 0 empty.
    p1 = Page(
        "p0001",
        600,
        800,
        [Line((40, 100, 560, 130), "بداية فقرة طويلة من الصفحة الأولى", "", Role.BODY, start=True)],
        [0],
        [],
        [],
        source=Source("book.pdf", 0, 1.0, False, True),
    )
    p2 = Page(
        "p0002",
        600,
        800,
        [
            Line((40, 100, 560, 130), "وتكملتها في الصفحة الثانية.", "", Role.BODY, start=False),
            Line((40, 200, 560, 230), "فقرة جديدة مستقلة في الصفحة الثانية.", "", Role.BODY, start=True),
        ],
        [0, 1],
        [],
        [],
        source=Source("book.pdf", 1, 1.0, False, True),
    )
    r = BookRenderer()
    chunks = r.render([p1, p2])
    assert len(chunks) == 2
    assert all(c.strip() for c in chunks)
    assert "بداية فقرة طويلة" in chunks[0] and "وتكملتها في الصفحة الثانية." in chunks[0]
    assert "فقرة جديدة مستقلة" in chunks[1]

    epub_path = tmp_path / "book.epub"
    write_epub(epub_path, "كتاب", chunks, table_of_contents(r.headings, len(chunks)), {})
    with zipfile.ZipFile(epub_path) as z:
        assert "بداية فقرة طويلة" in z.read("OEBPS/p0000.xhtml").decode("utf-8")

    # 2. When page 2 ONLY finishes page 1's paragraph, no trailing empty XHTML chunk is emitted.
    p2_only_cont = Page(
        "p0002",
        600,
        800,
        [Line((40, 100, 560, 130), "نهاية الفقرة فقط.", "", Role.BODY, start=False)],
        [0],
        [],
        [],
        source=Source("book.pdf", 1, 1.0, False, True),
    )
    chunks_compact = BookRenderer().render([p1, p2_only_cont])
    assert len(chunks_compact) == 1
    assert "بداية فقرة طويلة" in chunks_compact[0] and "نهاية الفقرة فقط." in chunks_compact[0]

    # 3. Noncontiguous pages (--pages 1,30) from the SAME PDF must never merge into one paragraph.
    p30 = Page(
        "p0002",
        600,
        800,
        [Line((40, 100, 560, 130), "سطر من الصفحة الثلاثين لا يتصل بالأولى.", "", Role.BODY, start=False)],
        [0],
        [],
        [],
        source=Source("book.pdf", 29, 1.0, False, True),
    )
    chunks_gap = BookRenderer().render([p1, p30])
    assert len(chunks_gap) == 2
    assert "بداية فقرة طويلة" in chunks_gap[0] and "الثلاثين" not in chunks_gap[0]
    assert "الثلاثين" in chunks_gap[1] and "بداية فقرة طويلة" not in chunks_gap[1]


def test_build_outputs_persists_post_fix_book_page_jsons_consistent_with_exports(tmp_path: Path):
    from eval import benchmark
    from waraqa.book.convert import build_outputs, load_pages

    # Build 5 pages with a repeated running header at the top marked initially as Role.BODY.
    # fix_book() reclassifies that repeated top line to Role.HEADER, which must be persisted to pages/*.json!
    pages: list[Page] = []
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    for i in range(5):
        body_txt = f"متن الصفحة رقم {i + 1} من الكتاب التجريبي."
        p = Page(
            name=f"p{i + 1:04d}",
            width=800,
            height=1200,
            lines=[
                Line((250, 30, 550, 60), "كتاب التفسير الكبير", "", Role.BODY, start=True),
                Line((100, 200, 700, 240), body_txt, "", Role.BODY, start=True),
            ],
            order=[0, 1],
            pairs=[],
            assets=[],
            source_name=f"page_{i + 1:04d}",
        )
        pages.append(p)
        (truth_dir / f"page_{i + 1:04d}.txt").write_text(body_txt + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    build_outputs(pages, out_dir, "كتاب التفسير")

    reloaded = load_pages(out_dir)
    assert len(reloaded) == 5
    for orig, loaded in zip(pages, reloaded):
        assert loaded.lines[0].role == Role.HEADER
        assert loaded.text == orig.text
        assert "كتاب التفسير الكبير" not in loaded.text

    # Evaluation against body-only truth must score 0% error (consistent with book.txt).
    assert benchmark.main(["pages", "--pred-dir", str(out_dir), "--truth-dir", str(truth_dir)]) == 0


def test_benchmark_pages_isolates_source_vs_artifact_namespaces_and_rejects_duplicate_reuse(tmp_path: Path, capsys):
    from eval import benchmark
    from waraqa.book.convert import build_outputs

    # Inputs named p0000.png and p0001.png receive artifact IDs p0001 and p0002.
    pages = [
        Page(
            "p0001",
            400,
            600,
            [Line((10, 10, 300, 40), "الأول", "", Role.BODY, start=True)],
            [0],
            [],
            [],
            source_name="p0000",
            image_path=str(tmp_path / "p0000.png"),
        ),
        Page(
            "p0002",
            400,
            600,
            [Line((10, 10, 300, 40), "الثاني", "", Role.BODY, start=True)],
            [0],
            [],
            [],
            source_name="p0001",
            image_path=str(tmp_path / "p0001.png"),
        ),
    ]
    out_dir = tmp_path / "out"
    build_outputs(pages, out_dir, "تداخل")

    # 1. Truths matching original source stems (p0000.txt, p0001.txt) score cleanly 2/2 with 0% error.
    truth_src = tmp_path / "truth_src"
    truth_src.mkdir()
    (truth_src / "p0000.txt").write_text("الأول\n", encoding="utf-8")
    (truth_src / "p0001.txt").write_text("الثاني\n", encoding="utf-8")
    assert benchmark.main(["pages", "--pred-dir", str(out_dir), "--truth-dir", str(truth_src)]) == 0
    assert "Pages scored: 2/2 (missing: 0) | Page error: 0.00%" in capsys.readouterr().out

    # 2. Truths named p0001.txt and p0002.txt must NOT mix namespaces and score both against p0002.json!
    truth_mixed = tmp_path / "truth_mixed"
    truth_mixed.mkdir()
    (truth_mixed / "p0001.txt").write_text("الأول\n", encoding="utf-8")
    (truth_mixed / "p0002.txt").write_text("الثاني\n", encoding="utf-8")
    assert benchmark.main(["pages", "--pred-dir", str(out_dir), "--truth-dir", str(truth_mixed)]) == 1
    out = capsys.readouterr().out
    assert "Pages scored: 1/2 (missing: 1)" in out

    # 3. Duplicate alias mapping to the same prediction file is rejected.
    import json

    pages_alias = [
        Page(
            "p0001",
            400,
            600,
            [Line((10, 10, 300, 40), "نص واحد", "", Role.BODY, start=True)],
            [0],
            [],
            [],
            source_name="alias_a",
            image_path=str(tmp_path / "alias_a.png"),
        )
    ]
    out_alias = tmp_path / "out_alias"
    build_outputs(pages_alias, out_alias, "مكرر")
    (out_alias / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [
                    {"id": "p0001", "source_name": "alias_a"},
                    {"id": "p0001", "source_name": "alias_b"},
                ],
                "artifact_digests": {},
            }
        ),
        encoding="utf-8",
    )
    truth_alias = tmp_path / "truth_alias"
    truth_alias.mkdir()
    (truth_alias / "alias_a.txt").write_text("نص واحد\n", encoding="utf-8")
    (truth_alias / "alias_b.txt").write_text("نص واحد\n", encoding="utf-8")
    assert benchmark.main(["pages", "--pred-dir", str(out_alias), "--truth-dir", str(truth_alias)]) == 1
    assert "Duplicate prediction mappings" in capsys.readouterr().err


def test_benchmark_symmetric_whitespace_and_line_prediction_length_guard(tmp_path: Path, capsys):
    import pytest

    from eval import benchmark
    from waraqa.book.convert import build_outputs

    # 1. Exact multiline Page.text truth must score 0.00% strict page error (no newline vs space penalty).
    page = Page(
        "p0001",
        600,
        800,
        [
            Line((40, 60, 560, 90), "السطر الأول من الصفحة", "", Role.BODY, start=True),
            Line((40, 110, 560, 140), "السطر الثاني من الصفحة", "", Role.BODY, start=False),
            Line((40, 160, 560, 190), "السطر الثالث من الصفحة", "", Role.BODY, start=False),
        ],
        [0, 1, 2],
        [],
        [],
        source_name="multi",
    )
    out_dir = tmp_path / "out"
    build_outputs([page], out_dir, "اختبار")
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    (truth_dir / "multi.txt").write_text(page.text + "\n", encoding="utf-8")
    assert benchmark.main(["pages", "--pred-dir", str(out_dir), "--truth-dir", str(truth_dir)]) == 0
    assert "Page error: 0.00%" in capsys.readouterr().out

    # 2. evaluate_line_predictions rejects empty or mismatched-length lists instead of reporting 0% CER.
    with pytest.raises(ValueError, match="does not match"):
        benchmark.evaluate_line_predictions([], ["بِسْمِ اللَّهِ"])
    with pytest.raises(ValueError, match="non-empty"):
        benchmark.evaluate_line_predictions([], [])


def test_cli_line_mode_honors_model_dir_offline(tmp_path: Path, monkeypatch, capsys):
    import pytest

    from waraqa import cli

    model_dir = tmp_path / "local_models"
    (model_dir / "models").mkdir(parents=True)
    (model_dir / "book").mkdir(parents=True)
    reader_file = model_dir / "models" / "v1.onnx"
    lines_file = model_dir / "book" / "lines.onnx"
    reader_file.write_bytes(b"fake-reader")
    lines_file.write_bytes(b"fake-lines")
    line_img = tmp_path / "line.png"
    line_img.write_bytes(b"fake-png")

    loaded: dict[str, object] = {}

    class _FakeWaraqa:
        def __init__(self, model_path, lines=None, **_kwargs):
            loaded["model"] = Path(model_path)
            loaded["lines"] = Path(lines) if lines else None

        @classmethod
        def from_hub(cls, *args, **kwargs):
            raise AssertionError("from_hub must not be called when --model-dir is provided")

        def read_many(self, inputs, crop=True, split=True):
            return ["نتيجة محلية"] * len(inputs)

    monkeypatch.setattr(cli, "Waraqa", _FakeWaraqa)
    rc = cli.main([str(line_img), "--model-dir", str(model_dir), "--version", "v1"])
    assert rc == 0
    assert loaded["model"] == reader_file
    assert loaded["lines"] == lines_file
    assert "نتيجة محلية" in capsys.readouterr().out

    # Missing version inside --model-dir fails clearly instead of falling back to Hub
    with pytest.raises(FileNotFoundError, match="v99.onnx"):
        cli.main([str(line_img), "--model-dir", str(model_dir), "--version", "v99"])


def test_resolve_model_paths_never_falls_back_reader_to_auxiliary_hub(monkeypatch):
    import huggingface_hub
    import pytest

    from waraqa.book.convert import resolve_model_paths

    calls: list[tuple[str, str]] = []

    def _fake_download(repo_id: str, filename: str, **_kwargs):
        calls.append((repo_id, filename))
        if filename == "config.json":
            raise FileNotFoundError("no config")
        if repo_id == "ieasybooks-org/waraqa" and filename == "models/v9.onnx":
            raise FileNotFoundError("missing in primary repo")
        if repo_id == "iw4p/ketab-ocr":
            return f"/fake/{repo_id}/{filename}"
        if repo_id == "ieasybooks-org/waraqa" and filename.startswith("book/"):
            raise FileNotFoundError("aux lives in aux repo")
        return f"/fake/{repo_id}/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    # Requesting a missing reader version must raise instead of downloading a different reader from AUX_HUB_REPO.
    with pytest.raises(FileNotFoundError, match="missing in primary repo"):
        resolve_model_paths(version="v9", repo_id="ieasybooks-org/waraqa", aux_repo_id="iw4p/ketab-ocr")
    assert ("iw4p/ketab-ocr", "models/v9.onnx") not in calls

    # Auxiliary book models still cleanly fall back to aux_repo_id when primary reader exists.
    calls.clear()
    resolved = resolve_model_paths(version="v1", repo_id="ieasybooks-org/waraqa", aux_repo_id="iw4p/ketab-ocr")
    assert resolved.reader == "/fake/ieasybooks-org/waraqa/models/v1.onnx"
    assert resolved.lines == "/fake/iw4p/ketab-ocr/book/lines.onnx"


def test_markdown_escapes_list_delimiter_not_digits():
    from waraqa.book.export import Block, markdown

    md = markdown(
        [
            Block("paragraph", text="1. مثال أول"),
            Block("paragraph", text="12) مثال ثان"),
            Block("paragraph", text="# ليس عنوانا"),
        ]
    )
    assert "1\\. مثال أول" in md
    assert "\\1." not in md
    assert "12\\) مثال ثان" in md
    assert "\\# ليس عنوانا" in md


def test_worker_init_caps_opencv_threads(monkeypatch):
    import importlib

    import cv2

    conv = importlib.import_module("waraqa.book.convert")
    called_threads: list[int] = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: called_threads.append(n))
    monkeypatch.setattr(conv, "load_models_from_paths", lambda paths, threads=None: ("stub", threads))
    conv._worker_init(conv.ModelPaths("r", "l", "la", "c"))
    assert called_threads == [1]
    assert conv._WORKER_MODELS == ("stub", 1)


def test_empty_and_malformed_page_selections_are_rejected(tmp_path: Path):
    import pikepdf
    import pytest

    from waraqa.book.convert import _plan_chunks
    from waraqa.book.source import iter_pages, parse_page_range

    src_pdf = tmp_path / "two.pdf"
    with pikepdf.Pdf.new() as doc:
        _make_pdf_page(doc, 300, 400)
        _make_pdf_page(doc, 300, 400)
        doc.save(src_pdf)

    for bad in ("", "   ", ",,,", "1,,3", ",2", "1,", "1_0", "+5", "1-+3", "1-", "-2", "1-2-3", "3--4", "0-0"):
        with pytest.raises(ValueError):
            parse_page_range(bad)

    # Arabic-Indic and Persian decimal digits must remain accepted.
    assert parse_page_range("١-٣,٥") == [1, 2, 3, 5]
    assert parse_page_range("۱-۳,۵") == [1, 2, 3, 5]
    assert parse_page_range("01,002, 3 - 4") == [1, 2, 3, 4]

    import argparse

    from data import align_books

    with pytest.raises(ValueError, match="empty page range"):
        align_books.cmd_prepare(
            argparse.Namespace(
                pdf=src_pdf,
                work_dir=tmp_path / "align_work",
                lines_model=None,
                reader="v1",
                pages="",
                book_id="test",
            )
        )

    with pytest.raises(ValueError, match="must not be empty"):
        list(iter_pages(src_pdf, pages=[]))

    with pytest.raises(ValueError, match="must not be empty"):
        _plan_chunks([src_pdf], pages=[])


def test_form_xobject_ctm_transforms_child_bounds_for_scans_and_visible_text(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    fonts = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))

    # 1. Translated Form XObject: visible text at form-local (10, 50) translated by (+100, +400) -> page (110, 450).
    shift_pdf = tmp_path / "shift.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        fm = doc.make_stream(
            b"BT /F1 20 Tf 10 50 Td (VISIBLE) Tj ET",
            Type=Name.XObject,
            Subtype=Name.Form,
            BBox=Array([0, 0, 400, 600]),
            Resources=Dictionary(Font=fonts),
        )
        p.Resources = Dictionary(XObject=Dictionary(Fm=fm))
        p.Contents = doc.make_stream(b"q 1 0 0 1 100 400 cm /Fm Do Q")
        doc.save(shift_pdf)

    from dataclasses import replace

    src_shift = replace(list(iter_pages(shift_pdf))[0].source, scale=1.0)
    out_shift = tmp_path / "shift_out.pdf"
    pg = Page(
        "p0001",
        400,
        600,
        [
            Line((109, 131, 193, 154), "VISIBLE", "VISIBLE"),  # overlaps translated VISIBLE -> suppressed
            Line((9, 531, 95, 554), "SCAN", "SCAN"),  # at form-local spot, NOT overlapping page VISIBLE -> kept!
        ],
        [0, 1],
        [],
        [],
        source=src_shift,
    )
    assert write_searchable_pdf([pg], tmp_path, out_shift) == 1
    with closing(pdfium.PdfDocument(out_shift)) as pdf:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert txt.count("VISIBLE") == 1, txt
        assert txt.count("SCAN") == 1, txt

    # 2. Form-wrapped scaled image tiles covering the whole page must be classified as scan=True, has_text=False.
    tiles_pdf = tmp_path / "tiles.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        img = doc.make_stream(
            b"\xaa",
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=1,
            Height=1,
        )
        tile_fm = doc.make_stream(
            b"/Im Do",
            Type=Name.XObject,
            Subtype=Name.Form,
            BBox=Array([0, 0, 1, 1]),
            Resources=Dictionary(XObject=Dictionary(Im=img)),
        )
        p.Resources = Dictionary(XObject=Dictionary(Fm=tile_fm), Font=fonts)
        p.Contents = doc.make_stream(
            b"q 400 0 0 300 0 0 cm /Fm Do Q "
            b"q 400 0 0 300 0 300 cm /Fm Do Q "
            b"BT /F1 12 Tf 5 580 Td (Header with over 20 visible printed letters) Tj ET"
        )
        doc.save(tiles_pdf)

    src_tiles = list(iter_pages(tiles_pdf))[0].source
    assert src_tiles.scan is True
    assert src_tiles.has_text is False


def test_zero_opacity_text_counts_as_invisible_and_is_stripped(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.searchable_pdf import _visible_text_boxes, write_searchable_pdf
    from waraqa.book.source import iter_pages

    alpha_pdf = tmp_path / "alpha.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            ExtGState=Dictionary(GS=Dictionary(ca=0, CA=0)),
        )
        p.Contents = doc.make_stream(
            b"q /GS gs BT /F1 16 Tf 10 450 Td (ONLY INVISIBLE OCR OF A PREVIOUS VERSION) Tj ET Q"
        )
        doc.save(alpha_pdf)

    from dataclasses import replace

    src = list(iter_pages(alpha_pdf))[0].source
    assert src.has_text is False
    assert _visible_text_boxes(str(alpha_pdf), 0) == []

    src = replace(src, scale=1.0)
    out_pdf = tmp_path / "alpha_out.pdf"
    pg = Page("p0001", 400, 600, [Line((10, 130, 295, 154), "NEWSCAN", "NEWSCAN")], [0], [], [], source=src)
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as pdf:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert "NEWSCAN" in txt
        assert "ONLY INVISIBLE OCR" not in txt


def test_nested_form_xobject_inherits_parent_resources_for_stripping(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    inherit_pdf = tmp_path / "inherit.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        fonts = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        outer = doc.make_stream(b"/Inner Do", Type=Name.XObject, Subtype=Name.Form, BBox=Array([0, 0, 400, 600]))
        inner = doc.make_stream(
            b"BT /F1 20 Tf 10 50 Td (STALE) Tj ET",
            Type=Name.XObject,
            Subtype=Name.Form,
            BBox=Array([0, 0, 400, 600]),
            Resources=Dictionary(Font=fonts),
        )
        p.Resources = Dictionary(XObject=Dictionary(Outer=outer, Inner=inner), Font=fonts)
        p.Contents = doc.make_stream(b"q 3 Tr /Outer Do Q")
        doc.save(inherit_pdf)

    from dataclasses import replace

    src = replace(list(iter_pages(inherit_pdf))[0].source, scale=1.0)
    out_pdf = tmp_path / "inherit_out.pdf"
    pg = Page("p0001", 400, 600, [Line((9, 530, 95, 554), "SCAN", "SCAN")], [0], [], [], source=src)
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as pdf:
        txt = pdf[0].get_textpage().get_text_bounded()
        assert "SCAN" in txt
        assert "STALE" not in txt


def test_inline_table_respects_multicolumn_and_spread_reading_order():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    # 1. Anchored table inside left column of a two-column page
    lines = [
        Line((500, 100, 900, 120), "R1", ""),
        Line((500, 300, 900, 320), "R2", ""),
        Line((500, 500, 900, 520), "R3", ""),
        Line((40, 100, 400, 120), "L1", ""),
        Line((40, 200, 400, 220), "L2", ""),
        Line((40, 290, 400, 320), "T", "", Role.TABLE),
        Line((40, 480, 400, 500), "L3", ""),
    ]
    tbl = Asset("table", (30, 260, 410, 340), "t.png", 1.0, cells=[["CELL"]])
    page = Page("p0001", 1000, 900, lines, list(range(7)), [], [tbl])
    assert page.text.splitlines() == ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]

    # HTML renderer must also keep the table in the left column between L2 and L3.
    html = BookRenderer().render([page])[0]
    assert html.index("R3") < html.index("L2") < html.index("<td>CELL</td>") < html.index("L3")

    # 2. Unanchored left-column table (no Role.TABLE lines inside box)
    unanchored_lines = [line for line in lines if line.role != Role.TABLE]
    unanchored_page = Page("p0002", 1000, 900, unanchored_lines, list(range(6)), [], [tbl])
    assert unanchored_page.text.splitlines() == ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]

    # 3. Unanchored right-column bottom table stays after R3 and before L1
    right_bottom_tbl = Asset("table", (490, 560, 910, 640), "rb.png", 1.0, cells=[["RCELL"]])
    rb_page = Page("p0003", 1000, 900, unanchored_lines, list(range(6)), [], [right_bottom_tbl])
    assert rb_page.text.splitlines() == ["R1", "R2", "R3", "RCELL", "L1", "L2", "L3"]

    # 4. Full build_page() on a two-page landscape spread with a left-page table
    class _NoCouplets:
        def pairs(self, *_args):
            return []

    boxes = [
        (650, 100, 1100, 140),
        (650, 300, 1100, 340),
        (650, 500, 1100, 540),
        (40, 100, 500, 140),
        (40, 200, 500, 240),
        (40, 290, 500, 320),
        (40, 480, 500, 520),
    ]
    texts = ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]
    spread = build_page(
        "p1",
        Image.new("L", (1200, 800), 255),
        Detections(boxes, texts, texts, set(), [Region("table", (30, 260, 510, 340), score=0.9)]),
        _NoCouplets(),
    ).page
    assert spread.text.splitlines() == ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]


def test_numeric_table_is_not_duplicated_as_contents_entries():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    boxes = [
        (480, 200, 680, 230),
        (180, 200, 350, 230),
        (480, 255, 680, 285),
        (180, 255, 350, 285),
        (480, 310, 680, 340),
        (180, 310, 350, 340),
    ]
    txt = ["الطعام", "123", "الشراب", "234", "الكساء", "345"]
    det = Detections(boxes, txt, txt, set(), [Region("table", (160, 185, 710, 366), score=0.92)])
    page = build_page("p0001", Image.new("L", (800, 1024), 255), det, _NoCouplets()).page
    assert page.entries == []
    assert [line.role for line in page.lines] == [Role.TABLE] * 6
    assert page.text.splitlines() == ["الطعام | 123", "الشراب | 234", "الكساء | 345"]
    assert page.to_record()["text"] == page.text


def test_staggered_two_column_layout_with_multiple_narrow_gutter_headings():
    from waraqa.book.rules import layout

    staggered = [
        (470, 40, 530, 72),
        (540, 110, 900, 140),
        (540, 180, 900, 210),
        (100, 145, 460, 175),
        (100, 215, 460, 245),
        (470, 280, 530, 312),
        (540, 345, 900, 375),
        (540, 415, 900, 445),
        (100, 380, 460, 410),
        (100, 450, 460, 480),
    ]
    res = layout(staggered, ["نص"] * len(staggered), 1000, 1400, hints={})
    assert res.order == list(range(10))

    # Spacing sweep across wider line leading and varying section intervals/offsets.
    for interval, dy, step, offset in (
        *((350, 70, s, s // 2) for s in (70, 75, 80, 90, 96, 99, 100, 103, 105, 110, 120)),
        (270, 70, 119, 40),
        (270, 70, 120, 40),
        (280, 50, 125, 62),
        (300, 50, 136, 68),
        (330, 50, 148, 74),
        (330, 70, 146, 73),
    ):
        swept: list[tuple[int, int, int, int]] = []
        for base in (40, 40 + interval):
            swept.append((470, base, 530, base + 32))
            for x0, x1, y in ((540, 900, base + dy), (100, 460, base + dy + offset)):
                swept.extend([(x0, y, x1, y + 30), (x0, y + step, x1, y + step + 30)])
        assert layout(swept, ["نص"] * len(swept), 1000, 1400, hints={}).order == list(range(10)), (
            f"interval={interval} dy={dy} step={step} offset={offset}"
        )

    # Genuine 3-column staggered page must still preserve RTL column order.
    three_col = [
        (700, 40, 950, 70),
        (700, 160, 950, 190),
        (380, 80, 630, 110),
        (380, 200, 630, 230),
        (60, 120, 310, 150),
        (60, 240, 310, 270),
    ]
    assert layout(three_col, ["نص"] * len(three_col), 1000, 1400, hints={}).order == [0, 1, 2, 3, 4, 5]


def test_16bit_grayscale_in_analyze_page_and_big_endian_to_gray():
    import numpy as np
    from PIL import Image

    from waraqa.book.analyze import Models, analyze_page
    from waraqa.book.layout_detector import Region
    from waraqa.ocr import to_gray

    seen: list[set[int]] = []

    class _Lines:
        def detect(self, arr):
            seen.append(set(arr.flatten().tolist()))
            return []

    class _Layout:
        def detect(self, _img):
            return [Region("picture", (10, 10, 60, 50), score=0.95)]

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    arr = np.full((70, 80), 60000, dtype=np.uint16)
    arr[18:33, 25:65] = 4000
    res = analyze_page(Models(None, _Lines(), _Layout(), _NoCouplets()), "pg", Image.fromarray(arr))
    assert seen and seen[0] == {16, 233}
    # Asset crop must preserve the scaled 8-bit grayscale ink instead of clipping via 16-bit -> RGB.
    crop_vals = set(np.asarray(next(iter(res.crops.values()))).flatten().tolist())
    assert crop_vals == {16, 233}

    # Big-endian and little-endian 16-bit NumPy arrays must produce identical 8-bit grayscale output.
    le = np.array([[4000, 60000]], dtype="<u2")
    be = np.array([[4000, 60000]], dtype=">u2")
    assert to_gray(le).tolist() == [[16, 233]]
    assert to_gray(be).tolist() == [[16, 233]]


def test_epub_spine_strips_fragment_before_percent_decoding(tmp_path: Path):
    import zipfile

    from data.align_books import extract_digital_text

    epub = tmp_path / "book.epub"
    with zipfile.ZipFile(epub, "w") as z:
        z.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="content.opf"/></rootfiles></container>',
        )
        z.writestr(
            "content.opf",
            "<package><manifest>"
            '<item id="1" href="part%231.xhtml#top" media-type="application/xhtml+xml"/>'
            '<item id="2" href="part2.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="1"/><itemref idref="2"/></spine></package>',
        )
        z.writestr("part#1.xhtml", "<p>الأول</p>")
        z.writestr("part2.xhtml", "<p>الثاني</p>")
    text = extract_digital_text(epub)
    assert "الأول" in text and "الثاني" in text
    assert text.index("الأول") < text.index("الثاني")


def test_clipping_text_rendering_modes_are_preserved_without_corrupting_artwork(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for mode, prefix in ((7, b""), (7, b"/GS0 gs "), (4, b"/GS0 gs "), (5, b"/GS0 gs "), (6, b"/GS0 gs ")):
        src_pdf = tmp_path / f"clip_{mode}_{len(prefix)}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                ExtGState=Dictionary(GS0=Dictionary(ca=0, CA=0), GS1=Dictionary(ca=1, CA=1)),
            )
            p.Contents = doc.make_stream(
                b"q "
                + prefix
                + b"BT /F1 72 Tf 20 400 Td "
                + str(mode).encode()
                + b" Tr (CLIP) Tj ET /GS1 gs 1 0 0 rg 0 0 400 600 re f Q"
            )
            doc.save(src_pdf)

        from dataclasses import replace

        item = next(iter_pages(src_pdf))
        assert item.source is not None
        pg = Page(
            "p1",
            400,
            600,
            [Line((20, 130, 380, 155), "FRESH", "FRESH")],
            [0],
            [],
            [],
            source=replace(item.source, scale=1.0),
        )
        out_pdf = tmp_path / f"clip_{mode}_{len(prefix)}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1

        with closing(pdfium.PdfDocument(src_pdf)) as d_in, closing(pdfium.PdfDocument(out_pdf)) as d_out:
            raw = np.asarray(d_in[0].render().to_pil().convert("RGB"))
            got = np.asarray(d_out[0].render().to_pil().convert("RGB"))
        assert int(np.any(raw != got, axis=-1).sum()) == 0


def test_transparent_group_and_clipped_text_do_not_suppress_ocr(tmp_path: Path):
    import pikepdf
    from pikepdf import Array, Dictionary, Name
    from PIL import Image, ImageDraw

    from waraqa.book.searchable_pdf import _visible_text_boxes, write_searchable_pdf
    from waraqa.book.source import iter_pages

    scan_img = Image.new("L", (360, 300), 255)
    ImageDraw.Draw(scan_img).rectangle((20, 40, 300, 90), fill=0)

    for mode in ("group_alpha", "clipped_form", "page_clip"):
        src_pdf = tmp_path / f"{mode}.pdf"
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            im_obj = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=360,
                Height=300,
            )
            form = pdf.make_stream(
                b"BT /F1 15 Tf 26 375 Td (STALE OLD OCR OF EARLIER EDITION) Tj ET",
                Type=Name.XObject,
                Subtype=Name.Form,
                BBox=Array([0, 0, 400, 600]),
            )
            form.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            )
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                XObject=Dictionary(Im=im_obj, Fm=form),
                ExtGState=Dictionary(GS=Dictionary(ca=0, CA=0)),
            )
            content = b"q 360 0 0 300 20 150 cm /Im Do Q "
            if mode == "group_alpha":
                form.Group = Dictionary(S=Name.Transparency, CS=Name.DeviceRGB)
                content += b"q /GS gs /Fm Do Q"
            elif mode == "clipped_form":
                form.BBox = Array([0, 0, 100, 100])
                content += b"q /Fm Do Q"
            else:
                content += b"q 0 0 100 100 re W n BT /F1 15 Tf 26 375 Td (STALE CLIPPED OCR TEXT HERE) Tj ET Q"
            p.Contents = pdf.make_stream(content)
            pdf.save(src_pdf)

        item = next(iter_pages(src_pdf))
        assert item.source is not None
        assert item.source.has_text is False, f"{mode} should not be classified as digital"
        assert _visible_text_boxes(str(src_pdf), 0) == []
        pg = Page(
            "p0001",
            item.image.width,
            item.image.height,
            [Line((70, 540, 665, 653), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=item.source,
        )
        assert write_searchable_pdf([pg], tmp_path, tmp_path / f"{mode}-out.pdf") == 1


def test_portrait_multicolumn_table_figure_and_spread_footnote_preserve_order():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    boxes = [
        (650, 100, 1100, 140),
        (650, 300, 1100, 340),
        (650, 500, 1100, 540),
        (40, 100, 500, 140),
        (40, 200, 500, 240),
        (40, 290, 500, 320),
        (40, 480, 500, 520),
    ]
    texts = ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]

    # Portrait (1200x1600) two-column page with table or picture in the left column.
    for dims in ((1200, 800), (1200, 1600)):
        for label in ("table", "picture"):
            pg = build_page(
                "p1",
                Image.new("L", dims, 255),
                Detections(boxes, texts, texts, set(), [Region(label, (30, 260, 510, 340), score=0.9)]),
                _NoCouplets(),
            ).page
            assert pg.order == [0, 1, 2, 3, 4, 5, 6], f"{dims} {label}: {pg.order}"
            if label == "table":
                assert pg.text.splitlines() == ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]
                html = BookRenderer().render([pg])[0]
                assert html.index("R3") < html.index("L2") < html.index("<td>CELL</td>") < html.index("L3")

    # Right-page footnote on a landscape spread must not flush the left-page table early.
    spread_fn = build_page(
        "p2",
        Image.new("L", (1200, 800), 255),
        Detections(
            [*boxes, (660, 665, 970, 685)],
            [*texts, "NOTE"],
            [*texts, "NOTE"],
            set(),
            [Region("table", (30, 260, 510, 340), score=0.9), Region("footnote", (650, 600, 1100, 700), score=0.9)],
        ),
        _NoCouplets(),
    ).page
    assert spread_fn.text.splitlines() == ["R1", "R2", "R3", "NOTE", "L1", "L2", "CELL", "L3"]
    spread_html = BookRenderer().render([spread_fn])[0]
    assert (
        spread_html.index("R3")
        < spread_html.index('<aside class="fn">NOTE</aside>')
        < spread_html.index("L1")
        < spread_html.index("<td>CELL</td>")
        < spread_html.index("L3")
    )

    # Centered or full-width headings above portrait two-column layouts must not widen column bounds.
    for heading_box, region_box in (
        ((450, 20, 740, 70), (440, 15, 750, 75)),
        ((100, 30, 1100, 70), (80, 20, 1120, 80)),
    ):
        for label in ("table", "picture"):
            pg_h = build_page(
                "p3",
                Image.new("L", (1200, 1600), 255),
                Detections(
                    [*boxes, heading_box],
                    [*texts, "HEAD"],
                    [*texts, "HEAD"],
                    set(),
                    [
                        Region(label, (30, 260, 510, 340), score=0.9),
                        Region("section_header", region_box, score=0.9),
                    ],
                ),
                _NoCouplets(),
            ).page
            assert pg_h.order == [7, 0, 1, 2, 3, 4, 5, 6], f"{label} {heading_box}: {pg_h.order}"
            html_h = BookRenderer().render([pg_h])[0]
            marker = "<td>CELL</td>" if label == "table" else "<figure>"
            assert (
                html_h.index("HEAD")
                < html_h.index("R3")
                < html_h.index("L2")
                < html_h.index(marker)
                < html_h.index("L3")
            )


def test_searchable_pdf_honors_transparency_group_entry_semantics(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name
    from PIL import Image, ImageDraw

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    scan_img = Image.new("L", (360, 300), 255)
    ImageDraw.Draw(scan_img).rectangle((20, 150, 300, 200), fill=0)

    def make_pdf(name: str, *, fill: float, stroke: float, tr: int, label: str, form_start: bytes = b"") -> Path:
        path = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            img = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=360,
                Height=300,
            )
            fonts = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            gs = Dictionary(GS=Dictionary(ca=fill, CA=stroke), Reset=Dictionary(ca=1, CA=1))
            form = pdf.make_stream(
                form_start + f" BT /F1 15 Tf 26 375 Td {tr} Tr ({label}) Tj ET".encode(),
                Type=Name.XObject,
                Subtype=Name.Form,
                BBox=Array([0, 0, 400, 600]),
            )
            form.Resources = Dictionary(Font=fonts, ExtGState=gs)
            form.Group = Dictionary(S=Name.Transparency, CS=Name.DeviceRGB)
            p.Resources = Dictionary(XObject=Dictionary(Im=img, Fm=form), ExtGState=gs, Font=fonts)
            p.Contents = pdf.make_stream(b"q 360 0 0 300 20 150 cm /Im Do Q q /GS gs /Fm Do Q")
            pdf.save(path)
        return path

    # 1. Outer /ca 1 /CA 0 invoking a Transparency Group with `1 Tr (VISIBLE) Tj` MUST preserve VISIBLE pixels & text.
    visible_pdf = make_pdf("group_stroke_only", fill=1, stroke=0, tr=1, label="VISIBLE")
    src = next(iter_pages(visible_pdf))
    assert src.source is not None and not src.source.has_text
    out_vis = tmp_path / "group_stroke_only_out.pdf"
    pg = Page(
        "p0001",
        *src.image.size,
        [Line((70, 540, 665, 653), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=src.source,
    )
    assert write_searchable_pdf([pg], tmp_path, out_vis) == 1
    with closing(pdfium.PdfDocument(visible_pdf)) as d_in, closing(pdfium.PdfDocument(out_vis)) as d_out:
        raw = np.asarray(d_in[0].render(scale=2).to_pil().convert("RGB"))
        got = np.asarray(d_out[0].render(scale=2).to_pil().convert("RGB"))
        txt = d_out[0].get_textpage().get_text_bounded()
    assert int(np.any(raw != got, axis=-1).sum()) == 0
    assert "VISIBLE" in txt and "REAL SCAN" in txt

    # 2. Outer /ca 0 invoking a Transparency Group (even with /Reset gs or outer CA=1) strips stale text cleanly.
    for name, stroke, form_start in (
        ("group_zero", 0, b""),
        ("group_inner_reset", 0, b"/Reset gs"),
        ("group_fill_zero_stroke_opaque", 1, b""),
    ):
        hidden_pdf = make_pdf(
            name, fill=0, stroke=stroke, tr=0, label="STALE OLD OCR OF EARLIER EDITION", form_start=form_start
        )
        src_h = next(iter_pages(hidden_pdf))
        assert src_h.source is not None and not src_h.source.has_text
        out_h = tmp_path / f"{name}_out.pdf"
        pg_h = Page(
            "p0001",
            *src_h.image.size,
            [Line((70, 540, 665, 653), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=src_h.source,
        )
        assert write_searchable_pdf([pg_h], tmp_path, out_h) == 1
        with closing(pdfium.PdfDocument(hidden_pdf)) as d_in, closing(pdfium.PdfDocument(out_h)) as d_out:
            raw = np.asarray(d_in[0].render(scale=2).to_pil().convert("RGB"))
            got = np.asarray(d_out[0].render(scale=2).to_pil().convert("RGB"))
            txt = d_out[0].get_textpage().get_text_bounded()
        assert int(np.any(raw != got, axis=-1).sum()) == 0
        assert "STALE" not in txt and "REAL SCAN" in txt


def test_plain_forms_under_zero_fill_alpha_are_not_pruned_as_invisible(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.searchable_pdf import _visible_text_boxes
    from waraqa.book.source import _visible_text_char_count, iter_pages

    def make_case(name: str, *, group: bool, fill: float, stroke: float, tr: int, form_start: bytes = b"") -> Path:
        path = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            fonts = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            gs = Dictionary(GS=Dictionary(ca=fill, CA=stroke), Reset=Dictionary(ca=1, CA=1))
            form = pdf.make_stream(
                form_start + f" BT /F1 15 Tf 26 375 Td {tr} Tr (VISIBLE DIGITAL BODY TEXT HERE) Tj ET".encode(),
                Type=Name.XObject,
                Subtype=Name.Form,
                BBox=Array([0, 0, 400, 600]),
            )
            form.Resources = Dictionary(Font=fonts, ExtGState=gs)
            if group:
                form.Group = Dictionary(S=Name.Transparency, CS=Name.DeviceRGB)
            p.Resources = Dictionary(XObject=Dictionary(Fm=form), ExtGState=gs, Font=fonts)
            p.Contents = pdf.make_stream(b"q /GS gs /Fm Do Q")
            pdf.save(path)
        return path

    # Plain forms that restore opacity or paint opaque strokes under ca=0 are visible digital text.
    for name, kwargs in (
        ("plain_override", {"group": False, "fill": 0, "stroke": 0, "tr": 0, "form_start": b"/Reset gs"}),
        ("plain_stroke", {"group": False, "fill": 0, "stroke": 1, "tr": 1}),
        ("group_stroke_alpha", {"group": True, "fill": 1, "stroke": 0, "tr": 1}),
    ):
        pdf_path = make_case(name, **kwargs)
        src = next(iter_pages(pdf_path))
        assert src.source is not None and src.source.has_text is True, f"{name} should be digital"
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            assert _visible_text_char_count(doc[0]) == 26
        assert len(_visible_text_boxes(str(pdf_path), 0)) == 5

    # Transparency groups entered with ca=0 composite invisibly even with internal /Reset gs or outer CA=1.
    for name, kwargs in (
        ("group_zero", {"group": True, "fill": 0, "stroke": 0, "tr": 0}),
        ("group_inner_reset", {"group": True, "fill": 0, "stroke": 0, "tr": 0, "form_start": b"/Reset gs"}),
        ("group_fill_zero_stroke_opaque", {"group": True, "fill": 0, "stroke": 1, "tr": 0}),
    ):
        pdf_path = make_case(name, **kwargs)
        src = next(iter_pages(pdf_path))
        assert src.source is not None and src.source.has_text is False, f"{name} should stay invisible"
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            assert _visible_text_char_count(doc[0]) == 0
        assert _visible_text_boxes(str(pdf_path), 0) == []


def test_complex_clip_paths_and_text_clips_do_not_suppress_ocr_or_leak_stale_text(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import _visible_text_boxes, write_searchable_pdf
    from waraqa.book.source import _visible_text_char_count, iter_pages

    scan_img = Image.new("L", (360, 300), 255)
    ImageDraw.Draw(scan_img).text((5, 45), "REAL SCAN", 0, font=ImageFont.load_default(size=38))

    cases = [
        ("page_rect", b"0 0 50 50 re W n @", (0, 0, 400, 600), "STALE OLD OCR OF EARLIER EDITION", 0),
        ("form_bbox", b"/Fm Do", (0, 0, 50, 50), "STALE OLD OCR OF EARLIER EDITION", 0),
        ("triangle", b"0 0 m 400 0 l 400 390 l h W n @", (0, 0, 400, 600), "STALE OLD OCR OF EARLIER EDITION", 0),
        (
            "disjoint",
            b"0 0 400 50 re 0 500 400 50 re W n @",
            (0, 0, 400, 600),
            "STALE OLD OCR OF EARLIER EDITION",
            0,
        ),
        (
            "hole",
            b"0 0 400 600 re 10 300 350 100 re W* n @",
            (0, 0, 400, 600),
            "STALE OLD OCR OF EARLIER EDITION",
            0,
        ),
        (
            "clip_between_letters",
            b"35.8 373 0.2 16 re W n @",
            (0, 0, 400, 600),
            "STALE OLD OCR OF EARLIER EDITION",
            0,
        ),
        ("left_edge", b"0 0 35 600 re W n @", (0, 0, 400, 600), "STALE OLD OCR OF EARLIER EDITION", 1),
        ("whitespace", b"0 0 50 600 re W n @", (0, 0, 400, 600), "       STALE OLD OCR OF EARLIER EDITION", 0),
        (
            "textclip",
            b"BT /F1 16 Tf 0 500 Td 7 Tr (WINDOW) Tj ET @",
            (0, 0, 400, 600),
            "STALE OLD OCR OF EARLIER EDITION",
            0,
        ),
    ]
    for name, ops, limits, label, expected_count in cases:
        src_pdf = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            im_obj = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=360,
                Height=300,
            )
            fonts = Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            text = f"BT /F1 15 Tf 26 375 Td 0 Tr ({label}) Tj ET".encode()
            form = pdf.make_stream(text, Type=Name.XObject, Subtype=Name.Form, BBox=Array(limits))
            form.Resources = Dictionary(Font=fonts)
            p.Resources = Dictionary(XObject=Dictionary(Im=im_obj, Fm=form), Font=fonts)
            p.Contents = pdf.make_stream(b"q 360 0 0 300 20 150 cm /Im Do Q q " + ops.replace(b"@", text) + b" Q")
            pdf.save(src_pdf)

        item = next(iter_pages(src_pdf))
        assert item.source is not None
        assert item.source.has_text is False, f"{name} must not suppress OCR"
        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            assert _visible_text_char_count(doc[0]) == expected_count, name
        boxes = _visible_text_boxes(str(src_pdf), 0)
        assert (len(boxes) == 1) if expected_count > 0 else (boxes == []), name

        out_pdf = tmp_path / f"{name}_out.pdf"
        pg = Page(
            "p0001",
            *item.image.size,
            [Line((70, 540, 665, 653), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=item.source,
        )
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as d_out:
            assert d_out[0].get_size() == (400.0, 600.0), name
            extracted = d_out[0].get_textpage().get_text_bounded().strip()
        assert extracted == "REAL SCAN", f"{name}: unexpected extracted text {extracted!r}"

    # Invisible (3 Tr) or fully clipped (0 Tr) OCR overlapping a clipped visible heading must not inflate count.
    for mode in (0, 3):
        ov_pdf = tmp_path / f"overlap_{mode}.pdf"
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            im_obj = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=360,
                Height=300,
            )
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                XObject=Dictionary(Im=im_obj),
            )
            visible = b"q 10 370 171 43 re W n BT /F1 22 Tf 26 375 Td (WIDE HEADING) Tj ET Q "
            ghost = f"q BT /F1 12 Tf 26 375 Td {mode} Tr (STALE OLD OCR OF EARLIER EDITION) Tj ET Q".encode()
            if mode == 0:
                ghost = b"q 0 0 20 20 re W n " + ghost + b" Q"
            p.Contents = pdf.make_stream(b"q 360 0 0 300 20 150 cm /Im Do Q " + visible + ghost)
            pdf.save(ov_pdf)
        item = next(iter_pages(ov_pdf))
        assert item.source is not None and item.source.has_text is False
        with closing(pdfium.PdfDocument(ov_pdf)) as doc:
            assert _visible_text_char_count(doc[0]) == 11
        out_ov = tmp_path / f"overlap_{mode}_out.pdf"
        pg_ov = Page(
            "p0001",
            *item.image.size,
            [Line((30, 500, 360, 565), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=item.source,
        )
        assert write_searchable_pdf([pg_ov], tmp_path, out_ov) == 1
        with closing(pdfium.PdfDocument(out_ov)) as d_out:
            txt = d_out[0].get_textpage().get_text_bounded()
        assert "STALE" not in txt and "REAL SCAN" in txt

    # Implicit page CropBox cropping (leading spaces inside CropBox, all ink outside) must trigger glyph checks.
    crop_pdf = tmp_path / "implicit_crop.pdf"
    with pikepdf.Pdf.new() as pdf:
        p = pdf.add_blank_page(page_size=(840, 660))
        p.CropBox = Array([0, 0, 400, 600])
        im_obj = pdf.make_stream(
            scan_img.tobytes(),
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=360,
            Height=300,
        )
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            XObject=Dictionary(Im=im_obj),
        )
        p.Contents = pdf.make_stream(
            b"q 360 0 0 300 20 150 cm /Im Do Q BT /F1 16 Tf 390 375 Td (     STALE OLD OCR OF EARLIER EDITION) Tj ET"
        )
        pdf.save(crop_pdf)
    crop_item = next(iter_pages(crop_pdf))
    assert crop_item.source is not None and crop_item.source.has_text is False
    with closing(pdfium.PdfDocument(crop_pdf)) as doc:
        assert _visible_text_char_count(doc[0]) == 0
    out_crop = tmp_path / "implicit_crop_out.pdf"
    pg_crop = Page(
        "p0001",
        *crop_item.image.size,
        [Line((30, 500, 360, 565), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=crop_item.source,
    )
    assert write_searchable_pdf([pg_crop], tmp_path, out_crop) == 1
    with closing(pdfium.PdfDocument(out_crop)) as d_out:
        assert d_out[0].get_textpage().get_text_bounded().strip() == "REAL SCAN"

    # Visible 4-6 Tr clipping headings must not mask clipped-out 0 Tr stale OCR text on the same page.
    for mode in (0, 4, 5, 6):
        heading = f"q BT /F1 24 Tf 50 510 Td {mode} Tr (HEADING) Tj ET Q ".encode()
        stale = b"q 0 0 40 40 re W n BT /F1 16 Tf 50 375 Td (STALE) Tj ET Q"
        for label, body, expect_heading in (
            (f"heading_{mode}", heading, True),
            (f"clipped_{mode}", heading + stale, False),
        ):
            m_pdf = tmp_path / f"{label}.pdf"
            with pikepdf.Pdf.new() as pdf:
                p = pdf.add_blank_page(page_size=(400, 600))
                im_obj = pdf.make_stream(
                    scan_img.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=360,
                    Height=300,
                )
                p.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                    XObject=Dictionary(Im=im_obj),
                )
                p.Contents = pdf.make_stream(b"q 360 0 0 300 20 150 cm /Im Do Q " + body)
                pdf.save(m_pdf)
            m_item = next(iter_pages(m_pdf))
            assert m_item.source is not None and m_item.source.has_text is False, label
            out_m = tmp_path / f"{label}_out.pdf"
            pg_m = Page(
                "p0001",
                *m_item.image.size,
                [Line((30, 500, 360, 565), "REAL SCAN", "REAL SCAN")],
                [0],
                [],
                [],
                source=m_item.source,
            )
            assert write_searchable_pdf([pg_m], tmp_path, out_m) == 1, label
            with closing(pdfium.PdfDocument(out_m)) as d_out:
                m_txt = d_out[0].get_textpage().get_text_bounded()
            assert "STALE" not in m_txt and "REAL SCAN" in m_txt, (label, m_txt)
            if expect_heading:
                assert "HEADING" in m_txt, (label, m_txt)


def test_heading_only_runs_do_not_flush_unanchored_assets_before_body_columns():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    boxes = [
        (650, 100, 1100, 140),
        (650, 300, 1100, 340),
        (650, 500, 1100, 540),
        (40, 100, 500, 140),
        (40, 200, 500, 240),
        (40, 480, 500, 520),
    ]
    texts = ["R1", "R2", "R3", "L1", "L2", "L3"]
    for label in ("picture", "table"):
        for what, extra in (
            ("none", []),
            ("center", [(450, 20, 740, 70)]),
            ("spanning", [(100, 30, 1100, 70)]),
        ):
            ts = texts + ["TITLE"] * len(extra)
            regions = [Region(label, (30, 260, 510, 340), score=0.9)] + [
                Region("section_header", box, score=0.9) for box in extra
            ]
            page = build_page(
                "p1",
                Image.new("L", (1200, 1600), 255),
                Detections(boxes + extra, ts, ts, set(), regions),
                _NoCouplets(),
            ).page
            html = BookRenderer().render([page])[0]
            assert html.index("L2") < html.index("<figure>") < html.index("L3"), (label, what, html)
            if extra:
                assert html.index("TITLE") < html.index("R1") < html.index("<figure>"), (label, what, html)
            if label == "table":
                page.assets[0].cells = [["CELL"]]
                expected_lines = (["TITLE"] if extra else []) + ["R1", "R2", "R3", "L1", "L2", "CELL", "L3"]
                assert page.text.splitlines() == expected_lines, (what, page.text)
                table_html = BookRenderer().render([page])[0]
                assert table_html.index("L2") < table_html.index("<table>") < table_html.index("L3"), (what, table_html)


def test_inline_tables_and_figures_stay_in_their_owning_vertical_section():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    for side in ("right", "left"):
        for label in ("table", "picture"):
            boxes: list[tuple[int, int, int, int]] = []
            texts: list[str] = []
            regions: list[Region] = []
            for n, offset in enumerate((0, 600)):
                boxes.append((100, 25 + offset, 1100, 70 + offset))
                texts.append(f"HEAD{n}")
                regions.append(Region("section_header", boxes[-1], score=0.9))
                for x, col in ((680, "R"), (40, "L")):
                    for y in (100, 240, 380):
                        boxes.append((x, offset + y, x + 450, offset + y + 40))
                        texts.append(f"{col}{n}-{y}")
            x = 680 if side == "right" else 40
            boxes.append((x, 460, x + 450, 500))
            texts.append("CELL")
            regions.append(Region(label, (x - 5, 450, x + 455, 510), score=0.9))
            page = build_page(
                "p1",
                Image.new("L", (1200, 1600), 255),
                Detections(boxes, texts, texts, set(), regions),
                _NoCouplets(),
            ).page
            ordered = [texts[i] for i in page.order]
            html = BookRenderer().render([page])[0]
            tag = "<table>" if label == "table" else "<figure>"
            if side == "right":
                assert ordered.index("R0-380") < ordered.index("CELL") < ordered.index("L0-100"), (label, ordered)
                assert html.index("R0-380") < html.index(tag) < html.index("L0-100") < html.index("HEAD1"), (
                    label,
                    html,
                )
            else:
                assert ordered.index("L0-380") < ordered.index("CELL") < ordered.index("HEAD1"), (label, ordered)
                assert html.index("L0-380") < html.index(tag) < html.index("HEAD1"), (label, html)


def test_staggered_middle_column_retained_when_outer_columns_align():
    from waraqa.book.page import Role
    from waraqa.book.rules import order_page

    texts = [f"{col}{i}" for col in ("R", "M", "L") for i in range(1, 6)]
    for delta in (0, 1, 5, 10, 11, 15, 30, 40, 80):
        boxes = [
            (x, y + offset, x + 250, y + offset + 30)
            for x, offset in ((700, 0), (380, 40), (60, delta))
            for y in (40, 160, 280, 400, 520)
        ]
        order = order_page(boxes, texts, 1000, 1400, [Role.BODY] * 15)
        assert [texts[i] for i in order] == texts, (delta, [texts[i] for i in order])


def test_visible_text_analysis_falls_back_when_pdfium_lacks_get_text_object(tmp_path: Path, monkeypatch):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    real_pdfium_c = src_mod.pdfium_c

    class _CompatPdfiumC:
        def __getattr__(self, name: str):
            if name == "FPDFText_GetTextObject":
                raise AttributeError(name)
            return getattr(real_pdfium_c, name)

    # 1. Clipped visible heading alone + with overlapping invisible OCR.
    pdf_path = tmp_path / "clipped_compat.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"q 10 370 171 43 re W n BT /F1 22 Tf 26 375 Td (WIDE HEADING) Tj ET Q "
            b"BT /F1 18 Tf 26 375 Td 3 Tr (INVISIBLE STALE OCR) Tj ET"
        )
        doc.save(pdf_path)

    # 2. Partially clipped heading (right half only) with overlapping invisible text.
    part_path = tmp_path / "partial_compat.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"q 95 370 110 43 re W n BT /F1 22 Tf 26 375 Td (WIDE HEADING) Tj ET Q "
            b"BT /F1 18 Tf 95 375 Td 3 Tr (INVISIBLE OVERLAP) Tj ET"
        )
        doc.save(part_path)

    with closing(pdfium.PdfDocument(pdf_path)) as d1, closing(pdfium.PdfDocument(part_path)) as d2:
        expected_full = src_mod._visible_text_char_count(d1[0])
        expected_part = src_mod._visible_text_char_count(d2[0])

    monkeypatch.setattr(src_mod, "pdfium_c", _CompatPdfiumC())
    item = next(src_mod.iter_pages(pdf_path))
    assert item.source is not None and not item.source.has_text
    with closing(pdfium.PdfDocument(pdf_path)) as d1, closing(pdfium.PdfDocument(part_path)) as d2:
        assert src_mod._visible_text_char_count(d1[0]) == expected_full == 11
        assert src_mod._visible_text_char_count(d2[0]) == expected_part
        assert 0 < expected_part < 11


def test_text_covered_by_later_opaque_scan_or_path_does_not_suppress_fresh_ocr(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book import source as src_mod
    from waraqa.book.searchable_pdf import write_searchable_pdf

    for full in (True, False):
        w, h = 400, (600 if full else 300)
        image = Image.new("L", (w, h), 255)
        ImageDraw.Draw(image).text((25, 200 if full else 50), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
        ys, xs = np.nonzero(np.asarray(image) < 150)
        top = 0 if full else 150
        box = (int(xs.min()), int(ys.min()) + top, int(xs.max()) + 1, int(ys.max()) + top + 1)

        for mode in ("behind", "behind-short", "visible"):
            pdf_path = tmp_path / f"{'full' if full else 'part'}_{mode}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                im_stream = doc.make_stream(
                    image.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=w,
                    Height=h,
                )
                p.Resources = Dictionary(
                    XObject=Dictionary(Im=im_stream),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                display = f"q 400 0 0 {h} 0 {top} cm /Im Do Q ".encode()
                stale = "STALE" if mode == "behind-short" else "STALE OLD OCR OF EARLIER EDITION"
                fill = f"q BT /F1 19 Tf 25 371 Td 0 Tr ({stale}) Tj ET Q ".encode()
                p.Contents = doc.make_stream(display + fill if mode == "visible" else fill + display)
                doc.save(pdf_path)

            item = next(src_mod.iter_pages(pdf_path))
            with closing(pdfium.PdfDocument(pdf_path)) as d:
                vis_count = src_mod._visible_text_char_count(d[0])
            line = Line(tuple(round(c * item.source.scale) for c in box), "REAL SCAN", "REAL SCAN")
            pg = Page("p0001", *item.image.size, [line], [0], [], [], source=item.source)
            out_pdf = tmp_path / f"{pdf_path.stem}_out.pdf"
            written = write_searchable_pdf([pg], tmp_path, out_pdf)

            if mode == "visible":
                assert vis_count == 27
                assert item.source.has_text is (not full)
                assert written == (1 if full else 0)
            else:
                assert vis_count == 0
                assert item.source.has_text is False
                assert written == 1
                with closing(pdfium.PdfDocument(out_pdf)) as out_doc:
                    extracted = out_doc[0].get_textpage().get_text_bounded().strip()
                assert extracted == "REAL SCAN"

    # Opaque vector path painted after normal 0 Tr text also hides it cleanly.
    path_cover = tmp_path / "path_cover.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"BT /F1 18 Tf 25 370 Td 0 Tr (HIDDEN BEHIND OPAQUE RECTANGLE) Tj ET 1 1 1 rg 0 340 400 80 re f"
        )
        doc.save(path_cover)
    with closing(pdfium.PdfDocument(path_cover)) as d:
        assert src_mod._visible_text_char_count(d[0]) == 0
        assert src_mod._has_unstripped_invisible_text(d[0]) is True


def test_adjacent_tables_and_figures_across_section_heading_do_not_merge():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    for label in ("table", "picture"):
        for x in (40, 680):
            boxes: list[tuple[int, int, int, int]] = []
            texts: list[str] = []
            regions: list[Region] = []
            for n, t in enumerate((0, 600)):
                boxes.append((100, 25 + t, 1100, 70 + t))
                texts.append(f"HEAD{n}")
                regions.append(Region("section_header", boxes[-1], score=0.9))
                for col_x, tag in ((680, "R"), (40, "L")):
                    for y in (145, 240, 380):
                        boxes.append((col_x, t + y, col_x + 450, t + y + 40))
                        texts.append(f"{tag}{n}-{y}")
            for idx, y in enumerate((535, 685)):
                boxes.append((x, y, x + 400, y + 40))
                texts.append(f"CELL{idx}")
                regions.append(Region(label, (x - 2, y - 3, x + 420, y + 43), score=0.9))
            pg = build_page(
                "p1",
                Image.new("L", (1200, 1600), 255),
                Detections(boxes, texts, texts, set(), regions),
                _NoCouplets(),
            ).page
            if label == "table":
                for k, a in enumerate(pg.assets):
                    if not a.cells:
                        a.cells = [[f"CELL{k}"]]
                tokens = pg.text.split()
                assert tokens.index("CELL0") < tokens.index("HEAD1") < tokens.index("CELL1"), (label, x, tokens)
            html = BookRenderer().render([pg])[0]
            h1_pos = html.index("HEAD1")
            if label == "table":
                assert html.index("CELL0") < h1_pos < html.index("CELL1"), (label, x, html)
            else:
                first_fig = html.index("<figure>")
                second_fig = html.index("<figure>", first_fig + 1)
                assert first_fig < h1_pos < second_fig, (label, x, html)


def test_unanchored_asset_below_next_heading_stays_in_owning_section():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(label: str, assets: list[tuple[int, int]], title: tuple[int, int]):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        for n, t in enumerate((0, 600)):
            boxes.append((title[0], 25 + t, title[1], 70 + t))
            texts.append(f"HEAD{n}")
            regions.append(Region("section_header", boxes[-1], score=0.9))
            for col_x, tag in ((680, "R"), (40, "L")):
                for y in (145, 240, 380):
                    boxes.append((col_x, t + y, col_x + 450, t + y + 40))
                    texts.append(f"{tag}{n}-{y}")
        for x, y in assets:
            regions.append(Region(label, (x - 2, y - 3, x + 420, y + 43), score=0.9))
        pg = build_page(
            "p1",
            Image.new("L", (1200, 1600), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        if label == "table":
            for k, a in enumerate(pg.assets):
                a.cells = [[f"CELL{k}"]]
        html = BookRenderer().render([pg])[0]
        return pg.text.split(), html

    for label in ("table", "picture"):
        for title in ((100, 1100), (530, 660)):
            # Right-column unanchored asset between HEAD1 and R1-145 must appear after HEAD1 and before R1-145.
            tokens, html = _run_case(label, [(680, 685)], title)
            if label == "table":
                assert tokens.index("HEAD1") < tokens.index("CELL0") < tokens.index("R1-145"), (title, tokens)
                assert html.index("HEAD1") < html.index("CELL0") < html.index("R1-145"), (title, html)
            else:
                assert html.index("HEAD1") < html.index("<figure>") < html.index("R1-145"), (title, html)

            # Left-column unanchored asset between HEAD1 and L1-145 must appear after R1-380 and before L1-145.
            tokens, html = _run_case(label, [(40, 685)], title)
            if label == "table":
                assert tokens.index("HEAD1") < tokens.index("R1-380") < tokens.index("CELL0") < tokens.index("L1-145")
                assert html.index("HEAD1") < html.index("R1-380") < html.index("CELL0") < html.index("L1-145")
            else:
                assert html.index("HEAD1") < html.index("R1-380") < html.index("<figure>") < html.index("L1-145")

        # Two unanchored right-column assets across HEAD1 must land in their respective sections.
        tokens, html = _run_case(label, [(680, 535), (680, 685)], (100, 1100))
        if label == "table":
            assert tokens.index("R0-380") < tokens.index("CELL0") < tokens.index("L0-145")
            assert tokens.index("HEAD1") < tokens.index("CELL1") < tokens.index("R1-145")
            assert html.index("R0-380") < html.index("CELL0") < html.index("L0-145")
            assert html.index("HEAD1") < html.index("CELL1") < html.index("R1-145")
        else:
            f0 = html.index("<figure>")
            f1 = html.index("<figure>", f0 + 1)
            assert html.index("R0-380") < f0 < html.index("L0-145")
            assert html.index("HEAD1") < f1 < html.index("R1-145")


def test_staggered_middle_column_tolerates_isolated_blank_row():
    from waraqa.book.rules import order_page

    for gap in (None, 1, 2, 3, 4, 5):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        for x, offset, col in ((700, 0, "R"), (380, 40, "M"), (60, 0, "L")):
            for i, y in enumerate((40, 160, 280, 400, 520), 1):
                if col == "M" and i == gap:
                    continue
                boxes.append((x, y + offset, x + 250, y + offset + 30))
                texts.append(f"{col}{i}")
        order = order_page(boxes, texts, 1000, 1400, [Role.BODY] * len(boxes))
        assert [texts[i] for i in order] == texts, (gap, [texts[i] for i in order])


def test_benchmark_pages_rejects_hard_linked_duplicate_predictions(tmp_path: Path, capsys):
    import os

    from eval import benchmark

    pages = [
        Page(
            f"p{i:04d}",
            400,
            600,
            [Line((10, 10, 300, 40), "نص واحد", "")],
            [0],
            [],
            [],
            source_name=src,
            image_path=f"{src}.png",
        )
        for i, src in enumerate(("a", "b"), 1)
    ]
    out = tmp_path / "out"
    build_outputs(pages, out, "title")
    truth = tmp_path / "truth"
    truth.mkdir()
    for name in ("a", "b"):
        (truth / f"{name}.txt").write_text("نص واحد\n", encoding="utf-8")

    first = out / "pages" / "p0001.json"
    second = out / "pages" / "p0002.json"
    assert benchmark.main(["pages", "--pred-dir", str(out), "--truth-dir", str(truth)]) == 0

    second.unlink()
    second.symlink_to(first.name)
    assert benchmark.main(["pages", "--pred-dir", str(out), "--truth-dir", str(truth)]) == 1
    assert "Duplicate prediction mappings" in capsys.readouterr().err

    second.unlink()
    os.link(first, second)
    assert benchmark.main(["pages", "--pred-dir", str(out), "--truth-dir", str(truth)]) == 1
    assert "Duplicate prediction mappings" in capsys.readouterr().err


def test_visible_text_coverage_grid_avoids_quadratic_intersection_scans(tmp_path: Path, monkeypatch):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    pdf_path = tmp_path / "margin_art.pdf"
    n = 400
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(612, 792))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        text = "".join(f"BT /F1 5 Tf {65 + (i % 32) * 14} {100 + 10 * (i // 32)} Td (ab) Tj ET " for i in range(n))
        art = "".join(f"{5 if i % 2 == 0 else 580} {20 + (i % 740)} 8 1 re f " for i in range(n))
        p.Contents = doc.make_stream((text + art).encode())
        doc.save(pdf_path)

    calls = 0
    orig_intersect = src_mod._intersect_rects

    def counting_intersect(a, b):
        nonlocal calls
        calls += 1
        return orig_intersect(a, b)

    monkeypatch.setattr(src_mod, "_intersect_rects", counting_intersect)
    with closing(pdfium.PdfDocument(pdf_path)) as doc:
        assert src_mod._visible_text_char_count(doc[0]) == 2 * n
    # Only object clipping calls occur; never N*N = 160,000 text-vs-margin-art checks.
    assert calls < 10 * n, f"expected O(N) rect checks, got {calls}"


def test_white_on_white_text_is_invisible_while_white_on_dark_stays_visible(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book import source as src_mod
    from waraqa.book.searchable_pdf import write_searchable_pdf

    def _run(name: str, extra_ops: bytes, height: int = 300):
        image = Image.new("L", (400, height), 255)
        top = (600 - height) // 2
        ImageDraw.Draw(image).text((25, 200 - top), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
        ys, xs = np.nonzero(np.asarray(image) < 150)
        box = (int(xs.min()), int(ys.min()) + top, int(xs.max()) + 1, int(ys.max()) + top + 1)
        pdf_path = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            im_stream = doc.make_stream(
                image.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=height,
            )
            p.Resources = Dictionary(
                XObject=Dictionary(Im=im_stream),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            display = f"q 400 0 0 {height} 0 {top} cm /Im Do Q ".encode()
            p.Contents = doc.make_stream(display + extra_ops)
            doc.save(pdf_path)
        item = next(src_mod.iter_pages(pdf_path))
        with closing(pdfium.PdfDocument(pdf_path)) as d:
            vis_count, _, residual = src_mod._analyze_visible_text(d[0])
        line = Line(tuple(round(c * item.source.scale) for c in box), "REAL SCAN", "REAL SCAN")
        pg = Page("p0001", *item.image.size, [line], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"{name}_out.pdf"
        written = write_searchable_pdf([pg], tmp_path, out_pdf)
        out_txt = ""
        if written:
            with closing(pdfium.PdfDocument(out_pdf)) as out_doc:
                out_txt = out_doc[0].get_textpage().get_text_bounded().strip()
        return vis_count, residual, item.source.has_text, written, out_txt

    white_txt = b"q 1 g BT /F1 19 Tf 25 520 Td 0 Tr (STALE OLD OCR OF EARLIER EDITION) Tj ET Q "
    # 1. White text on white margin (half-page & full-page) must be treated as invisible and stripped.
    assert _run("white_part", white_txt, height=300) == (0, True, False, 1, "REAL SCAN")
    assert _run("white_full", white_txt, height=600) == (0, True, False, 1, "REAL SCAN")
    # 2. White text over a dark background banner remains genuinely visible.
    dark_bg = b"q 0 g 0 510 400 50 re f Q "
    assert _run("white_on_dark", dark_bg + white_txt, height=300) == (27, False, True, 0, "")


def test_spaced_visible_labels_in_single_text_object_do_not_suppress_middle_ocr(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book import source as src_mod
    from waraqa.book.searchable_pdf import write_searchable_pdf

    image = Image.new("L", (400, 600), 255)
    ImageDraw.Draw(image).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
    ys, xs = np.nonzero(np.asarray(image) < 150)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    for tag, contents in (
        ("tj", b"q 0 g BT /F1 19 Tf 5 371 Td 0 Tr [(X) -11300 (Y)] TJ ET Q "),
        ("spaces", b"q 0 g BT /F1 19 Tf 5 371 Td 0 Tr (X" + b" " * 40 + b"Y) Tj ET Q "),
        (
            "clipped_tj",
            b"q 0 360 25 35 re 225 360 30 35 re W n 0 g BT /F1 19 Tf 5 371 Td 0 Tr [(X) -11300 (Y)] TJ ET Q ",
        ),
    ):
        pdf_path = tmp_path / f"{tag}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            im_stream = doc.make_stream(
                image.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=600,
            )
            p.Resources = Dictionary(
                XObject=Dictionary(Im=im_stream),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            p.Contents = doc.make_stream(b"q 400 0 0 600 0 0 cm /Im Do Q " + contents)
            doc.save(pdf_path)

        with closing(pdfium.PdfDocument(pdf_path)) as d:
            cnt, boxes = src_mod._visible_text_stats(d[0])
        assert cnt == 2, tag
        assert len(boxes) == 2, (tag, boxes)
        item = next(src_mod.iter_pages(pdf_path))
        line = Line(tuple(round(c * item.source.scale) for c in box), "REAL SCAN", "REAL SCAN")
        pg = Page("p0001", *item.image.size, [line], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"{tag}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as out_doc:
            extracted = out_doc[0].get_textpage().get_text_bounded()
        assert "REAL SCAN" in extracted and "X" in extracted and "Y" in extracted, (tag, extracted)


def test_table_only_sections_and_unhinted_separators_keep_blocks_in_owning_section():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run(label: str, *, only_table: bool, heads: bool):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        for k, t in enumerate((0, 600)):
            y_off = 430 if only_table and k == 0 else 0
            boxes.append((100, 25 + t + y_off, 1100, 70 + t + y_off))
            texts.append(f"HEAD{k}")
            if heads:
                regions.append(Region("section_header", boxes[-1], score=0.9))
            if only_table and k == 0:
                continue
            for x, tag in ((680, "R"), (40, "L")):
                for y in (145, 240, 380):
                    boxes.append((x, t + y, x + 450, t + y + 40))
                    texts.append(f"{tag}{k}-{y}")
        for j, y in enumerate((535, 685)):
            boxes.append((680, y, 1080, y + 40))
            texts.append(f"CELL{j}")
            regions.append(Region(label, (678, y - 3, 1100, y + 43), score=0.9))
        pg = build_page(
            "p1",
            Image.new("L", (1200, 1600), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        if label == "table":
            for i, a in enumerate(pg.assets):
                if not a.cells:
                    a.cells = [[f"CELL{i}"]]
        html = BookRenderer().render([pg])[0]
        return pg.text.split(), html

    for label in ("table", "picture"):
        # 1. Table/picture-only first section between two headings.
        tokens, html = _run(label, only_table=True, heads=True)
        if label == "table":
            assert tokens.index("HEAD0") < tokens.index("CELL0") < tokens.index("HEAD1") < tokens.index("CELL1")
            assert html.index("HEAD0") < html.index("CELL0") < html.index("HEAD1") < html.index("CELL1")
        else:
            f0 = html.index("<figure>")
            f1 = html.index("<figure>", f0 + 1)
            assert html.index("HEAD0") < f0 < html.index("HEAD1") < f1

        # 2. Unhinted full-width spanning separators with prose columns.
        tokens, html = _run(label, only_table=False, heads=False)
        if label == "table":
            assert tokens.index("R0-380") < tokens.index("CELL0") < tokens.index("L0-145") < tokens.index("HEAD1")
            assert tokens.index("HEAD1") < tokens.index("CELL1") < tokens.index("R1-145")
        else:
            f0 = html.index("<figure>")
            f1 = html.index("<figure>", f0 + 1)
            assert html.index("R0-380") < f0 < html.index("L0-145") < html.index("HEAD1")
            assert html.index("HEAD1") < f1 < html.index("R1-145")


def test_spread_facing_page_preserves_unanchored_asset_section_boundaries():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    shift = 1200
    for label in ("table", "picture"):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        for k, t in enumerate((0, 600)):
            boxes.append((shift + 100, 25 + t, shift + 1100, 70 + t))
            texts.append(f"HEAD{k}")
            regions.append(Region("section_header", boxes[-1], score=0.9))
            for x, tag in ((680, "R"), (40, "L")):
                for y in (145, 240, 380):
                    boxes.append((shift + x, t + y, shift + x + 450, t + y + 40))
                    texts.append(f"{tag}{k}-{y}")
        for y in (145, 240, 380, 780, 910):
            boxes.append((70, y, 1050, y + 40))
            texts.append(f"NEXT-{y}")
        for y in (535, 685):
            regions.append(Region(label, (shift + 678, y - 3, shift + 1100, y + 43), score=0.9))

        pg = build_page(
            "p1",
            Image.new("L", (2400, 1600), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        if label == "table":
            for i, a in enumerate(pg.assets):
                a.cells = [[f"CELL{i}"]]
            tokens = pg.text.split()
            assert tokens.index("R0-380") < tokens.index("CELL0") < tokens.index("L0-145") < tokens.index("HEAD1")
            assert tokens.index("HEAD1") < tokens.index("CELL1") < tokens.index("R1-145") < tokens.index("NEXT-145")
        html = BookRenderer().render([pg])[0]
        if label == "table":
            assert html.index("R0-380") < html.index("CELL0") < html.index("L0-145") < html.index("HEAD1")
            assert html.index("HEAD1") < html.index("CELL1") < html.index("R1-145") < html.index("NEXT-145")
        else:
            f0 = html.index("<figure>")
            f1 = html.index("<figure>", f0 + 1)
            assert html.index("R0-380") < f0 < html.index("L0-145") < html.index("HEAD1")
            assert html.index("HEAD1") < f1 < html.index("R1-145") < html.index("NEXT-145")


def test_narrow_gutter_headings_rejected_across_mixed_section_lengths():
    for lens in ((2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 1, 2), (1, 1, 2, 2), (2, 2, 1, 2), (1, 1, 1, 1)):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        for n, count in enumerate(lens):
            base = 30 + n * 330
            boxes.append((470, base, 530, base + 32))
            texts.append(f"HEAD{n}")
            for x0, x1, y, col in ((540, 900, base + 70, "R"), (100, 460, base + 110, "L")):
                for j in range(count):
                    boxes.append((x0, y + 100 * j, x1, y + 100 * j + 30))
                    texts.append(f"{col}{n}-{j}")
        order = rules.layout(boxes, texts, 1000, 1480, hints={}).order
        assert order == list(range(len(boxes))), (lens, [texts[i] for i in order])


def test_short_equal_width_staggered_middle_column_survives_isolated_blank_row():
    from waraqa.book.rules import order_page

    for n in (3, 4, 5, 6):
        for gap in (None, *range(1, n + 1)):
            boxes: list[tuple[int, int, int, int]] = []
            texts: list[str] = []
            for x, offset, col in ((700, 0, "R"), (380, 40, "M"), (60, 0, "L")):
                for i, y in enumerate(range(40, 40 + 120 * n, 120), 1):
                    if col == "M" and i == gap:
                        continue
                    boxes.append((x, y + offset, x + 250, y + offset + 30))
                    texts.append(f"{col}{i}")
            order = order_page(boxes, texts, 1000, 1400, [Role.BODY] * len(boxes))
            assert [texts[i] for i in order] == texts, (n, gap, [texts[i] for i in order])


def test_unequal_length_comparable_width_staggered_middle_column_preserves_order():
    from waraqa.book.rules import order_page

    for n in (5, 7, 10):
        for rows in (
            range(1, n - 1),
            range(3, n + 1),
            range(2, n),
            [i for i in range(1, n + 1) if i not in (3, 5)],
            range(1, n + 3),
        ):
            boxes: list[tuple[int, int, int, int]] = []
            texts: list[str] = []
            for x, offset, col in ((700, 0, "R"), (380, 40, "M"), (60, 0, "L")):
                for i in rows if col == "M" else range(1, n + 1):
                    y = 40 + (i - 1) * 120 + offset
                    boxes.append((x, y, x + 250, y + 30))
                    texts.append(f"{col}{i}")
            order = order_page(boxes, texts, 1000, 1600, [Role.BODY] * len(boxes))
            assert [texts[i] for i in order] == texts, (n, list(rows), [texts[i] for i in order])


def test_unanchored_spread_assets_stay_on_their_own_leaf():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    size = (2400, 1600)
    for label in ("picture", "table"):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        for x0, x1, side in ((1350, 2280, "RIGHT"), (100, 520, "LEFT")):
            for y in (115, 295, 490, 690, 920):
                boxes.append((x0, y, x1, y + 40))
                texts.append(f"{side}{y}")
        regions = [
            Region(label, (630, 205, 995, 445), score=0.97),  # left leaf, disjoint x from LEFT prose
            Region(label, (1400, 1020, 2100, 1200), score=0.97),  # right leaf bottom
        ]
        pg = build_page(
            "p1",
            Image.new("L", size, 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        if label == "table":
            for a in pg.assets:
                a.cells = [["RIGHT_TBL" if a.box[0] > 1200 else "LEFT_TBL"]]
            tokens = pg.text.split()
            assert tokens.index("RIGHT920") < tokens.index("RIGHT_TBL") < tokens.index("LEFT115")
            assert tokens.index("LEFT115") < tokens.index("LEFT_TBL") < tokens.index("LEFT295")
        html = BookRenderer().render([pg])[0]
        if label == "table":
            assert html.index("RIGHT920") < html.index("RIGHT_TBL") < html.index("LEFT115")
            assert html.index("LEFT115") < html.index("LEFT_TBL") < html.index("LEFT295")
        else:
            f0 = html.index("<figure>")
            f1 = html.index("<figure>", f0 + 1)
            assert html.index("RIGHT920") < f0 < html.index("LEFT115")
            assert html.index("LEFT115") < f1 < html.index("LEFT295")


def test_unanchored_asset_between_narrow_centered_headings_stays_in_its_section():
    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    for spread in (False, True):
        shift = 1200 if spread else 0
        size = (2400 if spread else 1200, 1600)
        for label in ("table", "picture"):
            boxes: list[tuple[int, int, int, int]] = []
            texts: list[str] = []
            regions: list[Region] = []
            for k, y0 in enumerate((455, 625)):
                box = (shift + 530, y0, shift + 660, y0 + 45)
                boxes.append(box)
                texts.append(f"HEAD{k}")
                regions.append(Region("section_header", box, score=0.9))
            for x, tag in ((680, "R"), (40, "L")):
                for y in (745, 840, 980):
                    boxes.append((shift + x, y, shift + x + 450, y + 40))
                    texts.append(f"{tag}1-{y}")
            if spread:
                for y in (145, 240, 380, 780, 910):
                    boxes.append((70, y, 1050, y + 40))
                    texts.append(f"NEXT-{y}")
            for y in (535, 685):
                regions.append(Region(label, (shift + 678, y - 3, shift + 1100, y + 43), score=0.9))

            pg = build_page(
                "p1",
                Image.new("L", size, 255),
                Detections(boxes, texts, texts, set(), regions),
                _NoCouplets(),
            ).page
            if label == "table":
                for i, a in enumerate(pg.assets):
                    a.cells = [[f"CELL{i}"]]
                tokens = pg.text.split()
                assert tokens.index("HEAD0") < tokens.index("CELL0") < tokens.index("HEAD1") < tokens.index("CELL1")
                assert tokens.index("CELL1") < tokens.index("R1-745")
            html = BookRenderer().render([pg])[0]
            if label == "table":
                assert html.index("HEAD0") < html.index("CELL0") < html.index("HEAD1") < html.index("CELL1")
                assert html.index("CELL1") < html.index("R1-745")
            else:
                f0 = html.index("<figure>")
                f1 = html.index("<figure>", f0 + 1)
                assert html.index("HEAD0") < f0 < html.index("HEAD1") < f1 < html.index("R1-745")


def test_long_margin_paths_and_nonoverlapping_white_labels_stay_linear(tmp_path: Path, monkeypatch):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    n = 600
    for kind in ("rules", "white"):
        pdf_path = tmp_path / f"{kind}_{n}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(612, 792))
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            )
            text = "".join(f"BT /F1 5 Tf {65 + (i % 32) * 14} {100 + 10 * (i // 32)} Td (ab) Tj ET " for i in range(n))
            if kind == "rules":
                art = "".join(f"{10 + (i % 80) / 2:.1f} {20 + (i % 120)} 0.05 530 re f " for i in range(n))
                stream = text + art
            else:
                stream = "0 g 0 0 612 792 re f 1 g " + text
            p.Contents = doc.make_stream(stream.encode())
            doc.save(pdf_path)

        calls = 0
        orig = src_mod._intersect_rects

        def counting(a, b, _orig=orig):
            nonlocal calls
            calls += 1
            return _orig(a, b)

        monkeypatch.setattr(src_mod, "_intersect_rects", counting)
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            assert src_mod._visible_text_char_count(doc[0]) == 2 * n
        monkeypatch.setattr(src_mod, "_intersect_rects", orig)
        assert calls < 40 * n, (kind, calls)


def test_pdfium4_fallback_glyph_matching_scales_linearly(tmp_path: Path, monkeypatch):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    real_pdfium_c = src_mod.pdfium_c

    class _CompatPdfiumC:
        def __getattr__(self, name: str):
            if name == "FPDFText_GetTextObject":
                raise AttributeError(name)
            return getattr(real_pdfium_c, name)

    n = 600
    pdf_path = tmp_path / "boxes_600.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(612, 792))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        text = "".join(f"BT /F1 5 Tf {65 + (i % 32) * 14} {100 + 10 * (i // 32)} Td (ab) Tj ET " for i in range(n))
        p.Contents = doc.make_stream(text.encode())
        doc.save(pdf_path)

    calls = 0
    orig_intersect = src_mod._intersect_rects

    def counting(a, b):
        nonlocal calls
        calls += 1
        return orig_intersect(a, b)

    monkeypatch.setattr(src_mod, "pdfium_c", _CompatPdfiumC())
    monkeypatch.setattr(src_mod, "_intersect_rects", counting)
    with closing(pdfium.PdfDocument(pdf_path)) as doc:
        count, boxes = src_mod._visible_text_stats(doc[0])
    assert count == 2 * n
    assert len(boxes) == n
    assert calls < 20 * n, f"expected linear fallback glyph matching, got {calls} intersections"


def test_matching_foreground_and_painted_background_text_is_treated_as_invisible(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.source import _has_unstripped_invisible_text, _visible_text_char_count

    for ink in (0.0, 0.5, 0.9):
        pdf_path = tmp_path / f"match_{ink}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            )
            stream = (
                f"q {ink} g 0 510 400 50 re f Q "
                f"BT /F1 18 Tf 20 525 Td {ink} g (INVISIBLE TEXT OVER MATCHING BANNER) Tj ET"
            )
            p.Contents = doc.make_stream(stream.encode())
            doc.save(pdf_path)

        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            assert _visible_text_char_count(doc[0]) == 0, ink
            assert _has_unstripped_invisible_text(doc[0]) is True, ink

    # Control: white text on black banner remains visible.
    ctrl_path = tmp_path / "white_on_black.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(b"q 0 g 0 510 400 50 re f Q BT /F1 18 Tf 20 525 Td 1 g (LABEL) Tj ET")
        doc.save(ctrl_path)
    with closing(pdfium.PdfDocument(ctrl_path)) as doc:
        assert _visible_text_char_count(doc[0]) == 5
        assert _has_unstripped_invisible_text(doc[0]) is False


def test_raster_fallback_preserves_verified_visible_native_text_and_suppresses_overlapping_ocr(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    # Page with visible white-on-dark "Vol. IV" + unrelated invisible white-on-white "HIDDEN OCR".
    src_pdf = tmp_path / "combined.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        stream = (
            b"q 0 g 0 510 400 50 re f Q "
            b"BT /F1 12 Tf 25 520 Td 1 g (Vol. IV) Tj ET "
            b"BT /F1 12 Tf 25 470 Td 1 g (HIDDEN OCR) Tj ET"
        )
        p.Contents = doc.make_stream(stream)
        doc.save(src_pdf)

    # Case 1: OCR misreads the visible label area ("BAD OCR") and reads body scan ("REAL SCAN").
    pg_overlap = Page(
        "p0001",
        400,
        600,
        [
            Line((24, 68, 70, 82), "BAD OCR", "BAD OCR"),
            Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN"),
        ],
        [0, 1],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
    )
    out_overlap = tmp_path / "out_overlap.pdf"
    assert write_searchable_pdf([pg_overlap], tmp_path, out_overlap) == 1

    # Case 2: OCR misses the label completely; native visible label must still be preserved.
    pg_missed = Page(
        "p0001",
        400,
        600,
        [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=True),
    )
    out_missed = tmp_path / "out_missed.pdf"
    assert write_searchable_pdf([pg_missed], tmp_path, out_missed) == 1

    with closing(pdfium.PdfDocument(src_pdf)) as sdoc:
        src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
    for out_pdf in (out_overlap, out_missed):
        with closing(pdfium.PdfDocument(out_pdf)) as odoc:
            txt = odoc[0].get_textpage().get_text_bounded()
            out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
        assert "Vol. IV" in txt, (out_pdf.name, txt)
        assert "REAL SCAN" in txt, (out_pdf.name, txt)
        assert "HIDDEN OCR" not in txt, (out_pdf.name, txt)
        assert "BAD OCR" not in txt, (out_pdf.name, txt)
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0


def test_spread_right_leaf_assets_stay_before_left_matn_anchored_assets_and_consistent_with_notes():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    def _run_case(label: str, left_first: str | None, right_end: str | None = None, *, only_matn: bool = False):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _add(x: int, y: int, tag: str, role: str | None = None) -> None:
            box = (x, y, x + 900, y + 40)
            boxes.append(box)
            texts.append(tag)
            if role:
                regions.append(Region(role, box, 0.98))

        for y in (130, 240, 410, 690, 900):
            _add(1340, y, f"R{y}", "matn" if only_matn else None)
        if right_end:
            _add(1340, 1370, "R_NOTE", right_end)
        regions.append(Region(label, (1340, 980, 2240, 1160), 0.98))
        if left_first in ("matn", "section_header"):
            _add(100, 83, "L_TOP", left_first)
        if left_first in ("table", "picture"):
            _add(100, 83, "L_TOP")
            regions.append(Region(left_first, (90, 50, 1010, 180), 0.98))
        for y in (215, 335, 550, 750, 900):
            _add(100, y, f"L{y}")
        pg = build_page(
            "p1", Image.new("L", (2400, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for asset in pg.assets:
            if asset.label == "table" and not asset.cells:
                asset.cells = [["R_TBL" if asset.box[0] > 1200 else "L_TOP"]]
        html = BookRenderer().render([pg])[0]
        html_tokens = " ".join(re.sub("<[^>]+>", " ", html.replace("<figure>", " IMAGE ")).split())
        return " ".join(pg.text.split()), html_tokens

    # Right-page unanchored table or picture must stay before left-page matn, anchored table, or body.
    for left_first in ("matn", "table"):
        txt, html = _run_case("table", left_first)
        assert txt.index("R900") < txt.index("R_TBL") < txt.index("L_TOP") < txt.index("L215")
        assert html.index("R900") < html.index("R_TBL") < html.index("L_TOP") < html.index("L215")
        _, html_pic = _run_case("picture", left_first)
        assert html_pic.index("R900") < html_pic.index("IMAGE") < html_pic.index("L_TOP") < html_pic.index("L215")

    # Right leaf with only matn must still emit its bottom asset before the left leaf starts.
    txt_matn, html_matn = _run_case("table", None, only_matn=True)
    assert txt_matn.index("R900") < txt_matn.index("R_TBL") < txt_matn.index("L215")
    assert html_matn.index("R900") < html_matn.index("R_TBL") < html_matn.index("L215")
    _, html_pic_matn = _run_case("picture", None, only_matn=True)
    assert html_pic_matn.index("R900") < html_pic_matn.index("IMAGE") < html_pic_matn.index("L215")

    # Bottom asset and footnote/marginalia must stay in the same order in plain text and HTML.
    for left_first, right_end in ((None, "footnote"), ("table", "footnote"), ("matn", "marginalia")):
        txt_n, html_n = _run_case("table", left_first, right_end)
        assert txt_n.index("R900") < txt_n.index("R_TBL") < txt_n.index("R_NOTE") < txt_n.index("L215")
        assert html_n.index("R900") < html_n.index("R_TBL") < html_n.index("R_NOTE") < html_n.index("L215")
        if left_first:
            assert txt_n.index("R_NOTE") < txt_n.index("L_TOP") < txt_n.index("L215")
            assert html_n.index("R_NOTE") < html_n.index("L_TOP") < html_n.index("L215")
        _, html_pn = _run_case("picture", left_first, right_end)
        assert html_pn.index("R900") < html_pn.index("IMAGE") < html_pn.index("R_NOTE") < html_pn.index("L215")


def test_nearby_headings_do_not_merge_across_intervening_asset_in_html_and_toc():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args):
            return []

    # 1. Closely spaced headings (gap < 0.8 * h) separated by an asset must stay distinct in HTML & TOC.
    for label in ("table", "picture", "ornament"):
        bs = [(530, 130, 670, 210), (530, 273, 670, 353)]
        ts = ["FIRST", "SECOND"]
        rs = [Region("section_header", b, 0.99) for b in bs]
        for x, col in ((680, "R"), (40, "L")):
            for y in (460, 580, 720):
                bs.append((x, y, x + 450, y + 40))
                ts.append(f"{col}{y}")
        rs.append(Region(label, (680, 215, 1100, 268), 0.98))
        pg = build_page("p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()).page
        if label == "table":
            pg.assets[0].cells = [["CELL"]]
        renderer = BookRenderer()
        html = renderer.render([pg])[0]
        assert [h.text for h in renderer.headings] == ["FIRST", "SECOND"]
        tokens = " ".join(
            re.sub("<[^>]+>", " ", html.replace("<figure>", " IMAGE ").replace('class="orn"', " ORN ")).split()
        )
        if label == "table":
            assert tokens.index("FIRST") < tokens.index("CELL") < tokens.index("SECOND")
        elif label == "picture":
            assert tokens.index("FIRST") < tokens.index("IMAGE") < tokens.index("SECOND")

    # 2. Multiline heading with no intervening asset still merges cleanly into one heading and TOC entry.
    bs2 = [(530, 130, 670, 210), (530, 250, 670, 330), (680, 460, 1130, 500)]
    ts2 = ["PART ONE", "CONTINUED", "BODY"]
    rs2 = [Region("section_header", bs2[0], 0.99), Region("section_header", bs2[1], 0.99)]
    pg2 = build_page("p2", Image.new("L", (1200, 1600), 255), Detections(bs2, ts2, ts2, set(), rs2), _NoCouplets()).page
    renderer2 = BookRenderer()
    html2 = renderer2.render([pg2])[0]
    assert [h.text for h in renderer2.headings] == ["PART ONE CONTINUED"]
    assert "PART ONE CONTINUED" in html2


def test_raster_fallback_preserves_native_label_order_across_direct_and_verified_paths(tmp_path: Path):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _visible_text_runs_view

    pdf_path = tmp_path / "order.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        # FIRST is white on a black banner (render-checked path); LAST is black on plain paper (direct path).
        stream = (
            b"q 0 g 0 510 400 50 re f Q\n"
            b"q 1 g BT /F1 14 Tf 25 520 Td 0 Tr (FIRST) Tj ET Q\n"
            b"q 0 g BT /F1 14 Tf 25 100 Td 0 Tr (LAST) Tj ET Q\n"
            b"q 1 g BT /F1 14 Tf 25 470 Td 0 Tr (HIDDEN OCR) Tj ET Q\n"
        )
        p.Contents = doc.make_stream(stream)
        doc.save(pdf_path)

    with closing(pdfium.PdfDocument(pdf_path)) as doc:
        runs, _ = _visible_text_runs_view(doc[0])
    assert [text for _, text in runs] == ["FIRST", "LAST"]

    pg = Page(
        "p0001",
        400,
        600,
        [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=Source(str(pdf_path), 0, 1.0, has_text=False, scan=False),
    )
    out_pdf = tmp_path / "order_out.pdf"
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as doc:
        txt = doc[0].get_textpage().get_text_bounded()
    assert "FIRST" in txt and "LAST" in txt and "REAL SCAN" in txt
    assert "HIDDEN OCR" not in txt
    assert txt.index("FIRST") < txt.index("LAST")


def test_overlapping_ambiguous_text_objects_batch_disjoint_render_diffs(tmp_path: Path, monkeypatch):
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    # 1. Many locally overlapping pairs (like base glyphs + combining diacritics) over a painted backdrop
    # must resolve in O(chromatic number) render passes rather than one full-page render per object.
    many_pdf = tmp_path / "many_overlap.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        ops = [b"q 1 g 0 0 400 600 re f Q"]
        for row in range(12):
            y = 540 - row * 40
            for col in range(5):
                x = 20 + col * 72
                ops.append(f"q 0 g BT /F1 12 Tf {x} {y} Td 0 Tr (AB) Tj ET Q".encode())
                # Second text object slightly overlapping the first, like an adjacent mark/diacritic.
                ops.append(f"q 0 g BT /F1 12 Tf {x + 8} {y + 2} Td 0 Tr (') Tj ET Q".encode())
        p.Contents = doc.make_stream(b"\n".join(ops))
        doc.save(many_pdf)

    calls: list[int] = []
    orig_mask = src_mod._rendered_text_diff_mask

    def counting_mask(page, objs, **kwargs):
        calls.append(len(objs))
        return orig_mask(page, objs, **kwargs)

    monkeypatch.setattr(src_mod, "_rendered_text_diff_mask", counting_mask)
    with closing(pdfium.PdfDocument(many_pdf)) as doc:
        count, _, has_unstripped = src_mod._analyze_visible_text(doc[0], need_boxes=False)
    assert count == 12 * 5 * 3
    assert has_unstripped is False
    # 120 overlapping ambiguous objects must finish in just a handful of batched render passes.
    assert len(calls) <= 6, calls

    # 2. Overlapping invisible (white-on-white) text underneath visible black text must still be caught.
    overlap_hidden_pdf = tmp_path / "overlap_hidden.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"q 1 g 0 0 400 600 re f Q\n"
            b"q 1 g BT /F1 14 Tf 30 500 Td 0 Tr (WHITEHIDDEN) Tj ET Q\n"
            b"q 0 g BT /F1 14 Tf 30 500 Td 0 Tr (VISIBLE) Tj ET Q\n"
        )
        doc.save(overlap_hidden_pdf)

    with closing(pdfium.PdfDocument(overlap_hidden_pdf)) as doc:
        cnt2, _, has_unstripped2 = src_mod._analyze_visible_text(doc[0], need_boxes=False)
    assert cnt2 == len("VISIBLE")
    assert has_unstripped2 is True


def test_single_tj_with_visible_and_black_on_black_spans_counts_and_reattaches_only_visible_span(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text, _visible_text_runs_view, iter_pages

    scan_img = Image.new("L", (400, 300), 255)
    ImageDraw.Draw(scan_img).text((5, 45), "REAL SCAN", 0, font=ImageFont.load_default(size=38))
    stale = "STALE OLD OCR OF EARLIER EDITION"

    for scan_h in (300, 600):
        pdf_path = tmp_path / f"joined_{scan_h}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            im = doc.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=300,
            )
            p.Resources = Dictionary(
                XObject=Dictionary(Im=im),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            stream = (
                f"q 400 0 0 {scan_h} 0 0 cm /Im Do Q\n"
                "q 0 g 110 510 290 50 re f Q\n"
                f"q 0 g BT /F1 12 Tf 25 520 Td 0 Tr [(VOL) -7000 ({stale})] TJ ET Q\n"
            ).encode()
            p.Contents = doc.make_stream(stream)
            doc.save(pdf_path)

        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            vis_count, _, has_unstripped = _analyze_visible_text(doc[0], need_boxes=False)
            runs, _ = _visible_text_runs_view(doc[0])
        assert vis_count == 3, scan_h
        assert has_unstripped is True, scan_h
        assert [text for _, text in runs] == ["VOL"], (scan_h, runs)

        info = next(iter_pages(pdf_path))
        assert info.source is not None and info.source.has_text is False
        pg = Page(
            "p0001",
            *info.image.size,
            [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=info.source,
        )
        out_pdf = tmp_path / f"joined_{scan_h}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(pdf_path)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
            txt = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
        assert "VOL" in txt and "REAL SCAN" in txt
        assert "STALE" not in txt


def test_raster_fallback_preserves_native_text_orientation_and_glyph_centers_across_rotations(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box, iter_pages, pdfium_c

    def _glyph_centers(pdf_path: Path) -> tuple[str, dict[str, tuple[float, float]], np.ndarray]:
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            p = doc[0]
            tp = p.get_textpage()
            text = tp.get_text_bounded()
            centers: dict[str, tuple[float, float]] = {}
            for ci in range(tp.count_chars()):
                ch = chr(pdfium_c.FPDFText_GetUnicode(tp, ci))
                if ch in ("A", "Z") and ch not in centers:
                    vb = _page_rect_to_view_box(p, tp.get_charbox(ci))
                    centers[ch] = ((vb[0] + vb[2]) / 2.0, (vb[1] + vb[3]) / 2.0)
            arr = np.asarray(p.render(scale=2).to_pil().convert("RGB"))
            return text, centers, arr

    for angle in (0, 90, 180, 270):
        src_pdf = tmp_path / f"rot_{angle}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            p.Rotate = angle
            p.CropBox = Array([10, 10, 380, 580])
            p.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
            )
            p.Contents = doc.make_stream(
                b"q 0 g BT /F1 14 Tf 25 520 Td 0 Tr (ABCDEFGHIJKLMNOZ) Tj ET Q\n"
                b"q 1 g BT /F1 14 Tf 25 350 Td 0 Tr (HIDDEN OCR) Tj ET Q\n"
            )
            doc.save(src_pdf)

        _, src_centers, src_arr = _glyph_centers(src_pdf)
        info = next(iter_pages(src_pdf))
        assert info.source is not None and info.source.has_text is False
        pg = Page(
            "p0001",
            src_arr.shape[1],
            src_arr.shape[0],
            [],
            [],
            [],
            [],
            source=Source(str(src_pdf), 0, 2.0, has_text=False, scan=False),
        )
        out_pdf = tmp_path / f"rot_{angle}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        out_text, out_centers, out_arr = _glyph_centers(out_pdf)
        assert out_text.strip() == "ABCDEFGHIJKLMNOZ", (angle, out_text)
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, angle
        for letter in ("A", "Z"):
            sx, sy = src_centers[letter]
            ox, oy = out_centers[letter]
            assert abs(sx - ox) <= 5.0 and abs(sy - oy) <= 5.0, (angle, letter, src_centers, out_centers)


def test_raster_fallback_preserves_isolated_and_split_arabic_and_indic_labels(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _glyphless_font, write_searchable_pdf

    def _u16(text: str) -> bytes:
        return f"<{text.encode('utf-16-be').hex().upper()}>".encode()

    cases = [
        # Separate single-glyph Arabic objects on one line (mirroring Cairo/Pango emission of "أ ب ج").
        ("spaced_arabic", [(60, 535, "أ"), (42, 535, "ب"), (25, 535, "ج")], "أ ب ج", "أبج"),
        # Separate single-char Arabic-Indic decimal objects ("١.٢").
        ("indic_decimal", [(28, 535, "١"), (35, 535, "."), (40, 535, "٢")], "١.٢", None),
        # Split hyphenated Arabic-Indic digits ("٥٦٧٨-١٢٣٤").
        ("indic_range", [(26, 535, "٥٦٧٨"), (55, 535, "-"), (63, 535, "١٢٣٤")], "٥٦٧٨-١٢٣٤", None),
        # Isolated single Arabic letter ("أ") and single Arabic-Indic digit ("١").
        ("single_arabic", [(30, 535, "أ")], "أ", None),
        ("single_indic", [(30, 535, "١")], "١", None),
    ]
    for name, spans, expected, dup_ocr in cases:
        src_pdf = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            gl_font = _glyphless_font(doc)
            p.Resources = Dictionary(
                Font=Dictionary(
                    FAr=gl_font,
                    FLat=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                )
            )
            ops: list[bytes] = []
            for x, y, txt in spans:
                ops.append(b"q 0 g BT /FAr 14 Tf " + f"{x} {y} Td 0 Tr ".encode() + _u16(txt) + b" Tj ET Q")
            ops.append(b"q 1 g BT /FLat 12 Tf 25 300 Td 0 Tr (HIDDEN OCR) Tj ET Q")
            p.Contents = doc.make_stream(b"\n".join(ops))
            doc.save(src_pdf)

        lines = [Line((40, 380, 240, 410), "REAL SCAN", "REAL SCAN")]
        if dup_ocr is not None:
            lines.insert(0, Line((24, 50, 70, 70), dup_ocr, dup_ocr))
        pg = Page(
            "p0001",
            400,
            600,
            lines,
            list(range(len(lines))),
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
        )
        out_pdf = tmp_path / f"{name}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(src_pdf)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
            extracted = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, name
        assert expected in extracted, (name, expected, extracted)
        assert "REAL SCAN" in extracted, (name, extracted)
        assert "HIDDEN OCR" not in extracted, (name, extracted)
        if dup_ocr is not None:
            assert dup_ocr not in extracted, (name, extracted)


def test_embedded_glyphless_ttf_tables_decompile_cleanly_with_fonttools(tmp_path: Path):
    import io
    import struct

    import pikepdf
    from fontTools.ttLib import TTFont
    from PIL import Image

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    scan_pdf = tmp_path / "scan.pdf"
    Image.new("L", (200, 300), 255).save(scan_pdf)
    pg = Page(
        "p0001",
        200,
        300,
        [Line((20, 40, 140, 65), "بسم الله", "بسم الله")],
        [0],
        [],
        [],
        source=Source(str(scan_pdf), 0, 1.0, has_text=False, scan=False),
    )
    out_pdf = tmp_path / "out.pdf"
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1

    with pikepdf.Pdf.open(out_pdf) as pdf:
        descendant = pdf.pages[0].Resources.Font.FGL.DescendantFonts[0]
        payload = descendant.FontDescriptor.FontFile2.read_bytes()

    tt = TTFont(io.BytesIO(payload), checkChecksums=2, lazy=False)
    tt.ensureDecompiled()
    assert struct.unpack_from(">HH", tt.reader["cmap"], 12) == (4, len(tt.reader["cmap"]) - 12)
    assert len(tt.reader["post"]) == 32
    assert tt["post"].formatType == 3.0
    assert tt.getBestCmap() == {0x0020: "space"}
    assert tt["hmtx"].metrics == {".notdef": (500, 0), "space": (500, 0)}


def test_visible_text_coloring_releases_each_color_mask_before_rendering_next(tmp_path: Path, monkeypatch):
    import weakref

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod

    pdf_path = tmp_path / "overlap96.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(612, 792))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        ops = ["q 1 g 0 0 612 792 re f Q BT /F1 19 Tf 50 680 Td (VISIBLE) Tj ET"]
        for i in range(96):
            ops.append(f"q 1 g BT /F1 12 Tf {30 + i / 100:.2f} 450 Td ({i:04d}) Tj ET Q")
        p.Contents = doc.make_stream(" ".join(ops).encode())
        doc.save(pdf_path)

    orig = src_mod._rendered_text_diff_mask
    refs: list[weakref.ref] = []
    peak_bytes = 0
    single_mask_bytes = 0

    def tracking_diff_mask(*args, **kwargs):
        nonlocal peak_bytes, single_mask_bytes
        mask = orig(*args, **kwargs)
        single_mask_bytes = max(single_mask_bytes, mask.nbytes)
        refs.append(weakref.ref(mask))
        live = sum(m.nbytes for ref in refs if (m := ref()) is not None)
        peak_bytes = max(peak_bytes, live)
        return mask

    monkeypatch.setattr(src_mod, "_rendered_text_diff_mask", tracking_diff_mask)
    with closing(pdfium.PdfDocument(pdf_path)) as doc:
        count, _, residual = src_mod._analyze_visible_text(doc[0], need_boxes=False)

    assert count == 7
    assert residual is True
    assert len(refs) == 97
    assert peak_bytes <= 2 * single_mask_bytes, (peak_bytes, single_mask_bytes)


def test_anchored_asset_flushes_eligible_same_column_unanchored_predecessors():
    from waraqa.book.page import Asset

    # 1. Portrait and spread pages: unanchored picture above anchored table on the same leaf.
    for spread in (False, True):
        shift = 1240 if spread else 0
        lines: list[Line] = []
        for y in (130, 240, 410, 690, 900):
            lines.append(Line((100 + shift, y, 1000 + shift, y + 40), f"R{y}", f"R{y}", Role.BODY, start=True))
        lines.append(Line((100 + shift, 1260, 1000 + shift, 1300), "TABLE_ROW", "TABLE_ROW", Role.TABLE))
        lines.append(Line((100 + shift, 1420, 1000 + shift, 1460), "R_NOTE", "R_NOTE", Role.FOOTNOTE, start=True))
        if spread:
            for y in (215, 335, 550, 750, 900):
                lines.append(Line((100, y, 1000, y + 40), f"L{y}", f"L{y}", Role.BODY, start=True))
        assets = [
            Asset("picture", (100 + shift, 980, 1000 + shift, 1130), "pic.png", 0.98),
            Asset("table", (100 + shift, 1210, 1000 + shift, 1360), "tbl.png", 0.98, cells=[["TABLE_ROW"]]),
        ]
        p = Page("p1", 2400 if spread else 1200, 1600, lines, list(range(len(lines))), [], assets)
        html = BookRenderer().render([p])[0]
        assert html.index("R900") < html.index("<figure>") < html.index("TABLE_ROW") < html.index("R_NOTE"), (
            spread,
            html,
        )
        if spread:
            assert html.index("R_NOTE") < html.index("L215"), html

        # Two populated tables: unanchored upper table must precede lower anchored table in both text and HTML.
        two_tables = [
            Asset("table", (100 + shift, 980, 1000 + shift, 1130), "t1.png", 0.98, cells=[["FIRST_TABLE"]]),
            Asset("table", (100 + shift, 1210, 1000 + shift, 1360), "t2.png", 0.98, cells=[["SECOND_TABLE"]]),
        ]
        p_tbl = Page("p2", 2400 if spread else 1200, 1600, lines, list(range(len(lines))), [], two_tables)
        txt = p_tbl.text
        html_tbl = BookRenderer().render([p_tbl])[0]
        assert txt.index("R900") < txt.index("FIRST_TABLE") < txt.index("SECOND_TABLE") < txt.index("R_NOTE"), (
            spread,
            txt,
        )
        assert (
            html_tbl.index("R900")
            < html_tbl.index("FIRST_TABLE")
            < html_tbl.index("SECOND_TABLE")
            < html_tbl.index("R_NOTE")
        ), (spread, html_tbl)

    # 2. Two-column control: unanchored asset in column 2 must not jump ahead of column 1's anchored table.
    col_lines = [
        Line((600, 100, 1000, 140), "R1", "R1", Role.BODY, start=True),
        Line((600, 380, 1000, 420), "K1_ROW", "K1_ROW", Role.TABLE),
        Line((600, 500, 1000, 540), "R2", "R2", Role.BODY, start=True),
        Line((100, 100, 500, 140), "L1", "L1", Role.BODY, start=True),
        Line((100, 380, 500, 420), "K2_ROW", "K2_ROW", Role.TABLE),
        Line((100, 500, 500, 540), "L2", "L2", Role.BODY, start=True),
    ]
    col_assets = [
        Asset("picture", (600, 200, 1000, 300), "u1.png", 0.98),
        Asset("table", (600, 350, 1000, 450), "k1.png", 0.98, cells=[["K1_ROW"]]),
        Asset("picture", (100, 200, 500, 300), "u2.png", 0.98),
        Asset("table", (100, 350, 500, 450), "k2.png", 0.98, cells=[["K2_ROW"]]),
    ]
    p_cols = Page("p3", 1100, 800, col_lines, list(range(len(col_lines))), [], col_assets)
    html_cols = BookRenderer().render([p_cols])[0]
    order_tokens = ["R1", "u1.png", "K1_ROW", "R2", "L1", "u2.png", "K2_ROW", "L2"]
    positions = [html_cols.index(tok) for tok in order_tokens]
    assert positions == sorted(positions), (order_tokens, positions, html_cols)


def test_raster_fallback_native_run_merging_does_not_suppress_ocr_in_gap(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for x_right in (105, 129):
        src_pdf = tmp_path / f"gap_{x_right}.pdf"
        image = Image.new("L", (400, 600), 255)
        ImageDraw.Draw(image).text((64, 55), "42", 0, font=ImageFont.load_default(size=25))
        ys, xs = np.nonzero(np.asarray(image) < 200)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            img_stream = doc.make_stream(
                image.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=600,
            )
            p.Resources = Dictionary(
                XObject=Dictionary(Im=img_stream),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            ops = (
                f"q 400 0 0 600 0 0 cm /Im Do Q "
                f"BT /F1 48 Tf 25 520 Td (A) Tj ET "
                f"BT /F1 48 Tf {x_right} 520 Td (Z) Tj ET "
                f"q 1 g BT /F1 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
            )
            p.Contents = doc.make_stream(ops.encode())
            doc.save(src_pdf)

        item = next(iter_pages(src_pdf))
        assert item.source is not None and item.source.has_text is False
        scaled_box = tuple(round(coord * item.source.scale) for coord in box)
        pg = Page("p0001", *item.image.size, [Line(scaled_box, "42", "42")], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"gap_{x_right}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(src_pdf)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            extracted = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, x_right
        assert "42" in extracted, (x_right, extracted)
        assert "A" in extracted and "Z" in extracted, (x_right, extracted)
        assert "HIDDEN OCR" not in extracted, (x_right, extracted)


def test_single_tj_short_gap_and_boundary_hidden_runs_over_backdrop_are_rejected(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text, _visible_text_runs_view, iter_pages

    scan_img = Image.new("L", (400, 300), 255)
    ImageDraw.Draw(scan_img).text((25, 50), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
    stale = "STALE OLD OCR OF EARLIER EDITION"

    # 1. Shorter TJ shifts (-800, -1000), explicit space, and zero-gap concatenation into a black banner
    #    must count only "VOL" (3 chars), flag residual hidden text, and reattach only "VOL".
    variants = [
        ("tj_800", f"[(VOL) -800 ({stale})] TJ"),
        ("tj_1000", f"[(VOL) -1000 ({stale})] TJ"),
        ("space", f"(VOL   {stale}) Tj"),
        ("tight_multi", f"[(VOL) -200 ({stale})] TJ"),
    ]
    for tag, show_op in variants:
        banner_x = 49 if tag == "tight_multi" else 52
        for scan_h in (300, 600):
            pdf_path = tmp_path / f"{tag}_{scan_h}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                im = doc.make_stream(
                    scan_img.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=400,
                    Height=300,
                )
                p.Resources = Dictionary(
                    XObject=Dictionary(Im=im),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                top = (600 - scan_h) // 2
                stream = (
                    f"q 400 0 0 {scan_h} 0 {top} cm /Im Do Q\n"
                    f"q 0 g {banner_x} 510 {400 - banner_x} 50 re f Q\n"
                    f"q 0 g BT /F1 12 Tf 25 520 Td 0 Tr {show_op} ET Q\n"
                ).encode()
                p.Contents = doc.make_stream(stream)
                doc.save(pdf_path)

            with closing(pdfium.PdfDocument(pdf_path)) as doc:
                vis_count, _, has_unstripped = _analyze_visible_text(doc[0], need_boxes=False)
                runs, _ = _visible_text_runs_view(doc[0])
            assert vis_count == 3, (tag, scan_h, vis_count)
            assert has_unstripped is True, (tag, scan_h)
            assert [text for _, text in runs] == ["VOL"], (tag, scan_h, runs)

            info = next(iter_pages(pdf_path))
            assert info.source is not None and info.source.has_text is False, (tag, scan_h)
            pg = Page(
                "p0001",
                *info.image.size,
                [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
                [0],
                [],
                [],
                source=info.source,
            )
            out_pdf = tmp_path / f"{tag}_{scan_h}_out.pdf"
            assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(pdf_path)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
                s_arr = np.asarray(sdoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                o_arr = np.asarray(odoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                extracted = odoc[0].get_textpage().get_text_bounded()
            assert int(np.any(s_arr != o_arr, axis=-1).sum()) == 0, (tag, scan_h)
            assert "VOL" in extracted and "REAL SCAN" in extracted, (tag, scan_h, extracted)
            assert "STALE" not in extracted, (tag, scan_h, extracted)

    # 2. Textured-scan control: a visible sentence crossing a narrow dark smudge that obscures 1-2 glyphs
    #    must stay fully visible with zero residual flag.
    tex_pdf = tmp_path / "textured_control.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"q 0 g 46 510 8 30 re f Q\nq 0 g BT /F1 12 Tf 25 520 Td 0 Tr (HELLO WORLD) Tj ET Q\n"
        )
        doc.save(tex_pdf)
    with closing(pdfium.PdfDocument(tex_pdf)) as doc:
        cnt, _, residual = _analyze_visible_text(doc[0], need_boxes=False)
    assert cnt == len("HELLOWORLD")
    assert residual is False


def test_raster_fallback_preserves_consecutive_digits_and_rtl_ranges_after_arabic_labels(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _glyphless_font, write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text_full

    # 1. Consecutive PDFium character indices with wide sidebearing gaps (e.g. Courier '111' or narrow
    #    Arabic-Indic digits in FreeSerif) must NOT have synthetic spaces injected between them.
    courier_pdf = tmp_path / "courier_digits.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(
                FC=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Courier),
                FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
            )
        )
        p.Contents = doc.make_stream(
            b"q 0 g BT /FC 14 Tf 25 535 Td [(111) -3000 (X)] TJ ET Q\n"
            b"q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q\n"
        )
        doc.save(courier_pdf)
    with closing(pdfium.PdfDocument(courier_pdf)) as doc:
        raw_texts = [t for _, t, *_ in _analyze_visible_text_full(doc[0], need_runs=True)[3]]
    assert raw_texts == ["111", "X"], raw_texts

    # 2. RTL-ordered numeric range preceded by an Arabic label ('القسم 12–34' printed visually as '34–12 مسقلا'
    #    with logical characters 1,2,–,3,4 in right-to-left positions) must extract identically after fallback.
    def _u16(text: str) -> bytes:
        return f"<{text.encode('utf-16-be').hex().upper()}>".encode()

    range_pdf = tmp_path / "rtl_range.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        gl_font = _glyphless_font(doc)
        p.Resources = Dictionary(
            Font=Dictionary(
                FAr=gl_font,
                FH=Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type1,
                    BaseFont=Name.Helvetica,
                    Encoding=Name.WinAnsiEncoding,
                ),
            )
        )
        # Emit visual LTR '34–12' at x=25 and 'القسم' at x=76 (mirroring Cairo/Pango RTL emission).
        ops = (
            b"q 0 g BT /FH 14 Tf 25 535 Td 0 Tr (34\x9612) Tj ET Q\n"
            b"q 0 g BT /FAr 14 Tf 76 535 Td 0 Tr "
            + _u16("القسم")
            + b" Tj ET Q\n"
            + b"q 1 g BT /FH 12 Tf 25 300 Td 0 Tr (HIDDEN OCR) Tj ET Q\n"
        )
        p.Contents = doc.make_stream(ops)
        doc.save(range_pdf)

    with closing(pdfium.PdfDocument(range_pdf)) as sdoc:
        orig_line = sdoc[0].get_textpage().get_text_bounded().splitlines()[0]
        src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
    pg = Page(
        "p0001",
        400,
        600,
        [Line((40, 380, 240, 410), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=Source(str(range_pdf), 0, 1.0, has_text=False, scan=False),
    )
    out_pdf = tmp_path / "rtl_range_out.pdf"
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as odoc:
        out_line = odoc[0].get_textpage().get_text_bounded().splitlines()[0]
        out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
    assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
    assert out_line == orig_line, (orig_line, out_line)


def test_raster_fallback_preserves_interior_glyph_selection_centers_across_mixed_size_and_width_spans(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box, iter_pages, pdfium_c

    def _char_centers(pdf_path: Path):
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            pos: dict[str, list[tuple[float, float]]] = {}
            for idx in range(tp.count_chars()):
                ch = chr(int(pdfium_c.FPDFText_GetUnicode(tp, idx)))
                if ch.isspace():
                    continue
                vb = _page_rect_to_view_box(pg, tp.get_charbox(idx))
                pos.setdefault(ch, []).append((0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])))
            arr = np.asarray(pg.render(scale=2.0).to_pil().convert("RGB"))
            return tp.get_text_bounded().splitlines()[0], pos, arr

    cases = [
        ("realistic", b"BT /F1 28 Tf 25 520 Td (WWW) Tj ET BT /F1 10 Tf 120 520 Td (Appendix) Tj ET "),
        ("adjacent", b"BT /F1 19 Tf 25 520 Td (WWWWW) Tj ET BT /F1 19 Tf 125 520 Td (Aiiiiii) Tj ET "),
        ("tight_mixed", b"BT /F1 28 Tf 25 520 Td (WWW) Tj ET BT /F1 10 Tf 105 520 Td (Appendix) Tj ET "),
    ]
    for kind, body_ops in cases:
        for angle in (0, 90, 180, 270):
            src_pdf = tmp_path / f"{kind}_{angle}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                p.Rotate = angle
                p.CropBox = Array([10, 10, 380, 580])
                p.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
                )
                p.Contents = doc.make_stream(body_ops + b"q 1 g BT /F1 14 Tf 25 350 Td 0 Tr (HIDDEN OCR) Tj ET Q\n")
                doc.save(src_pdf)

            src_line, src_pos, src_arr = _char_centers(src_pdf)
            info = next(iter_pages(src_pdf))
            assert info.source is not None and info.source.has_text is False
            pg = Page(
                "p0001",
                src_arr.shape[1],
                src_arr.shape[0],
                [],
                [],
                [],
                [],
                source=Source(str(src_pdf), 0, 2.0, has_text=False, scan=False),
            )
            out_pdf = tmp_path / f"{kind}_{angle}_out.pdf"
            assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
            out_line, out_pos, out_arr = _char_centers(out_pdf)
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, (kind, angle)
            assert "Appendix" in out_line if kind != "adjacent" else "Aiiiiii" in out_line, (kind, angle, out_line)
            assert "WWW" in out_line, (kind, angle, out_line)
            sx, sy = src_pos["A"][0]
            ox, oy = out_pos["A"][0]
            assert abs(sx - ox) <= 5.0 and abs(sy - oy) <= 5.0, (kind, angle, (sx, sy), (ox, oy), src_line, out_line)


def test_raster_fallback_merges_same_font_size_proportional_arabic_letters_with_varying_ink_heights(tmp_path: Path):
    import io

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf

    # Build a proportional TrueType font where أ, ب, ج have realistic FreeSerif-like ink heights
    # (950, 510, 615 units -> 1.86x ink-height ratio) at one shared font size.
    fb = FontBuilder(1000, isTTF=True)
    glyph_order = [".notdef", "alef", "beh", "jeem"]
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({0x0623: "alef", 0x0628: "beh", 0x062C: "jeem"})

    def _rect_glyph(x0: int, y0: int, x1: int, y1: int):
        pen = TTGlyphPen(None)
        pen.moveTo((x0, y0))
        pen.lineTo((x1, y0))
        pen.lineTo((x1, y1))
        pen.lineTo((x0, y1))
        pen.closePath()
        return pen.glyph()

    fb.setupGlyf(
        {
            ".notdef": _rect_glyph(0, 0, 500, 700),
            "alef": _rect_glyph(100, 0, 260, 950),
            "beh": _rect_glyph(50, -130, 480, 380),
            "jeem": _rect_glyph(50, -230, 460, 385),
        }
    )
    fb.setupHorizontalMetrics({".notdef": (500, 0), "alef": (360, 100), "beh": (550, 50), "jeem": (540, 50)})
    fb.setupHorizontalHeader(ascent=950, descent=-250)
    fb.setupNameTable({"familyName": "PropAr", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    ttf_buf = io.BytesIO()
    fb.font.save(ttf_buf)
    ttf_bytes = ttf_buf.getvalue()

    tounicode = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /PropAr def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"3 beginbfchar <0001> <0623> <0002> <0628> <0003> <062C> endbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    src_pdf = tmp_path / "prop_abj.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        ff2 = doc.make_stream(ttf_bytes, Length1=len(ttf_bytes))
        desc = doc.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/PropAr"),
                Flags=4,
                FontBBox=Array([0, -250, 600, 950]),
                ItalicAngle=0,
                Ascent=950,
                Descent=-250,
                CapHeight=950,
                StemV=80,
                FontFile2=ff2,
            )
        )
        cid = doc.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.CIDFontType2,
                BaseFont=Name("/PropAr"),
                CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                FontDescriptor=desc,
                CIDToGIDMap=Name.Identity,
                W=Array([1, Array([360, 550, 540])]),
            )
        )
        f_ar = doc.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.Type0,
                BaseFont=Name("/PropAr"),
                Encoding=Name("/Identity-H"),
                DescendantFonts=Array([cid]),
                ToUnicode=doc.make_stream(tounicode),
            )
        )
        p.Resources = Dictionary(
            Font=Dictionary(
                FAr=f_ar,
                FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
            )
        )
        # Visual LTR: أ at x=60 (first in stream, mirroring Pango), ب at x=42, ج at x=25.
        p.Contents = doc.make_stream(
            b"q 0 g BT /FAr 1 Tf 18.667 0 0 18.667 60 535 Tm <0001> Tj ET Q\n"
            b"q 0 g BT /FAr 1 Tf 18.667 0 0 18.667 42 535 Tm <0002> Tj ET Q\n"
            b"q 0 g BT /FAr 1 Tf 18.667 0 0 18.667 25 535 Tm <0003> Tj ET Q\n"
            b"q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q\n"
        )
        doc.save(src_pdf)

    with closing(pdfium.PdfDocument(src_pdf)) as sdoc:
        orig_line = sdoc[0].get_textpage().get_text_bounded().splitlines()[0]
        src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
    assert orig_line == "أ ب ج", orig_line

    pg = Page(
        "p0001",
        400,
        600,
        [Line((40, 380, 240, 410), "REAL SCAN", "REAL SCAN")],
        [0],
        [],
        [],
        source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
    )
    out_pdf = tmp_path / "prop_abj_out.pdf"
    assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as odoc:
        out_line = odoc[0].get_textpage().get_text_bounded().splitlines()[0]
        out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
    assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
    assert out_line == "أ ب ج", out_line


def test_single_tj_array_gap_does_not_suppress_intervening_ocr_on_either_export_path(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book import source as src_mod
    from waraqa.book.searchable_pdf import write_searchable_pdf

    # A single TJ array with a sub-1.5x blank gap between 96pt A and Z must not suppress printed OCR words
    # sitting inside the empty gap on either the ordinary export path or the raster-fallback path.
    for hidden in (False, True):
        src_pdf = tmp_path / f"tj_gap_{hidden}.pdf"
        scan_img = Image.new("L", (400, 600), 255)
        draw = ImageDraw.Draw(scan_img)
        draw.text((142, 74), "BOOK", 0, font=ImageFont.load_default(size=20), anchor="mm")
        draw.text((142, 160), "REAL", 0, font=ImageFont.load_default(size=22), anchor="mm")
        mask = np.asarray(scan_img) < 200
        word_lines: list[Line] = []
        for label, y_lo, y_hi in (("BOOK", 40, 110), ("REAL", 120, 210)):
            ys, xs = np.nonzero(mask[y_lo:y_hi, :])
            word_lines.append(
                Line((int(xs.min()), int(ys.min()) + y_lo, int(xs.max()) + 1, int(ys.max()) + y_lo + 1), label, label)
            )
        with pikepdf.Pdf.new() as pdf:
            p = pdf.add_blank_page(page_size=(400, 600))
            im_obj = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=600,
            )
            p.Resources = Dictionary(
                XObject=Dictionary(Im=im_obj),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "BT /F1 96 Tf 30 500 Td [(A) -1010.083333 (Z)] TJ ET "
                "BT /F1 96 Tf 30 382 Td [(A) -1010.083333 (Z)] TJ ET "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 250 100 Td (HIDDEN OCR) Tj ET Q "
            p.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        item = next(src_mod.iter_pages(src_pdf))
        assert item.source is not None and item.source.has_text is False
        scaled = [Line(tuple(round(c * item.source.scale) for c in ln.box), ln.text, ln.visual) for ln in word_lines]
        pg = Page("p0001", *item.image.size, scaled, [0, 1], [], [], source=item.source)
        out_pdf = tmp_path / f"tj_gap_{hidden}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(src_pdf)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            extracted = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, hidden
        assert "BOOK" in extracted and "REAL" in extracted, (hidden, extracted)
        assert "A" in extracted and "Z" in extracted, (hidden, extracted)


def test_single_token_hidden_suffix_over_black_banner_is_trimmed_and_triggers_ocr(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text, _visible_text_runs_view, iter_pages

    scan_img = Image.new("L", (400, 300), 255)
    ImageDraw.Draw(scan_img).text((5, 45), "REAL SCAN", 0, font=ImageFont.load_default(size=38))

    for scan_h in (300, 600):
        for shift in (0, 50, 100):
            for tag, hidden_tail in (
                ("one", "SUPERSEDEDEDITIONNUMBER"),
                ("serial", "123456789012345678901234"),
            ):
                pdf_path = tmp_path / f"{tag}_{scan_h}_{shift}.pdf"
                with pikepdf.Pdf.new() as doc:
                    p = doc.add_blank_page(page_size=(400, 600))
                    im = doc.make_stream(
                        scan_img.tobytes(),
                        Type=Name.XObject,
                        Subtype=Name.Image,
                        ColorSpace=Name.DeviceGray,
                        BitsPerComponent=8,
                        Width=400,
                        Height=300,
                    )
                    p.Resources = Dictionary(
                        XObject=Dictionary(Im=im),
                        Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                    )
                    stream = (
                        f"q 400 0 0 {scan_h} 0 0 cm /Im Do Q\n"
                        "q 0 g 49 510 351 50 re f Q\n"
                        f"q 0 g BT /F1 12 Tf 25 520 Td 0 Tr [(VOL) -{shift} ({hidden_tail})] TJ ET Q\n"
                    ).encode()
                    p.Contents = doc.make_stream(stream)
                    doc.save(pdf_path)

                with closing(pdfium.PdfDocument(pdf_path)) as doc:
                    vis_count, _, has_unstripped = _analyze_visible_text(doc[0], need_boxes=False)
                    runs, _ = _visible_text_runs_view(doc[0])
                assert vis_count == 3, (tag, scan_h, shift, vis_count)
                assert has_unstripped is True, (tag, scan_h, shift)
                assert [text for _, text in runs] == ["VOL"], (tag, scan_h, shift, runs)

                info = next(iter_pages(pdf_path))
                assert info.source is not None and info.source.has_text is False, (tag, scan_h, shift)
                pg = Page(
                    "p0001",
                    *info.image.size,
                    [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
                    [0],
                    [],
                    [],
                    source=info.source,
                )
                out_pdf = tmp_path / f"{tag}_{scan_h}_{shift}_out.pdf"
                assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
                with closing(pdfium.PdfDocument(pdf_path)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
                    src_arr = np.asarray(sdoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                    out_arr = np.asarray(odoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                    txt = odoc[0].get_textpage().get_text_bounded()
                assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, (tag, scan_h, shift)
                assert "VOL" in txt and "REAL SCAN" in txt, (tag, scan_h, shift, txt)
                assert hidden_tail not in txt, (tag, scan_h, shift, txt)


def test_raster_fallback_preserves_balanced_paired_brackets_and_ranges_in_rtl_labels(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    cmap_chars = "جدولالقسمص0123456789()[]–-"
    bf_lines = "\n".join(f"<{i + 1:04X}> <{ord(ch):04X}>" for i, ch in enumerate(cmap_chars))
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /RtlBrk def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(cmap_chars)} beginbfchar\n{bf_lines}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()
    cid_of = {ch: i + 1 for i, ch in enumerate(cmap_chars)}

    def _u(s: str) -> bytes:
        return b"<" + "".join(f"{cid_of[ch]:04X}" for ch in s).encode() + b">"

    # Mirror Cairo/Pango's exact 3-object emission for RTL paired brackets and ranges:
    # visual-LTR '(12' in one TJ, RTL-stepped Arabic glyphs in a second TJ, and closing ')' in a third TJ.
    def _rtl_word(word: str) -> bytes:
        return b"[" + b" 1000 ".join(_u(ch) for ch in word) + b"] TJ"

    cases: list[tuple[str, bytes, tuple[str, str] | None]] = [
        (
            "paren_12",
            b"q 0 g BT /FAr 14 Tf 25 535 Td "
            + _u("(12")
            + b" Tj 57 0 Td "
            + _rtl_word("جدول")
            + b" -34 0 Td "
            + _u(")")
            + b" Tj ET Q\n",
            ("(", ")"),
        ),
        (
            "square_12",
            b"q 0 g BT /FAr 14 Tf 25 535 Td "
            + _u("[12")
            + b" Tj 57 0 Td "
            + _rtl_word("جدول")
            + b" -34 0 Td "
            + _u("]")
            + b" Tj ET Q\n",
            ("[", "]"),
        ),
        (
            "paren_en_dash_range",
            b"q 0 g BT /FAr 14 Tf 25 535 Td "
            + _u("(34–12")
            + b" Tj 88 0 Td "
            + _rtl_word("القسم")
            + b" -41 0 Td "
            + _u(")")
            + b" Tj ET Q\n",
            ("(", ")"),
        ),
        (
            "hyphen_range",
            b"q 0 g BT /FAr 14 Tf 25 535 Td " + _u("34-12") + b" Tj 46 0 Td " + _u("ص") + b" Tj ET Q\n",
            None,
        ),
        (
            "en_dash_range",
            b"q 0 g BT /FAr 14 Tf 25 535 Td " + _u("34–12") + b" Tj 46 0 Td " + _u("ص") + b" Tj ET Q\n",
            None,
        ),
    ]

    for name, body_ops, bracket_pair in cases:
        src_pdf = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            ff2 = doc.make_stream(ttf, Length1=len(ttf))
            desc = doc.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/RtlBrk"),
                    Flags=4,
                    FontBBox=Array([0, 0, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=0,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff2,
                )
            )
            cid = doc.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/RtlBrk"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=doc.make_stream(b"\x00\x00" + b"\x00\x01" * len(cmap_chars)),
                    DW=500,
                )
            )
            f_ar = doc.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/RtlBrk"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid]),
                    ToUnicode=doc.make_stream(tounicode),
                )
            )
            p.Resources = Dictionary(
                Font=Dictionary(
                    FAr=f_ar,
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                )
            )
            p.Contents = doc.make_stream(body_ops + b"q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q\n")
            doc.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as sdoc:
            orig_line = sdoc[0].get_textpage().get_text_bounded().splitlines()[0]
            src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
        if bracket_pair is not None:
            op, cl = bracket_pair
            assert orig_line.count(op) == 1 and orig_line.count(cl) == 1, (name, orig_line)

        pg = Page(
            "p0001",
            400,
            600,
            [Line((40, 380, 240, 410), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
        )
        out_pdf = tmp_path / f"{name}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as odoc:
            out_line = odoc[0].get_textpage().get_text_bounded().splitlines()[0]
            out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, name
        if bracket_pair is not None:
            op, cl = bracket_pair
            assert out_line.count(op) == 1 and out_line.count(cl) == 1, (name, orig_line, out_line)
        assert out_line == orig_line, (name, orig_line, out_line)


def test_raster_fallback_preserves_glyph_centers_for_single_char_prefixes_and_variable_width_runs(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box, iter_pages, pdfium_c

    def _char_centers(pdf_path: Path):
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            pos: dict[str, list[tuple[float, float]]] = {}
            for idx in range(tp.count_chars()):
                ch = chr(int(pdfium_c.FPDFText_GetUnicode(tp, idx)))
                if ch.isspace():
                    continue
                vb = _page_rect_to_view_box(pg, tp.get_charbox(idx))
                pos.setdefault(ch, []).append((0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])))
            arr = np.asarray(pg.render(scale=2.0).to_pil().convert("RGB"))
            return " ".join(tp.get_text_bounded().splitlines()[0].split()), pos, arr

    cases = [
        ("letter", b"BT /F1 28 Tf 25 520 Td (W) Tj ET BT /F1 28 Tf 77 520 Td (Appendix) Tj ET ", "A", "W Appendix"),
        (
            "number",
            b"BT /F1 32 Tf 25 520 Td (1) Tj ET BT /F1 32 Tf 68 520 Td (Introduction) Tj ET ",
            "I",
            "1 Introduction",
        ),
        ("singlerun", b"BT /F1 28 Tf 25 520 Td (WWW Appendix) Tj ET ", "A", "WWW Appendix"),
        ("single_var", b"BT /F1 19 Tf 25 520 Td (WWWWWAiiiiii) Tj ET ", "A", "WWWWWAiiiiii"),
        ("single_sp", b"BT /F1 28 Tf 25 520 Td (I.   Appendix) Tj ET ", "A", "I. Appendix"),
    ]
    for kind, body_ops, key, expected_text in cases:
        for angle in (0, 90, 180, 270):
            src_pdf = tmp_path / f"{kind}_{angle}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                p.Rotate = angle
                p.CropBox = Array([10, 10, 380, 580])
                p.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
                )
                p.Contents = doc.make_stream(body_ops + b"q 1 g BT /F1 14 Tf 25 350 Td 0 Tr (HIDDEN OCR) Tj ET Q\n")
                doc.save(src_pdf)

            with closing(pdfium.PdfDocument(src_pdf)) as sdoc:
                src_lines = [" ".join(ln.split()) for ln in sdoc[0].get_textpage().get_text_bounded().splitlines()]
            expected_line = next(ln for ln in src_lines if ln and ln != "HIDDEN OCR")
            _, src_pos, src_arr = _char_centers(src_pdf)
            info = next(iter_pages(src_pdf))
            assert info.source is not None and info.source.has_text is False
            pg = Page(
                "p0001",
                src_arr.shape[1],
                src_arr.shape[0],
                [],
                [],
                [],
                [],
                source=Source(str(src_pdf), 0, 2.0, has_text=False, scan=False),
            )
            out_pdf = tmp_path / f"{kind}_{angle}_out.pdf"
            assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
            out_line, out_pos, out_arr = _char_centers(out_pdf)
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, (kind, angle)
            assert out_line == expected_line, (kind, angle, expected_line, out_line)
            if angle != 180 or kind in ("singlerun", "single_var", "single_sp"):
                assert out_line == expected_text, (kind, angle, expected_text, out_line)
            sx, sy = next(
                pt
                for pt in src_pos[key]
                if (angle == 0 and pt[1] < 85)
                or (angle == 90 and pt[0] > 485)
                or (angle == 180 and pt[1] > 485)
                or (angle == 270 and pt[0] < 85)
            )
            ox, oy = out_pos[key][0]
            baseline_err = abs(sx - ox) if angle in (0, 180) else abs(sy - oy)
            perp_err = abs(sy - oy) if angle in (0, 180) else abs(sx - ox)
            assert baseline_err <= 2.0 and perp_err <= 4.0, (kind, angle, (sx, sy), (ox, oy))


def test_anchored_upper_table_in_single_column_does_not_hoist_lower_picture_or_table():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    # 1. Portrait full-width body lines followed by a narrower right-aligned table and lower left-aligned picture:
    # anchoring the upper table must keep UPPER_TABLE ahead of PICTURE in HTML.
    for has_middle in (False, True):
        for anchored in (False, True):
            bs: list[tuple[int, int, int, int]] = []
            ts: list[str] = []
            rs: list[Region] = []
            for y in (100, 205, 295, 395, 510):
                bs.append((100, y, 1000, y + 40))
                ts.append(f"R{y}")
            if anchored:
                bs.append((650, 650, 940, 690))
                ts.append("UPPER_TABLE")
            if has_middle:
                bs.append((690, 810, 1000, 850))
                ts.append("AFTER_TABLE")
            bs.append((100, 1440, 1000, 1480))
            ts.append("NOTE")
            rs.append(Region("footnote", (100, 1440, 1000, 1480), 0.98))
            rs.append(Region("table", (600, 600, 1000, 760), 0.98))
            rs.append(Region("picture", (100, 980, 500, 1240), 0.98))
            p = build_page(
                "p1", Image.new("L", (1100, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
            ).page
            for a in p.assets:
                if a.label == "table":
                    a.cells = [["UPPER_TABLE"]]
            html = " ".join(
                re.sub("<[^>]+>", " ", BookRenderer().render([p])[0].replace("<figure>", " PICTURE ")).split()
            )
            expected = ["R510", "UPPER_TABLE"] + (["AFTER_TABLE"] if has_middle else []) + ["PICTURE", "NOTE"]
            positions = [html.index(tok) for tok in expected]
            assert positions == sorted(positions), (has_middle, anchored, html)

    # 2. Direct two-table single-column page: anchoring TOP must preserve START < TOP < MID < BOTTOM in text & HTML.
    for anchor in (False, True):
        lines = [Line((100, 100, 1000, 145), "START", "START", Role.BODY, start=True)]
        if anchor:
            lines.append(Line((650, 245, 940, 285), "TOP", "TOP", Role.TABLE))
        lines.append(Line((690, 400, 1000, 445), "MID", "MID", Role.BODY, start=True))
        tables = [
            Asset("table", (600, 210, 1000, 320), "top.png", 0.95, cells=[["TOP"]]),
            Asset("table", (100, 525, 500, 645), "bot.png", 0.95, cells=[["BOTTOM"]]),
        ]
        pg = Page("p2", 1100, 1600, lines, list(range(len(lines))), [], tables)
        plain = " ".join(pg.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([pg])[0]).split())
        for label, out in (("plain", plain), ("html", html)):
            pos = [out.index(tok) for tok in ("START", "TOP", "MID", "BOTTOM")]
            assert pos == sorted(pos), (anchor, label, out)


def test_full_width_heading_below_two_columns_does_not_delay_right_column_table_past_left_anchor():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for heading in ("none", "narrow", "full", "full-follow", "full-body"):
        for anchored in (False, True):
            bs: list[tuple[int, int, int, int]] = []
            ts: list[str] = []
            rs: list[Region] = []

            for y in (100, 225, 350, 475, 600):
                bs.append((650, y, 1100, y + 40))
                ts.append(f"R{y}")
            rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
            rs.append(Region("table", (100, 85, 550, 215), score=0.98))
            if anchored:
                bs.append((100, 130, 550, 170))
                ts.append("LEFT_TABLE")
            for y in (240, 365, 490, 615, 740):
                bs.append((100, y, 550, y + 40))
                ts.append(f"L{y}")
            if heading == "narrow":
                bs.append((550, 960, 650, 1000))
                ts.append("HEADING")
                rs.append(Region("section_header", (550, 960, 650, 1000), score=0.98))
            elif heading in ("full", "full-follow"):
                bs.append((100, 960, 1100, 1000))
                ts.append("HEADING")
                rs.append(Region("section_header", (100, 960, 1100, 1000), score=0.98))
            elif heading == "full-body":
                bs.append((100, 960, 1100, 1000))
                ts.append("SUMMARY")
            if heading == "full-follow":
                for y in (1100, 1250, 1400):
                    bs.append((100, y, 1100, y + 40))
                    ts.append(f"AFTER{y}")

            p = build_page(
                "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
            ).page
            for a in p.assets:
                a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

            plain = " ".join(p.text.split())
            html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
            expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "L240"]
            if heading in ("narrow", "full", "full-follow"):
                expected.append("HEADING")
            if heading == "full-follow":
                expected.append("AFTER1100")
            if heading == "full-body":
                expected.append("SUMMARY")
            for label, out in (("plain", plain), ("html", html)):
                pos = [out.index(tok) for tok in expected]
                assert pos == sorted(pos), (heading, anchored, label, out)


def test_thin_and_wide_tracked_native_labels_do_not_duplicate_ocr_on_either_export_path(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book import source as src_mod
    from waraqa.book.searchable_pdf import write_searchable_pdf

    cases = [
        ("I I I", 48, 0),
        ("I I", 60, 0),
        ("III", 48, 3),
        ("1111", 36, 6),
    ]
    for idx, (label, size, spacing) in enumerate(cases):
        for hidden in (False, True):
            src_pdf = tmp_path / f"thin_{idx}_{hidden}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                pg.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
                )
                ops = f"q BT /F1 {size} Tf 25 520 Td {spacing} Tc ({label}) Tj ET Q "
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q "
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(src_pdf)

            with closing(pdfium.PdfDocument(src_pdf)) as doc:
                p0 = doc[0]
                src_arr = np.asarray(p0.render(scale=200 / 72).to_pil().convert("L"))
                ys, xs = np.nonzero(src_arr < 200)
                ocr_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                inp_line = p0.get_textpage().get_text_bounded().splitlines()[0]

            info = next(src_mod.iter_pages(src_pdf))
            assert info.source is not None and info.source.has_text is False
            page = Page("p0001", *info.image.size, [Line(ocr_box, label, label)], [0], [], [], source=info.source)
            out_pdf = tmp_path / f"thin_{idx}_{hidden}_out.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as odoc:
                out_text = odoc[0].get_textpage().get_text_bounded()
                out_arr = np.asarray(odoc[0].render(scale=200 / 72).to_pil().convert("L"))
            assert int(np.any(src_arr != out_arr).sum()) == 0, (label, size, spacing, hidden)
            assert "".join(out_text.split()) == "".join(inp_line.split()), (label, size, spacing, hidden, out_text)


def test_short_terminal_hidden_suffixes_on_solid_banner_are_trimmed_while_interior_smudge_is_preserved(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text, _visible_text_runs_view, iter_pages

    scan_img = Image.new("L", (400, 300), 255)
    ImageDraw.Draw(scan_img).text((5, 45), "REAL SCAN", 0, font=ImageFont.load_default(size=38))

    # 1. Three 12pt VOL labels with short 4-5 char invisible suffixes ("2024", "STALE") over a solid black banner
    # must count only the 9 visible chars (not 21/24), stay non-digital, and never export the hidden suffix.
    for scan_h in (300, 600):
        for tag, suffix in (("year", "2024"), ("word", "STALE")):
            pdf_path = tmp_path / f"{tag}_{scan_h}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                im = doc.make_stream(
                    scan_img.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=400,
                    Height=300,
                )
                p.Resources = Dictionary(
                    XObject=Dictionary(Im=im),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                ops = [
                    f"q 400 0 0 {scan_h} 0 0 cm /Im Do Q",
                    "q 0 g 49 458 351 105 re f Q",
                ]
                for y in (537, 507, 477):
                    ops.append(f"q 0 g BT /F1 12 Tf 25 {y} Td 0 Tr [(VOL) -0 ({suffix})] TJ ET Q")
                p.Contents = doc.make_stream("\n".join(ops).encode())
                doc.save(pdf_path)

            with closing(pdfium.PdfDocument(pdf_path)) as doc:
                vis_count, _, has_unstripped = _analyze_visible_text(doc[0], need_boxes=False)
                runs, _ = _visible_text_runs_view(doc[0])
            assert vis_count == 9, (tag, scan_h, vis_count)
            assert has_unstripped is True, (tag, scan_h)
            assert [text for _, text in runs] == ["VOL", "VOL", "VOL"], (tag, scan_h, runs)

            info = next(iter_pages(pdf_path))
            assert info.source is not None and info.source.has_text is False, (tag, scan_h)
            pg = Page(
                "p0001",
                *info.image.size,
                [Line((40, 260, 220, 290), "REAL SCAN", "REAL SCAN")],
                [0],
                [],
                [],
                source=info.source,
            )
            out_pdf = tmp_path / f"{tag}_{scan_h}_out.pdf"
            assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(pdf_path)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
                src_arr = np.asarray(sdoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                out_arr = np.asarray(odoc[0].render(scale=info.source.scale).to_pil().convert("RGB"))
                txt = odoc[0].get_textpage().get_text_bounded()
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, (tag, scan_h)
            assert "VOL" in txt and "REAL SCAN" in txt and suffix not in txt, (tag, scan_h, txt)

    # 2. Obscured interior letter control: a single letter obscured in the middle of a word stays intact.
    interior_pdf = tmp_path / "interior_smudge.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(400, 600))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(b"q 0 g 44 516 9 14 re f Q\nq 0 g BT /F1 12 Tf 25 520 Td 0 Tr (HELLO) Tj ET Q\n")
        doc.save(interior_pdf)
    with closing(pdfium.PdfDocument(interior_pdf)) as doc:
        cnt, _, unstr = _analyze_visible_text(doc[0], need_boxes=False)
        runs, _ = _visible_text_runs_view(doc[0])
    assert cnt == 5 and unstr is False and [t for _, t in runs] == ["HELLO"], (cnt, unstr, runs)


def test_raster_fallback_preserves_multiple_hyphenated_persian_and_chained_rtl_ranges(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    cmap_chars = "ص0123456789١٢٣٤٥٦٧٨٩٠۱۲۳۴۵۶۷۸۹۰- /،"
    bf_lines = "\n".join(f"<{i + 1:04X}> <{ord(ch):04X}>" for i, ch in enumerate(cmap_chars))
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /RtlMultiRng def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(cmap_chars)} beginbfchar\n{bf_lines}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()
    cid_of = {ch: i + 1 for i, ch in enumerate(cmap_chars)}

    def _u(s: str) -> bytes:
        return b"<" + "".join(f"{cid_of[ch]:04X}" for ch in s).encode() + b">"

    # Place visual-LTR streams that PDFium extracts as RTL lines containing two hyphenated ranges,
    # a hyphenated range + trailing number, Persian digits, and a 3-part hyphenated Arabic-Indic chain.
    cases = [
        ("two_slash", "78-56 / 34-12 ص"),
        ("range_and_num", "20 ، 14-12 ص"),
        ("persian_range", "۳۴-۱۲ ص"),
        ("three_part_chain", "٥٦-٣٤-١٢ ص"),
    ]
    for name, stream_str in cases:
        src_pdf = tmp_path / f"{name}.pdf"
        with pikepdf.Pdf.new() as doc:
            p = doc.add_blank_page(page_size=(400, 600))
            ff2 = doc.make_stream(ttf, Length1=len(ttf))
            desc = doc.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/RtlMultiRng"),
                    Flags=4,
                    FontBBox=Array([0, 0, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=0,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff2,
                )
            )
            cid = doc.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/RtlMultiRng"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=doc.make_stream(b"\x00\x00" + b"\x00\x01" * len(cmap_chars)),
                    DW=500,
                )
            )
            f_ar = doc.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/RtlMultiRng"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid]),
                    ToUnicode=doc.make_stream(tounicode),
                )
            )
            p.Resources = Dictionary(
                Font=Dictionary(
                    FAr=f_ar,
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                )
            )
            p.Contents = doc.make_stream(
                b"q 0 g BT /FAr 14 Tf 25 535 Td "
                + _u(stream_str)
                + b" Tj ET Q\n"
                + b"q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q\n"
            )
            doc.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as sdoc:
            orig_line = sdoc[0].get_textpage().get_text_bounded().splitlines()[0]
            src_arr = np.asarray(sdoc[0].render(scale=1.0).to_pil().convert("RGB"))
        pg = Page(
            "p0001",
            400,
            600,
            [Line((40, 380, 240, 410), "REAL SCAN", "REAL SCAN")],
            [0],
            [],
            [],
            source=Source(str(src_pdf), 0, 1.0, has_text=False, scan=False),
        )
        out_pdf = tmp_path / f"{name}_out.pdf"
        assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as odoc:
            out_line = odoc[0].get_textpage().get_text_bounded().splitlines()[0]
            out_arr = np.asarray(odoc[0].render(scale=1.0).to_pil().convert("RGB"))
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, name
        assert out_line == orig_line, (name, orig_line, out_line)


def test_raster_fallback_preserves_words_and_centers_in_horizontally_stretched_headings(tmp_path: Path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box, pdfium_c

    def _inspect(pdf_path: Path):
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            pos: dict[str, list[tuple[float, float]]] = {}
            for idx in range(tp.count_chars()):
                ch = chr(int(pdfium_c.FPDFText_GetUnicode(tp, idx)))
                if ch.isspace():
                    continue
                vb = _page_rect_to_view_box(pg, tp.get_charbox(idx))
                pos.setdefault(ch, []).append((0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])))
            arr = np.asarray(pg.render(scale=2.0).to_pil().convert("RGB"))
            return " ".join(tp.get_text_bounded().splitlines()[0].split()), pos, arr

    for label, probe_ch in (("INDEX", "D"), ("HISTORY", "O"), ("INFORMATION", "M"), ("PART II", "I")):
        for tz in (175, 200, 250):
            src_pdf = tmp_path / f"stretch_{label.replace(' ', '_')}_{tz}.pdf"
            with pikepdf.Pdf.new() as doc:
                p = doc.add_blank_page(page_size=(400, 600))
                p.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
                )
                p.Contents = doc.make_stream(
                    f"q BT /F1 17 Tf {tz} Tz 25 520 Td ({label}) Tj ET Q\n"
                    "q 1 g BT /F1 14 Tf 25 350 Td 0 Tr (HIDDEN OCR) Tj ET Q\n".encode()
                )
                doc.save(src_pdf)

            src_line, src_pos, src_arr = _inspect(src_pdf)
            assert src_line == label, (label, tz, src_line)
            pg = Page(
                "p0001",
                src_arr.shape[1],
                src_arr.shape[0],
                [],
                [],
                [],
                [],
                source=Source(str(src_pdf), 0, 2.0, has_text=False, scan=False),
            )
            out_pdf = tmp_path / f"stretch_{label.replace(' ', '_')}_{tz}_out.pdf"
            assert write_searchable_pdf([pg], tmp_path, out_pdf) == 1
            out_line, out_pos, out_arr = _inspect(out_pdf)
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, (label, tz)
            assert out_line == label, (label, tz, out_line)
            sx, sy = src_pos[probe_ch][0]
            ox, oy = out_pos[probe_ch][0]
            assert abs(sx - ox) <= 2.0 and abs(sy - oy) <= 4.0, (label, tz, (sx, sy), (ox, oy))


def test_full_width_body_introduction_before_two_columns_preserves_right_table_before_left_anchor():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for mode in ("top-body", "top-heading"):
        for anchored in (False, True):
            bs: list[tuple[int, int, int, int]] = []
            ts: list[str] = []
            rs: list[Region] = []
            bs.append((100, 22, 1100, 62))
            ts.append("INTRO")
            if mode == "top-heading":
                rs.append(Region("section_header", (100, 22, 1100, 62), score=0.98))
            for y in (100, 225, 350, 475, 600):
                bs.append((650, y, 1100, y + 40))
                ts.append(f"R{y}")
            rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
            rs.append(Region("table", (100, 85, 550, 215), score=0.98))
            if anchored:
                bs.append((100, 130, 550, 170))
                ts.append("LEFT_TABLE")
            for y in (240, 365, 490, 615, 740):
                bs.append((100, y, 550, y + 40))
                ts.append(f"L{y}")

            p = build_page(
                "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
            ).page
            for a in p.assets:
                a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

            plain = " ".join(p.text.split())
            html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
            expected = ["INTRO", "R600", "RIGHT_TABLE", "LEFT_TABLE", "L240"]
            for label, out in (("plain", plain), ("html", html)):
                pos = [out.index(tok) for tok in expected]
                assert pos == sorted(pos), (mode, anchored, label, out)


def test_table_below_full_width_summary_block_stays_after_left_column_and_summary():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for mode in ("full", "summary", "summary-more", "summary-uneven", "summary-centered", "intro-summary"):
        for anchored in (False, True):
            bs: list[tuple[int, int, int, int]] = []
            ts: list[str] = []
            rs: list[Region] = []
            if mode == "intro-summary":
                bs.append((100, 22, 1100, 62))
                ts.append("INTRO")
            for y in (100, 225, 350, 475, 600):
                bs.append((650, y, 1100, y + 40))
                ts.append(f"R{y}")
            rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
            rs.append(Region("table", (100, 85, 550, 215), score=0.98))
            if anchored:
                bs.append((100, 130, 550, 170))
                ts.append("LEFT_TABLE")
            for y in (240, 365, 490, 615, 740):
                bs.append((100, y, 550, y + 40))
                ts.append(f"L{y}")
            if mode == "summary-centered":
                bs.append((400, 960, 800, 1000))
            else:
                bs.append((100, 960, 1100, 1000))
            ts.append("SUMMARY")
            if mode == "full":
                rs.append(Region("section_header", (100, 960, 1100, 1000), score=0.98))
            if mode == "summary-more":
                bs.append((100, 1050, 1100, 1090))
                ts.append("MORE")
            elif mode == "summary-uneven":
                bs.append((650, 1050, 1100, 1090))
                ts.append("MORE")
            late_box = (850, 1140, 1100, 1330) if mode == "summary-centered" else (650, 1140, 1100, 1330)
            rs.append(Region("table", late_box, score=0.98))
            bs.append((100, 1430, 1100, 1470))
            ts.append("END")

            p = build_page(
                "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
            ).page
            for a in p.assets:
                a.cells = [["LATE" if a.box[1] > 1000 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

            plain = " ".join(p.text.split())
            html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
            expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "L240", "L740", "SUMMARY"]
            if mode == "intro-summary":
                expected = ["INTRO", *expected]
            if mode in ("summary-more", "summary-uneven"):
                expected.append("MORE")
            expected.extend(["LATE", "END"])
            for label, out in (("plain", plain), ("html", html)):
                pos = [out.index(tok) for tok in expected]
                assert pos == sorted(pos), (mode, anchored, label, out)


def test_aligned_span_overlap_preserves_scanned_digits_in_native_gaps(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book import searchable_pdf as sp
    from waraqa.book.page import Line, Page
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    # 1. Scanned digit strictly between native A and Z (zero unpadded overlap) must never be dropped.
    for hidden in (False, True):
        im = Image.new("L", (1600, 2400), 255)
        digit = Image.new("L", (200, 200), 255)
        ImageDraw.Draw(digit).text((0, 0), "8", 0, font=ImageFont.truetype(font_path, 150))
        ys, xs = np.nonzero(np.asarray(digit) < 180)
        digit = digit.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)).resize((68, 112))
        im.paste(digit, (58 * 4, 50 * 4))
        src_pdf = tmp_path / f"gap_digit_{hidden}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            img = pdf.make_stream(
                im.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=1600,
                Height=2400,
            )
            pg.Resources = Dictionary(
                XObject=Dictionary(Im=img),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            a, z = 25.6, 74.9
            ops = f"q 400 0 0 600 0 0 cm /Im Do Q BT /F1 48 Tf {a} 520 Td [(A) -{(z - a) * 1000 / 48 - 667} (Z)] TJ ET "
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 20 300 Td (HIDDEN OCR) Tj ET Q"
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)
        item = next(iter_pages(src_pdf))
        assert item.source is not None
        scale = item.source.scale
        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            arr = np.asarray(doc[0].render(scale=scale).to_pil().convert("L"))
            by, bx = np.nonzero(arr[:, round(57.6 * scale) : round(75.6 * scale)] < 200)
            x_off = round(57.6 * scale)
            box = (int(bx.min() + x_off), int(by.min()), int(bx.max() + 1 + x_off), int(by.max() + 1))
        page = Page("p1", *item.image.size, [Line(box, "8", "8")], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"gap_digit_out_{hidden}.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            extracted = doc[0].get_textpage().get_text_bounded()
        assert "8" in extracted, (hidden, extracted)

    # 2. Mixed OCR line spanning two native 'I' stems with a scanned bitmap '8' in the gap must be kept,
    #    while pure native 'I   I' with blank white paper in the gap stays suppressed.
    for has_bitmap_digit in (True, False):
        for hidden in (False, True):
            im = Image.new("L", (1200, 1800), 255)
            if has_bitmap_digit:
                ImageDraw.Draw(im).text(
                    (70 * 3, (600 - 545) * 3),
                    "8",
                    0,
                    font=ImageFont.truetype(font_path, 3 * int(0.81 * 48)),
                    anchor="ms",
                )
            src_pdf = tmp_path / f"stem_gap_{has_bitmap_digit}_{hidden}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                ops = (
                    "q 400 0 0 600 0 0 cm /Im Do Q "
                    "q 0 g BT /F1 48 Tf 50 545 Td (I) Tj ET Q "
                    "q 0 g BT /F1 48 Tf 78 545 Td (I) Tj ET Q "
                )
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 180 460 Td (HIDDEN OCR) Tj ET Q"
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(src_pdf)
            item = next(iter_pages(src_pdf))
            assert item.source is not None
            ocr_box = (129, 45, 262, 186)
            page = Page("p1", *item.image.size, [Line(ocr_box, "I8I", "I8I")], [0], [], [], source=item.source)
            out_pdf = tmp_path / f"stem_gap_out_{has_bitmap_digit}_{hidden}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                extracted = doc[0].get_textpage().get_text_bounded()
            if has_bitmap_digit:
                assert "8" in extracted, (has_bitmap_digit, hidden, extracted)
            else:
                assert "8" not in extracted, (has_bitmap_digit, hidden, extracted)
    assert (
        sp._overlaps_visible_text(
            [58.0, 48.0, 75.0, 80.0], [0, 0, 400, 600], 0, 0, [(25.0, 520.0, 56.9, 555.0), (76.1, 520.0, 105.0, 555.0)]
        )
        is False
    )


def test_dense_smaller_body_lines_do_not_restore_duplicate_ocr_on_large_thin_headings(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.page import Line, Page
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    image = Image.new("L", (1200, 1800), 255)
    draw = ImageDraw.Draw(image)
    body_ys = [175, 220, 265, 310, 355, 400, 445, 490, 535]
    for y in body_ys:
        draw.text((75, 3 * y), "A REAL SCANNED LINE", 0, font=ImageFont.truetype(font_path, 44))

    for hidden in (False, True):
        src_pdf = tmp_path / f"dense_thin_{hidden}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            img = pdf.make_stream(
                image.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=1200,
                Height=1800,
            )
            pg.Resources = Dictionary(
                XObject=Dictionary(Im=img),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0 g BT /F1 48 Tf 120 545 Td (I I I) Tj ET Q "
                "q 0 g BT /F1 48 Tf 120 470 Td (I I) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 460 Td (HIDDEN OCR) Tj ET Q"
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        item = next(iter_pages(src_pdf))
        assert item.source is not None and item.source.has_text is False
        # Nine small 42px scanned body lines pull the page-median OCR strip down to ~7.5pt,
        # while the two large 48pt headings ('I I I', 'I I') remain ~130px tall.
        lines = [
            Line((316, 43, 532, 179), "١١١", "١١١"),
            Line((323, 255, 450, 373), "١١", "١١"),
        ]
        for y in body_ys:
            top = int(round(y * item.source.scale))
            lines.append(Line((66, top, 523, top + 42), "A REAL SCANNED LINE", "A REAL SCANNED LINE"))
        page = Page("p1", *item.image.size, lines, list(range(len(lines))), [], [], source=item.source)
        out_pdf = tmp_path / f"dense_thin_out_{hidden}.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(src_pdf)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            extracted = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, hidden
        assert "I I I" in extracted and "I I" in extracted and "A REAL SCANNED LINE" in extracted, (hidden, extracted)
        assert "١١١" not in extracted and "١١" not in extracted, (hidden, extracted)


def test_interior_hidden_runs_on_matching_solid_backdrop_are_dropped_while_smudges_stay_intact(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.page import Line, Page
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import _analyze_visible_text, _visible_text_runs_view, iter_pages

    scan_img = Image.new("L", (400, 300), 255)
    ImageDraw.Draw(scan_img).text((25, 50), "REAL SCAN", 0, font=ImageFont.load_default(size=36))

    # 1. Three 12pt labels with 3-5 interior hidden glyphs ('OLD', '2024', 'STALE') on a matching solid black bar
    #    must drop the hidden interior runs (count=12 < 20, residual=True) so searchable PDF export still runs.
    for tag, prefix, hidden_mid, bar in (
        ("inside_2024", "VOL", "2024", "49 458 27 105"),
        ("inside_old", "THE", "OLD", "49 458 25 105"),
        ("inside_stale", "VOL", "STALE", "49 458 38 105"),
    ):
        pdf_path = tmp_path / f"{tag}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            img = pdf.make_stream(
                scan_img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=300,
            )
            pg.Resources = Dictionary(
                XObject=Dictionary(Im=img),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            ops = f"q 400 0 0 300 0 150 cm /Im Do Q q 0 g {bar} re f Q "
            for y in (537, 507, 477):
                ops += f"q 0 g BT /F1 12 Tf 25 {y} Td 0 Tr [({prefix}) ({hidden_mid}) (X)] TJ ET Q "
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(pdf_path)

        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            cnt, _, unstr = _analyze_visible_text(doc[0], need_boxes=False)
        assert cnt == 12 and unstr is True, (tag, cnt, unstr)

        item = next(iter_pages(pdf_path))
        assert item.source is not None and item.source.has_text is False
        ocr_box = (40, int(round(190 * item.source.scale)), 260, int(round(255 * item.source.scale)))
        page = Page("p1", *item.image.size, [Line(ocr_box, "REAL SCAN", "REAL SCAN")], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"{tag}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(pdf_path)) as sdoc, closing(pdfium.PdfDocument(out_pdf)) as odoc:
            src_arr = np.asarray(sdoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            out_arr = np.asarray(odoc[0].render(scale=item.source.scale).to_pil().convert("RGB"))
            extracted = odoc[0].get_textpage().get_text_bounded()
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, tag
        assert prefix in extracted and "REAL SCAN" in extracted and hidden_mid not in extracted, (tag, extracted)

    # 2. Control: a narrow 1-2 glyph smudge inside a visible word over a black rectangle stays intact.
    smudge_pdf = tmp_path / "narrow_smudge.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        pg.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        pg.Contents = pdf.make_stream(b"q 0 g 44 516 9 14 re f Q\nq 0 g BT /F1 12 Tf 25 520 Td 0 Tr (HELLO) Tj ET Q\n")
        pdf.save(smudge_pdf)
    with closing(pdfium.PdfDocument(smudge_pdf)) as doc:
        cnt, _, unstr = _analyze_visible_text(doc[0], need_boxes=False)
        runs, _ = _visible_text_runs_view(doc[0])
    assert cnt == 5 and unstr is False and [t for _, t in runs] == ["HELLO"], (cnt, unstr, runs)


def test_raster_fallback_preserves_rtl_ellipsis_comma_and_mixed_alphanumeric_ranges(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    cmap_chars = "صأالباب0123456789١٢٣٤٥٦٧٨٩٠۱۲۳۴۵۶۷۸۹۰A-./، ()"
    bf_lines = "\n".join(f"<{i + 1:04X}> <{ord(ch):04X}>" for i, ch in enumerate(cmap_chars))
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /RtlExact def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(cmap_chars)} beginbfchar\n{bf_lines}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()
    cid_of = {ch: i + 1 for i, ch in enumerate(cmap_chars)}

    def _u(s: str) -> bytes:
        return b"<" + "".join(f"{cid_of[ch]:04X}" for ch in s).encode() + b">"

    # Visual-LTR Tj strings painted on the source page; raster fallback must round-trip PDFium's exact extraction.
    cases = [
        ("ascii_ellipsis", "34-12...78-56 ص"),
        ("arabic_ellipsis", "٣٤-١٢...٧٨-٥٦ ص"),
        ("persian_ellipsis", "۳۴-۱۲...۷۸-۵۶ ص"),
        ("arabic_comma", "٧٨-٥٦ ،٣٤-١٢ ص"),
        ("persian_comma", "۷۸-۵۶ ،۳۴-۱۲ ص"),
        ("mixed_comma", "78-56 ،٣٤-١٢ ص"),
        ("mixed_alnum", "A-1 ) أ ( الباب"),
        ("slash_control", "78-56 / 34-12 ص"),
    ]
    for tag, vis_str in cases:
        src_pdf = tmp_path / f"rtl_exact_{tag}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 200))
            ff = pdf.make_stream(ttf, Length1=len(ttf))
            desc = pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/RtlExactFont"),
                    Flags=4,
                    FontBBox=Array([0, -200, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff,
                )
            )
            cid_to_gid = b"\x00\x00" + b"\x00\x01" * len(cmap_chars)
            cid_font = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/RtlExactFont"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=pdf.make_stream(cid_to_gid),
                    DW=500,
                )
            )
            t0 = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/RtlExactFont"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid_font]),
                    ToUnicode=pdf.make_stream(tounicode),
                )
            )
            pg.Resources = Dictionary(
                Font=Dictionary(
                    F1=t0,
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                )
            )
            ops = (
                b"q 0 g BT /F1 18 Tf 40 120 Td "
                + _u(vis_str)
                + b" Tj ET Q\n"
                + b"q 1 g BT /FH 12 Tf 40 40 Td (HIDDEN OCR) Tj ET Q\n"
            )
            pg.Contents = pdf.make_stream(ops)
            pdf.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            expected = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
            src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        page = Page("p1", 800, 400, [], [], [], [], source=Source(str(src_pdf), 0, 2.0, False, False))
        out_pdf = tmp_path / f"rtl_exact_{tag}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            got = doc[0].get_textpage().get_text_bounded().strip()
            out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0, tag
        assert got == expected, (tag, expected, got)


def test_separately_positioned_latin_words_before_arabic_keep_separate_runs_and_highlight_centers(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box, _visible_text_runs_view

    ttf = _build_minimal_ttf()
    tounicode = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /SadOnly def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"1 beginbfchar\n<0001> <0635>\nendbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )

    def _char_center(pdf_path, target_char):
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            for ci in range(tp.count_chars()):
                if chr(pdfium.raw.FPDFText_GetUnicode(tp, ci)) == target_char:
                    vb = _page_rect_to_view_box(pg, tp.get_charbox(ci))
                    return 0.5 * (vb[0] + vb[2])
        raise AssertionError(f"character {target_char!r} not found in {pdf_path}")

    cases = [
        ("W", 77, "Appendix", 205, "A"),
        ("1", 62, "Introduction", 222, "I"),
        ("III", 74, "WORD", 174, "W"),
    ]
    for prefix, word_x, word, rtl_x, probe_ch in cases:
        src_pdf = tmp_path / f"spaced_{prefix}_{word}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            ff = pdf.make_stream(ttf, Length1=len(ttf))
            desc = pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/SadFont"),
                    Flags=4,
                    FontBBox=Array([0, -200, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff,
                )
            )
            cid_font = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/SadFont"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=pdf.make_stream(b"\x00\x00\x00\x01"),
                    DW=500,
                )
            )
            t0 = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/SadFont"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid_font]),
                    ToUnicode=pdf.make_stream(tounicode),
                )
            )
            pg.Resources = Dictionary(
                Font=Dictionary(
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                    FA=t0,
                )
            )
            ops = (
                f"q 0 g BT /FH 28 Tf 25 520 Td ({prefix}) Tj ET Q "
                f"q 0 g BT /FH 28 Tf {word_x} 520 Td ({word}) Tj ET Q "
                f"q 0 g BT /FA 28 Tf {rtl_x} 520 Td <0001> Tj ET Q "
                f"q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
            )
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            expected_text = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
            runs, _ = _visible_text_runs_view(doc[0])
            src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        expected_x = _char_center(src_pdf, probe_ch)

        assert [t for _, t in runs] == [prefix, word, "ص"], (prefix, word, [t for _, t in runs])

        page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(src_pdf), 0, 2.0, False, False))
        out_pdf = tmp_path / f"spaced_{prefix}_{word}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            got_text = doc[0].get_textpage().get_text_bounded().strip()
            out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        got_x = _char_center(out_pdf, probe_ch)
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
        assert got_text == expected_text, (prefix, word, expected_text, got_text)
        assert abs(got_x - expected_x) <= 0.5, (prefix, word, probe_ch, expected_x, got_x)

    # Also verify non-RTL spans that PDFium extracts in RTL visual order (e.g. 'Vol. 1' before 'ص' on PDFium 4.x)
    # are reconstructed in on-page visual-LTR order rather than emitted backwards.
    rtl_vis_pdf = tmp_path / "rtl_visual_vol1.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        ff = pdf.make_stream(ttf, Length1=len(ttf))
        desc = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/SadFont"),
                Flags=4,
                FontBBox=Array([0, -200, 500, 800]),
                ItalicAngle=0,
                Ascent=800,
                Descent=-200,
                CapHeight=800,
                StemV=80,
                FontFile2=ff,
            )
        )
        cid_font = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.CIDFontType2,
                BaseFont=Name("/SadFont"),
                CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                FontDescriptor=desc,
                CIDToGIDMap=pdf.make_stream(b"\x00\x00\x00\x01"),
                DW=500,
            )
        )
        t0 = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.Type0,
                BaseFont=Name("/SadFont"),
                Encoding=Name("/Identity-H"),
                DescendantFonts=Array([cid_font]),
                ToUnicode=pdf.make_stream(tounicode),
            )
        )
        pg.Resources = Dictionary(
            Font=Dictionary(
                FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                FA=t0,
            )
        )
        # Emit 'ص' first in stream on the right, then 'Vol. 1' on the left so PDFium 4.x marks '1 .Vol' rtl_visual.
        ops = (
            "q 0 g BT /FA 20 Tf 165 520 Td <0001> Tj ET Q "
            "q 0 g BT /FH 20 Tf 102 520 Td (56-78) Tj ET Q "
            "q 0 g BT /FH 20 Tf 25 520 Td (Vol. 1) Tj ET Q "
            "q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
        )
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(rtl_vis_pdf)

    with closing(pdfium.PdfDocument(rtl_vis_pdf)) as doc:
        exp_rtl = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
        src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
    exp_v_x = _char_center(rtl_vis_pdf, "V")
    exp_1_x = _char_center(rtl_vis_pdf, "1")
    out_rtl_pdf = tmp_path / "rtl_visual_vol1_out.pdf"
    page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(rtl_vis_pdf), 0, 2.0, False, False))
    assert write_searchable_pdf([page], tmp_path, out_rtl_pdf) == 1
    with closing(pdfium.PdfDocument(out_rtl_pdf)) as doc:
        got_rtl = doc[0].get_textpage().get_text_bounded().strip()
        out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
    assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
    assert got_rtl == exp_rtl, (exp_rtl, got_rtl)
    assert abs(_char_center(out_rtl_pdf, "V") - exp_v_x) <= 0.5
    assert abs(_char_center(out_rtl_pdf, "1") - exp_1_x) <= 0.5


def test_narrow_anchored_left_table_uses_incoming_column_extent_for_centered_summary():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for narrow_x2 in (355, 550):
        for anchored in (False, True):
            bs: list[tuple[int, int, int, int]] = []
            ts: list[str] = []
            rs: list[Region] = []
            for y in (100, 225, 350, 475, 600):
                bs.append((650, y, 1100, y + 40))
                ts.append(f"R{y}")
            rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
            rs.append(Region("table", (100, 85, narrow_x2, 215), score=0.98))
            if anchored:
                bs.append((100, 105, narrow_x2, 145))
                ts.append("CELL85")
            for y in (240, 365, 490, 615, 740):
                bs.append((100, y, 550, y + 40))
                ts.append(f"L{y}")
            bs.append((400, 960, 800, 1000))
            ts.append("SUMMARY")
            rs.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
            bs.append((100, 1430, 1100, 1470))
            ts.append("END")

            p = build_page(
                "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
            ).page
            for a in p.assets:
                a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

            plain = " ".join(p.text.split())
            html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
            expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "L240", "L740", "SUMMARY", "LATE", "END"]
            for label, out in (("plain", plain), ("html", html)):
                pos = [out.index(tok) for tok in expected]
                assert pos == sorted(pos), (narrow_x2, anchored, label, out)


def test_unanchored_spanning_table_or_figure_bounds_column_transitions():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for span_kind in ("table", "picture"):
        for narrow_x2 in (355, 550):
            for anchored in (False, True):
                bs: list[tuple[int, int, int, int]] = []
                ts: list[str] = []
                rs: list[Region] = []
                for y in (100, 225, 350, 475, 600):
                    bs.append((650, y, 1100, y + 40))
                    ts.append(f"R{y}")
                rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
                rs.append(Region("table", (100, 85, narrow_x2, 215), score=0.98))
                if anchored:
                    bs.append((100, 105, narrow_x2, 145))
                    ts.append("CELL85")
                for y in (240, 365, 490, 615, 740):
                    bs.append((100, y, 550, y + 40))
                    ts.append(f"L{y}")
                rs.append(Region(span_kind, (100, 930, 1100, 1070), score=0.98))
                rs.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
                bs.append((100, 1430, 1100, 1470))
                ts.append("END")

                p = build_page(
                    "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
                ).page
                for a in p.assets:
                    if a.label == "table":
                        a.cells = [
                            [
                                "LATE"
                                if a.box[1] > 1100
                                else "SPAN_ASSET"
                                if a.box[1] > 900
                                else "RIGHT_TABLE"
                                if a.box[0] > 600
                                else "LEFT_TABLE"
                            ]
                        ]

                plain = " ".join(p.text.split())
                raw_html = BookRenderer().render([p])[0].replace("<figure>", " SPAN_ASSET ")
                html = " ".join(re.sub("<[^>]+>", " ", raw_html).split())
                for label, out in (("plain", plain), ("html", html)):
                    expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "L240", "L740"]
                    if not (label == "plain" and span_kind == "picture"):
                        expected.append("SPAN_ASSET")
                    expected.extend(["LATE", "END"])
                    pos = [out.index(tok) for tok in expected]
                    assert pos == sorted(pos), (span_kind, narrow_x2, anchored, label, out)


def test_oriented_tj_glyph_width_does_not_bleed_narrow_boundary_glyphs_into_neighbors(tmp_path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary

    from waraqa.book.searchable_pdf import _glyphless_font, _run_oriented

    vb = [0.0, 0.0, 400.0, 600.0]
    basis = (1.0, 0.0, 0.0, 1.0)

    # 1. Single-glyph tokens separated by spaces ('A /') next to '34-12': the wide 'A' must not inflate
    # the narrow trailing '/' box into the gap before '34-12'.
    slash_slots = (("A", 25.3, 38.2), (" ", 38.2, 43.0), ("/", 43.0, 48.5))
    num_slots = (("3", 54.8, 62.1), ("4", 63.2, 71.8), ("-", 72.8, 77.5), ("1", 80.1, 85.4), ("2", 87.6, 95.9))
    # 2. Tight adjacent LTR words ('Chapter' then 'One') on a second line: wide 'O' in 'One' must not
    # inflate its box left into the inter-word gap and cause PDFium to fuse 'ChapterOne'.
    chapter_slots = (
        ("C", 39.65, 50.95),
        ("h", 52.18, 61.10),
        ("a", 61.48, 69.04),
        ("p", 69.18, 77.86),
        ("t", 78.31, 83.28),
        ("e", 83.47, 90.91),
        ("r", 91.19, 97.35),
    )
    one_slots = (("O", 102.65, 114.86), ("n", 116.19, 124.94), ("e", 125.47, 132.91))

    stream = "".join(
        [
            "q\n0 Tc 0 Tw 0 Ts 100 Tz\n",
            _run_oriented([25.3, 52.3, 48.5, 65.2], "A /", vb, basis, glyph_slots=slash_slots),
            _run_oriented([54.8, 52.3, 95.9, 65.2], "34-12", vb, basis, glyph_slots=num_slots),
            _run_oriented([102.65, 152.3, 132.91, 165.2], "One", vb, basis, glyph_slots=one_slots),
            _run_oriented([39.65, 152.2, 97.35, 169.0], "Chapter", vb, basis, glyph_slots=chapter_slots),
            _run_oriented([27.07, 152.3, 32.35, 164.9], "1", vb, basis),
            _run_oriented([139.02, 147.9, 210.34, 169.5], "ول الأ الفصل", vb, basis),
            "Q\n",
        ]
    )
    out_pdf = tmp_path / "tight_neighbors.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        pg.Resources = Dictionary(Font=Dictionary(FGL=_glyphless_font(pdf)))
        pg.Contents = pdf.make_stream(stream.encode())
        pdf.save(out_pdf)

    with closing(pdfium.PdfDocument(out_pdf)) as doc:
        tp = doc[0].get_textpage()
        lines = [line.strip() for line in tp.get_text_bounded().splitlines() if line.strip()]
        slash_idx = tp.get_text_bounded().index("/")
        slash_right = tp.get_charbox(slash_idx)[2]
    assert slash_right <= 49.0, slash_right
    assert lines[0] == "A / 34-12", lines
    assert "One Chapter 1" in lines[1] and "ChapterOne" not in lines[1], lines


def test_area_overlap_shortcut_requires_unpadded_overlap_and_blank_intervening_gaps(tmp_path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    # 1. Scaled 18 pt A [8] Z where 2 pt padding covers >50% of the digit strip despite zero unpadded overlap.
    # 2. 48 pt A [8] Z where A + Z cover >40% unpadded area of the combined OCR strip but scanned '8' sits in the gap.
    # 3. 48 pt plain A Z (no scanned digit in gap) control that must still suppress duplicate OCR.
    for mode in ("scaled_18pt_digit", "wide_48pt_digit", "wide_48pt_blank_control"):
        img = Image.new("L", (800, 1200), 255)
        draw = ImageDraw.Draw(img)
        if mode == "scaled_18pt_digit":
            draw.text((120, 62), "8", 0, font=ImageFont.load_default(size=44))
            factor = 0.375
            ops = (
                f"q {factor} 0 0 {factor} 0 {600 * (1 - factor)} cm "
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0 g BT /F1 48 Tf 25 545 Td [(A) -395 (Z)] TJ ET Q Q"
            )
            ocr_box_pt = (21.6, 8.0, 28.1, 20.5)
            ocr_text = "8"
        else:
            if mode == "wide_48pt_digit":
                draw.text((130, 32), "8", 0, font=ImageFont.load_default(size=72))
            ops = "q 400 0 0 600 0 0 cm /Im Do Q q 0 g BT /F1 48 Tf 30 545 Td [(A) -580 (Z)] TJ ET Q"
            ocr_box_pt = (25.0, 22.0, 120.0, 56.0)
            ocr_text = "A8Z" if mode == "wide_48pt_digit" else "AZ_DUP"

        src_pdf = tmp_path / f"{mode}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            im_stream = pdf.make_stream(
                img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=800,
                Height=1200,
            )
            pg.Resources = Dictionary(
                XObject=Dictionary(Im=im_stream),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        item = next(iter_pages(src_pdf))
        sc = item.source.scale
        line_box = tuple(int(round(c * sc)) for c in ocr_box_pt)
        page = Page("p1", *item.image.size, [Line(line_box, ocr_text, ocr_text)], [0], [], [], source=item.source)
        out_pdf = tmp_path / f"{mode}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            extracted = doc[0].get_textpage().get_text_bounded()
        if mode == "wide_48pt_blank_control":
            assert "AZ_DUP" not in extracted, (mode, extracted)
        else:
            assert "8" in extracted, (mode, extracted)


def test_gap_ink_checker_caps_render_scale_on_large_pages(tmp_path, monkeypatch):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    factor = 16
    img = Image.new("L", (400, 600), 255)
    ImageDraw.Draw(img).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
    src_pdf = tmp_path / "large_page.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400 * factor, 600 * factor))
        im_stream = pdf.make_stream(
            img.tobytes(),
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=400,
            Height=600,
        )
        pg.Resources = Dictionary(
            XObject=Dictionary(Im=im_stream),
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
        )
        ops = (
            f"q {factor} 0 0 {factor} 0 0 cm "
            "q 400 0 0 600 0 0 cm /Im Do Q "
            "q 0 g BT /F1 48 Tf 120 545 Td (I I I) Tj ET Q Q"
        )
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(src_pdf)

    item = next(iter_pages(src_pdf))
    assert item.source is not None and item.source.scan
    sc = item.source.scale
    line_i = Line(tuple(int(round(c * sc * factor)) for c in (114, 14, 194, 64)), "111", "111")
    line_scan = Line(tuple(int(round(c * sc * factor)) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN")
    page = Page("p1", *item.image.size, [line_i, line_scan], [0, 1], [], [], source=item.source)

    orig_render = pdfium.PdfPage.render
    seen_dims: list[tuple[int, int]] = []

    def _guarded_render(self, *args, **kwargs):
        scale = float(kwargs.get("scale", args[0] if args else 1.0))
        pw, ph = self.get_size()
        rw, rh = int(round(pw * scale)), int(round(ph * scale))
        seen_dims.append((rw, rh))
        if max(rw, rh) > 2400:
            raise MemoryError(f"uncapped render requested {rw}x{rh} px")
        return orig_render(self, *args, **kwargs)

    monkeypatch.setattr(pdfium.PdfPage, "render", _guarded_render)

    out_pdf = tmp_path / "large_page_out.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
    assert seen_dims and all(max(w, h) <= 2201 for w, h in seen_dims), seen_dims
    with closing(pdfium.PdfDocument(out_pdf)) as doc:
        extracted = doc[0].get_textpage().get_text_bounded()
    assert "I I I" in extracted and "REAL SCAN" in extracted and "111" not in extracted, extracted


def test_uniform_highlight_behind_native_text_does_not_trigger_duplicate_ocr(tmp_path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    # 1. Flat gray (0.65) and solid black (0.0, white text) highlights with tight 1 pt padding over native "I I I"
    #    must not look like scanned foreground ink in the inter-glyph gaps on either export path.
    for color, hidden in ((0.65, False), (0.65, True), (0.0, False), (0.0, True)):
        img = Image.new("L", (400, 600), 255)
        ImageDraw.Draw(img).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
        src_pdf = tmp_path / f"hl_{color}_{hidden}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            im_stream = pdf.make_stream(
                img.tobytes(),
                Type=Name.XObject,
                Subtype=Name.Image,
                ColorSpace=Name.DeviceGray,
                BitsPerComponent=8,
                Width=400,
                Height=600,
            )
            pg.Resources = Dictionary(
                XObject=Dictionary(Im=im_stream),
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
            )
            fg = "1" if color == 0.0 else "0"
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                f"q {color} g 100 544 110 36.5 re f Q "
                f"q {fg} g BT /F1 48 Tf 120 545 Td (I I I) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 14 Tf 25 350 Td (HIDDEN OCR) Tj ET Q "
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        item = next(iter_pages(src_pdf))
        sc = item.source.scale
        line_i = Line(tuple(int(round(c * sc)) for c in (114, 14, 194, 64)), "I I I", "I I I")
        line_scan = Line(tuple(int(round(c * sc)) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN")
        page = Page("p1", *item.image.size, [line_i, line_scan], [0, 1], [], [], source=item.source)
        out_pdf = tmp_path / f"hl_{color}_{hidden}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            extracted = doc[0].get_textpage().get_text_bounded()
        assert extracted.count("I") == 3, (color, hidden, extracted)
        assert "REAL SCAN" in extracted

    # 2. Control: a real scanned digit inside a highlighted native gap must still be preserved.
    img_digit = Image.new("L", (800, 1200), 255)
    draw = ImageDraw.Draw(img_digit)
    draw.rectangle((40, 30, 260, 120), fill=190)
    draw.text((130, 32), "8", 0, font=ImageFont.load_default(size=72))
    ctrl_pdf = tmp_path / "hl_with_digit.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        im_stream = pdf.make_stream(
            img_digit.tobytes(),
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=800,
            Height=1200,
        )
        pg.Resources = Dictionary(
            XObject=Dictionary(Im=im_stream),
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
        )
        ops = "q 400 0 0 600 0 0 cm /Im Do Q q 0 g BT /F1 48 Tf 30 545 Td [(A) -580 (Z)] TJ ET Q"
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(ctrl_pdf)
    item = next(iter_pages(ctrl_pdf))
    sc = item.source.scale
    line_d = Line(tuple(int(round(c * sc)) for c in (25, 22, 120, 56)), "A8Z", "A8Z")
    page = Page("p1", *item.image.size, [line_d], [0], [], [], source=item.source)
    out_ctrl = tmp_path / "hl_with_digit_out.pdf"
    assert write_searchable_pdf([page], tmp_path, out_ctrl) == 1
    with closing(pdfium.PdfDocument(out_ctrl)) as doc:
        extracted = doc[0].get_textpage().get_text_bounded()
    assert "8" in extracted, extracted


def test_latin_fragments_sandwiched_between_arabic_runs_preserve_single_line_order(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf
    from waraqa.book.source import _visible_text_runs_view

    ttf = _build_minimal_ttf()
    tounicode = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /ArTwo def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"2 beginbfchar\n<0001> <0635>\n<0002> <062C>\nendbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    src_pdf = tmp_path / "rtl_sandwich.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        ff = pdf.make_stream(ttf, Length1=len(ttf))
        desc = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/ArTwoFont"),
                Flags=4,
                FontBBox=Array([0, -200, 500, 800]),
                ItalicAngle=0,
                Ascent=800,
                Descent=-200,
                CapHeight=800,
                StemV=80,
                FontFile2=ff,
            )
        )
        cid_font = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.CIDFontType2,
                BaseFont=Name("/ArTwoFont"),
                CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                FontDescriptor=desc,
                CIDToGIDMap=pdf.make_stream(b"\x00\x00\x00\x01\x00\x01"),
                DW=500,
            )
        )
        t0 = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.Type0,
                BaseFont=Name("/ArTwoFont"),
                Encoding=Name("/Identity-H"),
                DescendantFonts=Array([cid_font]),
                ToUnicode=pdf.make_stream(tounicode),
            )
        )
        pg.Resources = Dictionary(
            Font=Dictionary(
                FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                FA=t0,
            )
        )
        # Single baseline with Latin 'A' sandwiched between two Arabic words ('ج' on left, 'ص' on right)
        # using realistic shorter Arabic ascender box vs taller Latin capital 'A' box.
        ops = (
            "q 0 g BT /FA 14 Tf 66 520 Td <0001> Tj ET Q "
            "q 0 g BT /FH 18 Tf 44 524 Td (A) Tj ET Q "
            "q 0 g BT /FA 14 Tf 30 520 Td <0002> Tj ET Q "
            "q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
        )
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(src_pdf)

    with closing(pdfium.PdfDocument(src_pdf)) as doc:
        expected = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
        runs, _ = _visible_text_runs_view(doc[0])
        src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
    assert len(runs) == 1, runs

    page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(src_pdf), 0, 2.0, False, False))
    out_pdf = tmp_path / "rtl_sandwich_out.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as doc:
        got = doc[0].get_textpage().get_text_bounded().strip()
        out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
    assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
    assert "\n" not in got and got == expected, (expected, got)


def test_rtl_line_visual_non_rtl_brackets_are_not_double_mirrored(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf
    from waraqa.book.source import _visible_text_runs_positioned

    ttf = _build_minimal_ttf()
    tounicode = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /ArTwoB def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"2 beginbfchar\n<0001> <0635>\n<0002> <062C>\nendbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    for tag, latin_text in (("parens", "A (12)"), ("brackets", "A [12]")):
        src_pdf = tmp_path / f"rtl_brackets_{tag}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            ff = pdf.make_stream(ttf, Length1=len(ttf))
            desc = pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/ArTwoBFont"),
                    Flags=4,
                    FontBBox=Array([0, -200, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff,
                )
            )
            cid_font = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/ArTwoBFont"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=pdf.make_stream(b"\x00\x00\x00\x01\x00\x01"),
                    DW=500,
                )
            )
            t0 = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/ArTwoBFont"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid_font]),
                    ToUnicode=pdf.make_stream(tounicode),
                )
            )
            pg.Resources = Dictionary(
                Font=Dictionary(
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                    FA=t0,
                )
            )
            # Two Arabic tokens on the right (r_count=2 > l_count=1) make the whole line RTL on both PDFium 4 & 5.
            ops = (
                "q 0 g BT /FA 18 Tf 155 520 Td <0001> Tj ET Q "
                "q 0 g BT /FA 18 Tf 130 520 Td <0002> Tj ET Q "
                f"q 0 g BT /FH 18 Tf 25 520 Td ({latin_text}) Tj ET Q "
                "q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
            )
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            expected = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
            positioned, _ = _visible_text_runs_positioned(doc[0])
            src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        for _, text, _, slots in positioned:
            if slots is not None:
                assert "".join(slot[0] for slot in slots) == text, (tag, text, slots)

        page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(src_pdf), 0, 2.0, False, False))
        out_pdf = tmp_path / f"rtl_brackets_{tag}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            got = doc[0].get_textpage().get_text_bounded().strip()
            out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
        assert got == expected, (tag, expected, got)


def test_wide_internal_tj_steps_preserve_inter_run_space_at_narrow_boundaries(tmp_path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf
    from waraqa.book.source import _page_rect_to_view_box

    ttf = _build_minimal_ttf()
    tounicode = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        b"/CMapName /SadPad def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"1 beginbfchar\n<0001> <0635>\nendbfchar\n"
        b"endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )

    def _last_char_center(pdf_path, target_char):
        with closing(pdfium.PdfDocument(pdf_path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            found = None
            for ci in range(tp.count_chars()):
                if chr(pdfium.raw.FPDFText_GetUnicode(tp, ci)) == target_char:
                    vb = _page_rect_to_view_box(pg, tp.get_charbox(ci))
                    if vb[1] < 150:
                        found = 0.5 * (vb[0] + vb[2])
            assert found is not None, (target_char, pdf_path)
            return found

    cases = [
        ("part_ii", "PART II", 94, "I"),
        ("www_appendix", "WWW Appendix", 162, "x"),
        ("book_i", "BOOK I", 92, "I"),
    ]
    for tag, latin, rtl_x, probe_ch in cases:
        src_pdf = tmp_path / f"tight_{tag}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 600))
            ff = pdf.make_stream(ttf, Length1=len(ttf))
            desc = pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/SadPadFont"),
                    Flags=4,
                    FontBBox=Array([0, -200, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff,
                )
            )
            cid_font = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/SadPadFont"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=pdf.make_stream(b"\x00\x00\x00\x01"),
                    DW=500,
                )
            )
            t0 = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/SadPadFont"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid_font]),
                    ToUnicode=pdf.make_stream(tounicode),
                )
            )
            pg.Resources = Dictionary(
                Font=Dictionary(
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                    FA=t0,
                )
            )
            ops = (
                f"q 0 g BT /FH 18 Tf 25 520 Td ({latin}) Tj ET Q "
                f"q 0 g BT /FA 18 Tf {rtl_x} 520 Td <0001> Tj ET Q "
                "q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
            )
            pg.Contents = pdf.make_stream(ops.encode())
            pdf.save(src_pdf)

        with closing(pdfium.PdfDocument(src_pdf)) as doc:
            expected = doc[0].get_textpage().get_text_bounded().splitlines()[0].strip()
            src_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        exp_center = _last_char_center(src_pdf, probe_ch)

        page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(src_pdf), 0, 2.0, False, False))
        out_pdf = tmp_path / f"tight_{tag}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            got = doc[0].get_textpage().get_text_bounded().strip()
            out_arr = np.asarray(doc[0].render(scale=2.0).to_pil().convert("RGB"))
        got_center = _last_char_center(out_pdf, probe_ch)
        assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
        assert got == expected, (tag, expected, got)
        assert abs(got_center - exp_center) <= 0.5, (tag, probe_ch, exp_center, got_center)


def test_left_column_heading_preserves_incoming_column_bounds_for_spanning_summaries():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for label in ("center", "table", "picture"):
        for head in ("narrow", "full"):
            for anchored in (False, True):
                bs: list[tuple[int, int, int, int]] = []
                ts: list[str] = []
                rs: list[Region] = []
                for y in (100, 225, 350, 475, 600):
                    bs.append((650, y, 1100, y + 40))
                    ts.append(f"R{y}")
                rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
                rs.append(Region("table", (100, 85, 355, 215), score=0.98))
                if anchored:
                    bs.append((100, 105, 355, 145))
                    ts.append("CELL85")
                hx2 = 355 if head == "narrow" else 550
                bs.append((100, 240, hx2, 280))
                ts.append("LEFT_HEAD")
                rs.append(Region("section_header", (100, 240, hx2, 280), score=0.98))
                for y in (310, 425, 540, 655, 770):
                    bs.append((100, y, 550, y + 40))
                    ts.append(f"L{y}")
                if label in ("table", "picture"):
                    rs.append(Region(label, (400, 930, 800, 1070), score=0.98))
                else:
                    bs.append((400, 960, 800, 1000))
                    ts.append("SUMMARY")
                rs.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
                bs.append((100, 1430, 1100, 1470))
                ts.append("END")

                p = build_page(
                    "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
                ).page
                for a in p.assets:
                    a.cells = [
                        [
                            "LATE"
                            if a.box[1] > 1100
                            else "SUMMARY"
                            if a.box[1] > 900
                            else "RIGHT_TABLE"
                            if a.box[0] > 600
                            else "LEFT_TABLE"
                        ]
                    ]

                plain = " ".join(p.text.split())
                html_raw = BookRenderer().render([p])[0].replace("<figure>", " SUMMARY ")
                html = " ".join(re.sub("<[^>]+>", " ", html_raw).split())
                for fmt, out in (("plain", plain), ("html", html)):
                    expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "LEFT_HEAD", "L310", "L770"]
                    if not (fmt == "plain" and label == "picture"):
                        expected.append("SUMMARY")
                    expected.extend(["LATE", "END"])
                    pos = [out.index(tok) for tok in expected]
                    assert pos == sorted(pos), (label, head, anchored, fmt, out)


def test_highlight_edge_and_vertical_rule_between_words_do_not_duplicate_native_text(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for kind in ("first", "second", "rule"):
        for hidden in (False, True):
            pdf_path = tmp_path / f"word_{kind}_{hidden}.pdf"
            image = Image.new("L", (400, 600), 255)
            ImageDraw.Draw(image).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img_obj = pdf.make_stream(
                    image.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=400,
                    Height=600,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img_obj),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                rect = {
                    "first": "q 0.75 g 17 541 137 44 re f Q ",
                    "second": "q 0.75 g 154 541 163 44 re f Q ",
                    "rule": "q 0.6 g 153 534 1.0 57 re f Q ",
                }[kind]
                ops = f"q 400 0 0 600 0 0 cm /Im Do Q {rect}q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q "
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            item = next(iter_pages(pdf_path))
            assert item.source is not None and item.source.scan
            scale = item.source.scale
            page = Page(
                "p1",
                *item.image.size,
                [
                    Line(tuple(int(round(c * scale)) for c in (18, 17, 242, 60)), "PART TWO", "PART TWO"),
                    Line(tuple(int(round(c * scale)) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN"),
                ],
                [0, 1],
                [],
                [],
                source=item.source,
            )
            out_pdf = tmp_path / f"out_{kind}_{hidden}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(pdf_path)) as doc:
                src_arr = np.asarray(doc[0].render(scale=scale).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                got = doc[0].get_textpage().get_text_bounded()
                out_arr = np.asarray(doc[0].render(scale=scale).to_pil().convert("RGB"))
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
            assert got.count("PART TWO") == 1, (kind, hidden, got)
            assert "REAL SCAN" in got

    # Positive control: a real scanned digit inside the gap straddling a highlight step edge must still be preserved.
    pos_pdf = tmp_path / "gap_digit_on_edge.pdf"
    im = Image.new("L", (1600, 2400), 255)
    draw = ImageDraw.Draw(im)
    draw.rectangle((600, 100, 622, 220), fill=0)
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        img_obj = pdf.make_stream(
            im.tobytes(),
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=1600,
            Height=2400,
        )
        pg.Resources = Dictionary(
            XObject=Dictionary(Im=img_obj),
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
        )
        ops = (
            "q 400 0 0 600 0 0 cm /Im Do Q "
            "q 0.75 g 17 541 137 44 re f Q "
            "q 0 g BT /F1 48 Tf 20 545 Td [(PART) -400 (TWO)] TJ ET Q"
        )
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(pos_pdf)
    item = next(iter_pages(pos_pdf))
    assert item.source is not None
    scale = item.source.scale
    page = Page(
        "p1",
        *item.image.size,
        [Line(tuple(int(round(c * scale)) for c in (18, 17, 260, 60)), "PART 1 TWO", "PART 1 TWO")],
        [0],
        [],
        [],
        source=item.source,
    )
    out_pos = tmp_path / "out_gap_digit_on_edge.pdf"
    assert write_searchable_pdf([page], tmp_path, out_pos) == 1
    with closing(pdfium.PdfDocument(out_pos)) as doc:
        got_pos = doc[0].get_textpage().get_text_bounded()
    assert "PART 1 TWO" in got_pos


def test_mixed_rtl_ltr_runs_preserve_character_placement_and_extraction_order(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    # Map GIDs 1..15 to Arabic letters used in "المجلد", "الصفحة", "من", "إلى".
    arabic_chars = "المجدصفحةنإى"
    bf_entries = "\n".join(f"<{idx:04X}> <{ord(ch):04X}>" for idx, ch in enumerate(arabic_chars, start=1))
    gid_of = {ch: idx for idx, ch in enumerate(arabic_chars, start=1)}
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /ArabicTest def /CMapType 2 def\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(arabic_chars)} beginbfchar\n{bf_entries}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()

    def _arabic_rtl_tj(word: str) -> str:
        # Step right-to-left (just like Cairo/Pango): glyph advance is 500, so +1000 moves left by 500 units.
        return " 1000 ".join(f"<{gid_of[ch]:04X}>" for ch in word)

    def _make_mixed_pdf(name: str, visible_ops: str) -> tuple[Path, Path]:
        orig_path = tmp_path / f"{name}_orig.pdf"
        mixed_path = tmp_path / f"{name}_mixed.pdf"
        for path, extra in ((orig_path, ""), (mixed_path, " q 1 g BT /FH 14 Tf 25 300 Td (HIDDEN OCR) Tj ET Q")):
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                ff = pdf.make_stream(ttf, Length1=len(ttf))
                desc = pdf.make_indirect(
                    Dictionary(
                        Type=Name.FontDescriptor,
                        FontName=Name("/ArTestFont"),
                        Flags=4,
                        FontBBox=Array([0, -200, 500, 800]),
                        ItalicAngle=0,
                        Ascent=800,
                        Descent=-200,
                        CapHeight=800,
                        StemV=80,
                        FontFile2=ff,
                    )
                )
                cid_font = pdf.make_indirect(
                    Dictionary(
                        Type=Name.Font,
                        Subtype=Name.CIDFontType2,
                        BaseFont=Name("/ArTestFont"),
                        CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                        FontDescriptor=desc,
                        CIDToGIDMap=pdf.make_stream(b"\x00\x00" + b"\x00\x01" * len(arabic_chars)),
                        DW=500,
                    )
                )
                t0 = pdf.make_indirect(
                    Dictionary(
                        Type=Name.Font,
                        Subtype=Name.Type0,
                        BaseFont=Name("/ArTestFont"),
                        Encoding=Name("/Identity-H"),
                        DescendantFonts=Array([cid_font]),
                        ToUnicode=pdf.make_stream(tounicode),
                    )
                )
                pg.Resources = Dictionary(
                    Font=Dictionary(
                        FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                        FA=t0,
                    )
                )
                pg.Contents = pdf.make_stream((visible_ops + extra).encode())
                pdf.save(path)
        return orig_path, mixed_path

    # Case 1: mixed Arabic + multi-word Latin + digits ("المجلد 1 Chapter One الصفحة 2")
    ops_case1 = (
        "q 0 g BT "
        "/FH 18 Tf 25 535 Td (2) Tj "
        f"/FA 18 Tf 60 0 Td [{_arabic_rtl_tj('الصفحة')}] TJ "
        "/FH 18 Tf -45 0 Td [( ) -2800 (Chapter One 1)] TJ "
        f"/FA 18 Tf 210 0 Td [{_arabic_rtl_tj('المجلد')}] TJ "
        "ET Q"
    )
    # Case 2: trailing single-letter Latin on the left of a descender Arabic word ("من ABC إلى D")
    ops_case2 = (
        "q 0 g BT "
        "/FH 18 Tf 25 535 Td (D) Tj "
        f"/FA 22 Tf 34 -5 Td [{_arabic_rtl_tj('إلى')}] TJ "
        "/FH 18 Tf -19 5 Td [( ) -1600 (ABC)] TJ "
        f"/FA 18 Tf 90 -2 Td [{_arabic_rtl_tj('من')}] TJ "
        "ET Q"
    )

    def _read_text_and_centers(path: Path):
        with closing(pdfium.PdfDocument(path)) as doc:
            pg = doc[0]
            tp = pg.get_textpage()
            boxes: dict[str, list[tuple[float, float]]] = {}
            for ci in range(tp.count_chars()):
                uc = pdfium.raw.FPDFText_GetUnicode(tp, ci)
                if not uc:
                    continue
                ch = chr(uc)
                if ch.isspace():
                    continue
                x0, _, x1, _ = tp.get_charbox(ci)
                boxes.setdefault(ch, []).append((x0, x1))
            arr = np.asarray(pg.render(scale=2.0).to_pil().convert("RGB"))
            return tp.get_text_bounded(), boxes, arr

    for tag, ops in (("mixed_chapter", ops_case1), ("mixed_trailing_d", ops_case2)):
        orig_pdf, mixed_pdf = _make_mixed_pdf(tag, ops)
        exp_text, exp_boxes, exp_arr = _read_text_and_centers(orig_pdf)
        page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(mixed_pdf), 0, 2.0, False, False))
        out_pdf = tmp_path / f"{tag}_out.pdf"
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
        got_text, got_boxes, got_arr = _read_text_and_centers(out_pdf)
        assert int(np.any(exp_arr != got_arr, axis=-1).sum()) == 0
        assert got_text == exp_text, (tag, exp_text, got_text)
        for ch, src_list in exp_boxes.items():
            if not (ch.isascii() and ch.isalnum()):
                continue
            dst_list = sorted(got_boxes.get(ch, []))
            assert len(dst_list) == len(src_list), (tag, ch, src_list, dst_list)
            for (a, b), (x, y) in zip(sorted(src_list), dst_list):
                assert abs(0.5 * (x + y) - 0.5 * (a + b)) <= 1.0, (tag, ch, (a, b), (x, y))


def test_anchored_left_table_precedes_local_left_heading_when_right_column_has_heading():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for head in ("narrow", "full"):
        bs: list[tuple[int, int, int, int]] = []
        ts: list[str] = []
        rs: list[Region] = []
        for y in (100, 225, 350, 475, 600):
            box = (650, y, 1100, y + 40)
            bs.append(box)
            ts.append(f"R{y}")
            if y == 475:
                rs.append(Region("section_header", box, score=0.98))
        rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
        rs.append(Region("table", (100, 85, 355, 215), score=0.98))
        bs.append((100, 105, 355, 145))
        ts.append("CELL85")
        hx2 = 355 if head == "narrow" else 550
        bs.append((100, 240, hx2, 280))
        ts.append("LEFT_HEAD")
        rs.append(Region("section_header", (100, 240, hx2, 280), score=0.98))
        for y in (310, 425, 540, 655, 770):
            bs.append((100, y, 550, y + 40))
            ts.append(f"L{y}")
        bs.append((400, 960, 800, 1000))
        ts.append("SUMMARY")
        rs.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
        bs.append((100, 1430, 1100, 1470))
        ts.append("END")

        p = build_page("p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()).page
        for a in p.assets:
            a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

        order_texts = [p.lines[i].text for i in p.order]
        assert order_texts.index("CELL85") < order_texts.index("LEFT_HEAD"), (head, order_texts)
        plain = " ".join(p.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
        for fmt, out in (("plain", plain), ("html", html)):
            expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE", "LEFT_HEAD", "L310", "L770", "SUMMARY", "LATE", "END"]
            pos = [out.index(tok) for tok in expected]
            assert pos == sorted(pos), (head, fmt, out)


def test_right_column_narrow_ending_and_column_end_heading_preserve_table_order():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    for rr in ("short", "endhead", "double", "narrowhead"):
        for head in ("none", "narrow"):
            for anchored in (False, True):
                bs: list[tuple[int, int, int, int]] = []
                ts: list[str] = []
                rs: list[Region] = []
                for y in (100, 225, 350, 475, 600):
                    rx0 = (
                        840
                        if (y == 600 and rr in ("short", "double", "narrowhead")) or (y == 475 and rr == "double")
                        else 650
                    )
                    box = (rx0, y, 1100, y + 40)
                    bs.append(box)
                    ts.append(f"R{y}")
                    if (rr in ("short", "double") and y == 475) or (rr in ("endhead", "narrowhead") and y == 600):
                        rs.append(Region("section_header", box, score=0.98))
                rs.append(Region("table", (650, 700, 1100, 850), score=0.98))
                rs.append(Region("table", (100, 85, 355, 215), score=0.98))
                if anchored:
                    bs.append((100, 105, 355, 145))
                    ts.append("CELL85")
                if head != "none":
                    bs.append((100, 240, 355, 280))
                    ts.append("LEFT_HEAD")
                    rs.append(Region("section_header", (100, 240, 355, 280), score=0.98))
                for y in (310, 425, 540, 655, 770):
                    bs.append((100, y, 550, y + 40))
                    ts.append(f"L{y}")
                bs.append((400, 960, 800, 1000))
                ts.append("SUMMARY")
                rs.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
                bs.append((100, 1430, 1100, 1470))
                ts.append("END")

                p = build_page(
                    "p1", Image.new("L", (1200, 1600), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
                ).page
                for a in p.assets:
                    a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]

                plain = " ".join(p.text.split())
                html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([p])[0]).split())
                for fmt, out in (("plain", plain), ("html", html)):
                    expected = ["R600", "RIGHT_TABLE", "LEFT_TABLE"]
                    if head != "none":
                        expected.append("LEFT_HEAD")
                    expected.extend(["L310", "L770", "SUMMARY", "LATE", "END"])
                    pos = [out.index(tok) for tok in expected]
                    assert pos == sorted(pos), (rr, head, anchored, fmt, out)


def test_white_scanned_digits_on_medium_gray_backgrounds_stay_searchable_while_highlight_gaps_stay_blank(
    tmp_path: Path,
):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font = ImageFont.load_default(size=114)
    ys = [545, 470, 395, 320, 245, 170, 95]
    digs = "7316815"

    for bg in (99, 100, 128, 145):
        for hidden in (False, True):
            image = Image.new("L", (1200, 1800), 255)
            draw = ImageDraw.Draw(image)
            ops = "q 400 0 0 600 0 0 cm /Im Do Q "
            for y, digit in zip(ys, digs):
                draw.rectangle((25 * 3, (600 - y - 48) * 3, 125 * 3, (600 - y + 10) * 3), fill=bg)
                draw.text((70 * 3, (600 - y) * 3), digit, 255, font=font, anchor="ms")
                for pos in (50, 78):
                    ops += f"q 1 g BT /F1 48 Tf {pos} {y} Td (I) Tj ET Q "
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 180 460 Td (HIDDEN OCR) Tj ET Q"
            pdf_path = tmp_path / f"gray_{bg}_{hidden}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    image.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            item = next(iter_pages(pdf_path))
            assert item.source is not None and item.source.scan
            s = item.source.scale
            lines = [
                Line(tuple(round(c * s) for c in (46, 600 - y - 44, 94, 600 - y + 8)), f"I{d}I", f"I{d}I")
                for y, d in zip(ys, digs)
            ]
            page = Page("p1", *item.image.size, lines, list(range(len(lines))), [], [], source=item.source)
            out_pdf = tmp_path / f"out_gray_{bg}_{hidden}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(pdf_path)) as doc:
                src_arr = np.asarray(doc[0].render(scale=s).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                text = doc[0].get_textpage().get_text_bounded()
                out_arr = np.asarray(doc[0].render(scale=s).to_pil().convert("RGB"))
            assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0
            for d in digs:
                assert f"I{d}I" in text, (bg, hidden, text)

    # Negative control: two separate gray highlights with a white paper gap between words (even with dark
    # borders outside the highlights) must not look like scanned foreground ink and must not duplicate PART TWO.
    hl_pdf = tmp_path / "split_highlights.pdf"
    hl_img = Image.new("L", (400, 600), 255)
    ImageDraw.Draw(hl_img).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(400, 600))
        img = pdf.make_stream(
            hl_img.tobytes(),
            Type=Name.XObject,
            Subtype=Name.Image,
            ColorSpace=Name.DeviceGray,
            BitsPerComponent=8,
            Width=400,
            Height=600,
        )
        pg.Resources = Dictionary(
            XObject=Dictionary(Im=img),
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
        )
        ops = (
            "q 400 0 0 600 0 0 cm /Im Do Q "
            "q 0 g 17 588 300 2 re f 17 536 300 2 re f Q "
            "q 0.5 g 17 541 132 44 re f 158 541 159 44 re f Q "
            "q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q"
        )
        pg.Contents = pdf.make_stream(ops.encode())
        pdf.save(hl_pdf)
    item = next(iter_pages(hl_pdf))
    assert item.source is not None and item.source.scan
    s = item.source.scale
    hl_page = Page(
        "p1",
        *item.image.size,
        [
            Line(tuple(int(round(c * s)) for c in (18, 17, 242, 60)), "PART TWO", "PART TWO"),
            Line(tuple(int(round(c * s)) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN"),
        ],
        [0, 1],
        [],
        [],
        source=item.source,
    )
    hl_out = tmp_path / "out_split_highlights.pdf"
    assert write_searchable_pdf([hl_page], tmp_path, hl_out) == 1
    with closing(pdfium.PdfDocument(hl_out)) as doc:
        got = doc[0].get_textpage().get_text_bounded()
    assert got.count("PART TWO") == 1, got
    assert "REAL SCAN" in got


def test_nested_span_does_not_create_false_gap_in_mixed_rtl_line(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    chars = "صج١٢"
    bf_entries = "\n".join(f"<{idx:04X}> <{ord(ch):04X}>" for idx, ch in enumerate(chars, start=1))
    gid_of = {ch: idx for idx, ch in enumerate(chars, start=1)}
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /NestedSpanTest def /CMapType 2 def\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(chars)} beginbfchar\n{bf_entries}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()

    # Reproduce a Cairo/Pango-style straddling Latin/punctuation span (': A') with an Arabic
    # span ('ج') nested inside its horizontal extent, followed closely by 'ص' (within 1.5*unit
    # of 'A', but > 1.5*unit from the nested 'ج').
    visible_ops = (
        "q 0 g BT "
        f"/FA 14 Tf 100 Tz 22 530 Td [<{gid_of['١']:04X}><{gid_of['٢']:04X}> -1200 <{gid_of['ج']:04X}>] TJ "
        "/FH 14 Tf 260 Tz 20 0 Td (: A) Tj "
        f"/FA 14 Tf 100 Tz 53 0 Td <{gid_of['ص']:04X}> Tj "
        "ET Q"
    )
    orig_path = tmp_path / "nested_orig.pdf"
    mixed_path = tmp_path / "nested_mixed.pdf"
    for path, extra in ((orig_path, ""), (mixed_path, " q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q")):
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(300, 600))
            ff = pdf.make_stream(ttf, Length1=len(ttf))
            desc = pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/NestedArFont"),
                    Flags=4,
                    FontBBox=Array([0, -200, 500, 800]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=800,
                    StemV=80,
                    FontFile2=ff,
                )
            )
            cid_font = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.CIDFontType2,
                    BaseFont=Name("/NestedArFont"),
                    CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                    FontDescriptor=desc,
                    CIDToGIDMap=pdf.make_stream(b"\x00\x00" + b"\x00\x01" * len(chars)),
                    DW=500,
                )
            )
            t0 = pdf.make_indirect(
                Dictionary(
                    Type=Name.Font,
                    Subtype=Name.Type0,
                    BaseFont=Name("/NestedArFont"),
                    Encoding=Name("/Identity-H"),
                    DescendantFonts=Array([cid_font]),
                    ToUnicode=pdf.make_stream(tounicode),
                )
            )
            pg.Resources = Dictionary(
                Font=Dictionary(
                    FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                    FA=t0,
                )
            )
            pg.Contents = pdf.make_stream((visible_ops + extra).encode())
            pdf.save(path)

    with closing(pdfium.PdfDocument(orig_path)) as doc:
        expected = " ".join(doc[0].get_textpage().get_text_bounded().split())
    out_pdf = tmp_path / "nested_out.pdf"
    page = Page("p1", 600, 1200, [], [], [], [], source=Source(str(mixed_path), 0, 2.0, False, True))
    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
    with closing(pdfium.PdfDocument(out_pdf)) as doc:
        actual = " ".join(doc[0].get_textpage().get_text_bounded().split())
    assert actual == expected, (expected, actual)


def test_variable_width_glyph_slots_preserve_mixed_line_hit_tests_selections_and_spacing(tmp_path: Path):
    import io
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    from fontTools.ttLib import TTFont
    from pikepdf import Array, Dictionary, Name

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import _build_minimal_ttf, write_searchable_pdf

    ttf = _build_minimal_ttf()
    chars = "صج١٢٣"
    bf_entries = "\n".join(f"<{idx:04X}> <{ord(ch):04X}>" for idx, ch in enumerate(chars, start=1))
    gid_of = {ch: idx for idx, ch in enumerate(chars, start=1)}
    tounicode = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /VarWidthTest def /CMapType 2 def\n"
        "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        f"{len(chars)} beginbfchar\n{bf_entries}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    ).encode()

    def _point_char(tp, x: float, y: float) -> str | None:
        idx = raw.FPDFText_GetCharIndexAtPos(tp, x, y, 0, 0)
        return chr(raw.FPDFText_GetUnicode(tp, idx)) if idx >= 0 else None

    cases = [
        (
            "appendix",
            (
                "q 0 g BT "
                f"/FA 18 Tf 25 535 Td <{gid_of['ج']:04X}> Tj "
                "/FH 18 Tf 15 0 Td (WWW Appendix) Tj "
                f"/FA 18 Tf 138 0 Td <{gid_of['ص']:04X}> Tj ET Q"
            ),
            ("e", "i"),
        ),
        (
            "digits_www",
            (
                "q 0 g BT "
                f"/FA 18 Tf 25 535 Td <{gid_of['ج']:04X}> Tj "
                "/FH 18 Tf 15 0 Td (WWW 12) Tj "
                f"/FA 18 Tf 85 0 Td <{gid_of['ص']:04X}> Tj ET Q"
            ),
            ("2",),
        ),
        (
            "colon_space",
            (
                "q 0 g BT "
                f"/FA 18 Tf 25 535 Td <{gid_of['ج']:04X}> Tj "
                f"/FA 18 Tf 16 0 Td <{gid_of['١']:04X}{gid_of['٢']:04X}{gid_of['٣']:04X}> Tj "
                f"/FA 18 Tf 34 0 Td <{gid_of['ص']:04X}> Tj "
                "/FH 18 Tf 9 0 Td (:) Tj "
                f"/FA 18 Tf 11 0 Td <{gid_of['ج']:04X}> Tj ET Q"
            ),
            (),
        ),
    ]

    for tag, visible_ops, probe_chars in cases:
        orig_path = tmp_path / f"{tag}_orig.pdf"
        mixed_path = tmp_path / f"{tag}_mixed.pdf"
        for path, extra in ((orig_path, ""), (mixed_path, " q 1 g BT /FH 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q")):
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                ff = pdf.make_stream(ttf, Length1=len(ttf))
                desc = pdf.make_indirect(
                    Dictionary(
                        Type=Name.FontDescriptor,
                        FontName=Name("/VWArTest"),
                        Flags=4,
                        FontBBox=Array([0, -200, 500, 800]),
                        ItalicAngle=0,
                        Ascent=800,
                        Descent=-200,
                        CapHeight=800,
                        StemV=80,
                        FontFile2=ff,
                    )
                )
                cid_font = pdf.make_indirect(
                    Dictionary(
                        Type=Name.Font,
                        Subtype=Name.CIDFontType2,
                        BaseFont=Name("/VWArTest"),
                        CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                        FontDescriptor=desc,
                        CIDToGIDMap=pdf.make_stream(b"\x00\x00" + b"\x00\x01" * len(chars)),
                        DW=500,
                    )
                )
                t0 = pdf.make_indirect(
                    Dictionary(
                        Type=Name.Font,
                        Subtype=Name.Type0,
                        BaseFont=Name("/VWArTest"),
                        Encoding=Name("/Identity-H"),
                        DescendantFonts=Array([cid_font]),
                        ToUnicode=pdf.make_stream(tounicode),
                    )
                )
                pg.Resources = Dictionary(
                    Font=Dictionary(
                        FH=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica),
                        FA=t0,
                    )
                )
                pg.Contents = pdf.make_stream((visible_ops + extra).encode())
                pdf.save(path)

        with closing(pdfium.PdfDocument(orig_path)) as doc:
            tp = doc[0].get_textpage()
            expected_text = tp.get_text_bounded().strip()
            orig_rects: dict[str, tuple[float, float, float, float]] = {}
            for ci in range(tp.count_chars()):
                ch = chr(raw.FPDFText_GetUnicode(tp, ci))
                orig_rects.setdefault(ch, tp.get_charbox(ci))

        out_pdf = tmp_path / f"{tag}_out.pdf"
        page = Page("p1", 800, 1200, [], [], [], [], source=Source(str(mixed_path), 0, 2.0, False, True))
        assert write_searchable_pdf([page], tmp_path, out_pdf) == 1

        with closing(pdfium.PdfDocument(out_pdf)) as doc:
            tp = doc[0].get_textpage()
            actual_text = tp.get_text_bounded().strip()
            assert actual_text == expected_text, (tag, expected_text, actual_text)
            for ch in probe_chars:
                left, bottom, right, top = orig_rects[ch]
                cx, cy = 0.5 * (left + right), 0.5 * (bottom + top)
                assert _point_char(tp, cx, cy) == ch, (tag, ch, _point_char(tp, cx, cy))
                sel = tp.get_text_bounded(left=left, right=right, top=top, bottom=bottom).strip()
                assert sel == ch, (tag, ch, sel)

        # Verify every embedded TrueType font stream parses cleanly with fontTools.
        with pikepdf.open(out_pdf) as pdf:
            fonts = pdf.pages[0].Resources.get("/Font", {})
            for fobj in fonts.values():
                if fobj.get("/Subtype") == Name.Type0:
                    desc = fobj.DescendantFonts[0].FontDescriptor
                    ff_bytes = bytes(desc.FontFile2.read_bytes())
                    ft = TTFont(io.BytesIO(ff_bytes))
                    for tbl in tuple(ft.keys()):
                        _ = ft[tbl]


def test_narrow_incoming_column_paragraph_expands_bounds_across_subsequent_same_column_runs():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    expected = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE L310 L425 L540 L655 L770 SUMMARY LATE END"

    def _run_case(right_end_heading: bool, right_anchor: bool, left_anchor: bool, summary_kind: str) -> None:
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, txt: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 40)
            boxes.append(box)
            texts.append(txt)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        def _table(x0: int, x1: int, y0: int, y1: int, txt: str, anchor: tuple[int, int] | None = None) -> None:
            regions.append(Region("table", (x0, y0, x1, y1), score=0.98))
            if anchor is not None:
                _line(anchor[0], anchor[1], y0 + 20, txt)

        for y in (100, 225, 350, 475, 600):
            _line(650, 1100, y, f"R{y}", head=(right_end_heading and y == 600))
        _table(650, 1100, 700, 850, "RIGHT_CELL", (650, 1100) if right_anchor else None)
        _table(100, 355, 85, 215, "LEFT_CELL", (100, 355) if left_anchor else None)
        # Narrow first left-column paragraph (100..355), local heading at y=425, then full left column (100..550).
        for y in (310, 425, 540, 655, 770):
            _line(100, 355 if y == 310 else 550, y, f"L{y}", head=(y == 425))
        if summary_kind == "table":
            _table(400, 800, 930, 1070, "SUMMARY")
        else:
            _line(400, 800, 960, "SUMMARY")
        _table(850, 1100, 1140, 1330, "LATE")
        _line(100, 1100, 1430, "END")

        page = build_page(
            "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for a in page.assets:
            label = (
                "LATE"
                if a.box[1] > 1100
                else "SUMMARY"
                if a.box[1] > 900
                else "RIGHT_TABLE"
                if a.box[0] > 600
                else "LEFT_TABLE"
            )
            a.cells = [[label]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        assert plain == expected, (right_end_heading, right_anchor, left_anchor, summary_kind, plain)
        assert html == expected, (right_end_heading, right_anchor, left_anchor, summary_kind, html)

    for cfg in (
        (True, True, True, "table"),
        (False, False, True, "center"),
        (False, False, False, "center"),
    ):
        _run_case(*cfg)


def test_local_top_column_heading_does_not_prepend_other_column_table_ahead_of_right_column():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    boxes: list[tuple[int, int, int, int]] = []
    texts: list[str] = []
    regions: list[Region] = []
    for y in (100, 225, 350, 475, 600):
        box = (650, y, 1100, y + 40)
        boxes.append(box)
        texts.append(f"R{y}")
        if y == 100:
            regions.append(Region("section_header", box, score=0.98))
    regions.append(Region("table", (650, 700, 1100, 850), score=0.98))
    # Left-column table at y=55 (above right column's local top heading R100 at y=100).
    regions.append(Region("table", (100, 55, 355, 215), score=0.98))
    boxes.append((100, 75, 355, 115))
    texts.append("LEFT_CELL")
    boxes.append((100, 240, 550, 280))
    texts.append("LEFT_HEAD")
    regions.append(Region("section_header", (100, 240, 550, 280), score=0.98))
    for y in (310, 425, 540, 655, 770):
        boxes.append((100, y, 550, y + 40))
        texts.append(f"L{y}")
    boxes.append((400, 960, 800, 1000))
    texts.append("SUMMARY")
    regions.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
    boxes.append((100, 1430, 1100, 1470))
    texts.append("END")

    page = build_page(
        "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
    ).page
    for a in page.assets:
        a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
    expected = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770 SUMMARY LATE END"
    plain = " ".join(page.text.split())
    html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
    assert plain == expected, plain
    assert html == expected, html


def test_local_column_heading_beside_taller_prior_column_is_not_a_global_section_break():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    boxes: list[tuple[int, int, int, int]] = []
    texts: list[str] = []
    regions: list[Region] = []
    # Right column runs continuously from y=100 down to y=640 with an anchored right table at y=700.
    for y in (100, 225, 350, 475, 600):
        boxes.append((650, y, 1100, y + 40))
        texts.append(f"R{y}")
    regions.append(Region("table", (650, 700, 1100, 850), score=0.98))
    boxes.append((650, 720, 1100, 760))
    texts.append("RIGHT_CELL")
    regions.append(Region("table", (100, 85, 355, 215), score=0.98))
    boxes.append((100, 105, 355, 145))
    texts.append("LEFT_CELL")
    # Local left-column heading at y=240 sits vertically beside the right column (y=100..640).
    boxes.append((100, 240, 550, 280))
    texts.append("LEFT_HEAD")
    regions.append(Region("section_header", (100, 240, 550, 280), score=0.98))
    for y in (310, 425, 540, 655, 770):
        boxes.append((100, y, 550, y + 40))
        texts.append(f"L{y}")
    boxes.append((100, 960, 1100, 1000))
    texts.append("SUMMARY")
    regions.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
    boxes.append((100, 1430, 1100, 1470))
    texts.append("END")

    page = build_page(
        "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
    ).page
    for a in page.assets:
        a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
    expected = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770 SUMMARY LATE END"
    plain = " ".join(page.text.split())
    html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
    assert plain == expected, plain
    assert html == expected, html


def test_short_table_cell_places_before_offset_local_column_heading_using_column_extent():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    expected = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770 SUMMARY LATE END"
    for table_x2, cell_x0, cell_x2 in ((550, 120, 210), (355, 100, 355)):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        for y in (100, 225, 350, 475, 600):
            box = (650, y, 1100, y + 40)
            boxes.append(box)
            texts.append(f"R{y}")
            if y == 475:
                regions.append(Region("section_header", box, score=0.98))
        regions.append(Region("table", (650, 700, 1100, 850), score=0.98))
        regions.append(Region("table", (100, 85, table_x2, 215), score=0.98))
        boxes.append((cell_x0, 105, cell_x2, 145))
        texts.append("LEFT_CELL")
        # Right-aligned local heading inside the left column (360..550) does not directly overlap the short cell.
        boxes.append((360, 240, 550, 280))
        texts.append("LEFT_HEAD")
        regions.append(Region("section_header", (360, 240, 550, 280), score=0.98))
        for y in (310, 425, 540, 655, 770):
            boxes.append((100, y, 550, y + 40))
            texts.append(f"L{y}")
        boxes.append((400, 960, 800, 1000))
        texts.append("SUMMARY")
        regions.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
        boxes.append((100, 1430, 1100, 1470))
        texts.append("END")

        page = build_page(
            "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for a in page.assets:
            a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        assert plain == expected, (table_x2, cell_x0, cell_x2, plain)
        assert html == expected, (table_x2, cell_x0, cell_x2, html)


def test_local_column_heading_after_full_width_intro_is_not_a_global_section_break():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    boxes: list[tuple[int, int, int, int]] = []
    texts: list[str] = []
    regions: list[Region] = []
    # Full-width intro above two columns where the right column begins with a local heading R100.
    boxes.append((100, 9, 1100, 49))
    texts.append("INTRO")
    for y in (100, 225, 350, 475, 600):
        box = (650, y, 1100, y + 40)
        boxes.append(box)
        texts.append(f"R{y}")
        if y == 100:
            regions.append(Region("section_header", box, score=0.98))
    regions.append(Region("table", (650, 700, 1100, 850), score=0.98))
    regions.append(Region("table", (100, 55, 355, 215), score=0.98))
    boxes.append((100, 75, 355, 115))
    texts.append("LEFT_CELL")
    boxes.append((100, 240, 550, 280))
    texts.append("LEFT_HEAD")
    regions.append(Region("section_header", (100, 240, 550, 280), score=0.98))
    for y in (310, 425, 540, 655, 770):
        boxes.append((100, y, 550, y + 40))
        texts.append(f"L{y}")
    boxes.append((100, 960, 1100, 1000))
    texts.append("SUMMARY")
    regions.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
    boxes.append((100, 1430, 1100, 1470))
    texts.append("END")

    page = build_page(
        "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
    ).page
    for a in page.assets:
        a.cells = [["LATE" if a.box[1] > 1100 else "RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
    expected = (
        "INTRO R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770 SUMMARY LATE END"
    )
    plain = " ".join(page.text.split())
    html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
    assert plain == expected, plain
    assert html == expected, html


def test_trailing_full_width_line_splits_from_column_after_leading_intro_separation():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page

    class _NoCouplets:
        def pairs(self, *args, **kwargs):
            return []

    expected = (
        "INTRO R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770 SUMMARY LATE END"
    )
    for right_anchor in (True, False):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        boxes.append((100, 9, 1100, 49))
        texts.append("INTRO")
        for y in (100, 225, 350, 475, 600):
            boxes.append((650, y, 1100, y + 40))
            texts.append(f"R{y}")
        regions.append(Region("table", (650, 700, 1100, 850), score=0.98))
        if right_anchor:
            boxes.append((650, 720, 1100, 760))
            texts.append("RIGHT_CELL")
        regions.append(Region("table", (100, 55, 355, 215), score=0.98))
        boxes.append((100, 75, 355, 115))
        texts.append("LEFT_CELL")
        # Narrow local heading in left column, full left prose below, unanchored spanning summary table,
        # and a trailing full-width END line that must split from the left column after INTRO separates.
        boxes.append((100, 240, 355, 280))
        texts.append("LEFT_HEAD")
        regions.append(Region("section_header", (100, 240, 355, 280), score=0.98))
        for y in (310, 425, 540, 655, 770):
            boxes.append((100, y, 550, y + 40))
            texts.append(f"L{y}")
        regions.append(Region("table", (400, 930, 800, 1070), score=0.98))
        regions.append(Region("table", (850, 1140, 1100, 1330), score=0.98))
        boxes.append((100, 1430, 1100, 1470))
        texts.append("END")

        page = build_page(
            "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for a in page.assets:
            label = (
                "LATE"
                if a.box[1] > 1100
                else "SUMMARY"
                if a.box[1] > 900
                else "RIGHT_TABLE"
                if a.box[0] > 600
                else "LEFT_TABLE"
            )
            a.cells = [[label]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        assert plain == expected, (right_anchor, plain)
        assert html == expected, (right_anchor, html)


def test_light_stroke_gap_check_preserves_shifted_white_digits_on_gray_backgrounds(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    font = ImageFont.truetype(str(font_path), 38 * 3) if font_path.is_file() else ImageFont.load_default(size=38 * 3)
    digits = "7316851290"
    ys = list(range(744, 43, -76))

    for level in (60, 128):
        for hidden in (False, True):
            image = Image.new("L", (900, 2400), 255)
            draw = ImageDraw.Draw(image)
            ops = "q 300 0 0 800 0 0 cm /Im Do Q "
            a, b = 50, 78
            mid = (a + b) / 2 + 6
            for y, digit in zip(ys, digits):
                draw.rectangle((30 * 3, (800 - y - 45) * 3, 130 * 3, (800 - y + 10) * 3), fill=level)
                draw.text((mid * 3, (800 - y + 3) * 3), digit, 255, font=font, anchor="ms")
                for pos in (a, b):
                    ops += f"q 1 g BT /F1 48 Tf {pos} {y} Td (I) Tj ET Q "
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 180 460 Td (HIDDEN OCR) Tj ET Q"

            src_pdf = tmp_path / f"shifted-{level}-{hidden}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(300, 800))
                img = pdf.make_stream(
                    image.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=900,
                    Height=2400,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(src_pdf)

            it = next(iter_pages(src_pdf))
            assert it.source is not None and it.source.scan and not it.source.has_text
            s = it.source.scale
            lines = [
                Line(tuple(round(c * s) for c in (46, 800 - y - 44, b + 16, 800 - y + 8)), f"I{d}I", f"I{d}I")
                for y, d in zip(ys, digits)
            ]
            page = Page("p0001", *it.image.size, lines, list(range(len(lines))), [], [], source=it.source)
            out_pdf = tmp_path / f"out-shifted-{level}-{hidden}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(src_pdf)) as doc:
                before = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                txt = doc[0].get_textpage().get_text_bounded()
                after = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            assert int(np.any(before != after, axis=-1).sum()) == 0
            for d in digits:
                assert f"I{d}I" in txt, (level, hidden, d, txt)
            assert txt.count("I1I") == 2, (level, hidden, txt)


def test_tight_highlight_borders_do_not_turn_white_paper_gap_into_duplicate_ocr(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for hidden in (False, True):
        for level in (0.5, 0.75):
            for ymin, ymax in ((541, 585), (543, 581), (544, 580), (545, 580)):
                for rule in (1, 2):
                    im = Image.new("L", (400, 600), 255)
                    ImageDraw.Draw(im).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
                    src_pdf = tmp_path / f"border-{hidden}-{level}-{ymin}-{ymax}-{rule}.pdf"
                    with pikepdf.Pdf.new() as pdf:
                        pg = pdf.add_blank_page(page_size=(400, 600))
                        img = pdf.make_stream(
                            im.tobytes(),
                            Type=Name.XObject,
                            Subtype=Name.Image,
                            ColorSpace=Name.DeviceGray,
                            BitsPerComponent=8,
                            Width=400,
                            Height=600,
                        )
                        pg.Resources = Dictionary(
                            XObject=Dictionary(Im=img),
                            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                        )
                        ops = (
                            "q 400 0 0 600 0 0 cm /Im Do Q "
                            f"q {level} g 17 {ymin} 132 {ymax - ymin} re f 158 {ymin} 159 {ymax - ymin} re f Q "
                            f"q 0 g 17 {ymax} 300 {rule} re f 17 {ymin - rule} 300 {rule} re f Q "
                            "q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q "
                        )
                        if hidden:
                            ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
                        pg.Contents = pdf.make_stream(ops.encode())
                        pdf.save(src_pdf)

                    it = next(iter_pages(src_pdf))
                    assert it.source is not None and it.source.scan
                    s = it.source.scale
                    page = Page(
                        "p0001",
                        *it.image.size,
                        [
                            Line(tuple(round(c * s) for c in (18, 17, 242, 60)), "PART TWO", "PART TWO"),
                            Line(tuple(round(c * s) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN"),
                        ],
                        [0, 1],
                        [],
                        [],
                        source=it.source,
                    )
                    out_pdf = tmp_path / f"out-border-{hidden}-{level}-{ymin}-{ymax}-{rule}.pdf"
                    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
                    with closing(pdfium.PdfDocument(src_pdf)) as doc:
                        before = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
                    with closing(pdfium.PdfDocument(out_pdf)) as doc:
                        txt = doc[0].get_textpage().get_text_bounded()
                        after = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
                    assert int(np.any(before != after, axis=-1).sum()) == 0
                    assert txt.count("PART TWO") == 1, (hidden, level, ymin, ymax, rule, txt)
                    assert "REAL SCAN" in txt


def test_wide_detected_line_over_uniform_highlight_suppresses_duplicates_but_keeps_margin_ink(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for hidden in (False, True):
        for with_margin_ink in (False, True):
            im = Image.new("L", (400, 600), 255)
            draw = ImageDraw.Draw(im)
            if with_margin_ink:
                draw.text((193, 22), "9", 0, font=ImageFont.load_default(size=36))
            src_pdf = tmp_path / f"wide-hl-{hidden}-{with_margin_ink}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=400,
                    Height=600,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                ops = (
                    "q 400 0 0 600 0 0 cm /Im Do Q "
                    "q 0.65 g 118 539 70 47 re f Q "
                    "q 0 g BT /F1 48 Tf 120 545 Td (I I I) Tj ET Q "
                )
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(src_pdf)

            it = next(iter_pages(src_pdf))
            assert it.source is not None and it.source.scan
            s = it.source.scale
            ocr_text = "I I I 9" if with_margin_ink else "I I I"
            page = Page(
                "p0001",
                *it.image.size,
                [Line((271, 33, 589, 175), ocr_text, ocr_text)],
                [0],
                [],
                [],
                source=it.source,
            )
            out_pdf = tmp_path / f"out-wide-hl-{hidden}-{with_margin_ink}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(src_pdf)) as doc:
                before = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                txt = doc[0].get_textpage().get_text_bounded()
                after = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            assert int(np.any(before != after, axis=-1).sum()) == 0
            if with_margin_ink:
                assert "I I I 9" in txt, (hidden, txt)
            else:
                assert txt.count("I I I") == 1, (hidden, txt)


def test_slightly_slanted_ruling_line_between_native_words_does_not_duplicate_ocr(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for hidden in (False, True):
        for offset in (1, 2, 4):
            im = Image.new("L", (400, 600), 255)
            ImageDraw.Draw(im).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
            src_pdf = tmp_path / f"slanted-rule-{hidden}-{offset}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=400,
                    Height=600,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                ops = (
                    "q 400 0 0 600 0 0 cm /Im Do Q "
                    f"q 0.5 g 154 530 m {154 + offset} 590 l 2 w S Q "
                    "q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q "
                )
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(src_pdf)

            it = next(iter_pages(src_pdf))
            assert it.source is not None and it.source.scan
            s = it.source.scale
            page = Page(
                "p0001",
                *it.image.size,
                [
                    Line(tuple(round(c * s) for c in (18, 17, 242, 60)), "PART TWO", "PART TWO"),
                    Line(tuple(round(c * s) for c in (20, 193, 270, 243)), "REAL SCAN", "REAL SCAN"),
                ],
                [0, 1],
                [],
                [],
                source=it.source,
            )
            out_pdf = tmp_path / f"out-slanted-rule-{hidden}-{offset}.pdf"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(src_pdf)) as doc:
                before = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                txt = doc[0].get_textpage().get_text_bounded()
                after = np.array(doc[0].render(scale=s).to_pil().convert("RGB"))
            assert int(np.any(before != after, axis=-1).sum()) == 0
            assert txt.count("PART TWO") == 1, (hidden, offset, txt)
            assert "REAL SCAN" in txt


def test_varwidth_glyph_slots_preserve_vertical_boxes_for_periods_and_commas_across_rotations(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    from pikepdf import Array, Dictionary, Name

    from waraqa.book import searchable_pdf as sp
    from waraqa.book import source as src_mod
    from waraqa.book.page import Source

    def _hit_and_sel(tp, rect: tuple[float, float, float, float]) -> tuple[str | None, str]:
        x, y, r, b = rect
        idx = pdfium_c.FPDFText_GetCharIndexAtPos(tp, (x + r) / 2.0, (y + b) / 2.0, 0.0, 0.0)
        ch = chr(pdfium_c.FPDFText_GetUnicode(tp, idx)) if idx >= 0 else None
        sel = tp.get_text_bounded(left=x, right=r, top=b, bottom=y).strip()
        return ch, sel

    for label in ("I.II", "A,B", "v1.2", "A.1:B"):
        for angle in (0, 90, 180, 270):
            orig = tmp_path / f"orig-{label}-{angle}.pdf"
            mix = tmp_path / f"mix-{label}-{angle}.pdf"
            out = tmp_path / f"out-{label}-{angle}.pdf"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 260))
                pg.Rotate = angle
                pg.CropBox = Array([10, 10, 386, 250])
                pg.Resources = Dictionary(
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
                )
                pg.Contents = pdf.make_stream(f"q BT /F1 17 Tf 100 Tz 0 Tc 25 195 Td ({label}) Tj ET Q ".encode())
                pdf.save(orig)
                pg.contents_add(b"q 1 g BT /F1 13 Tf 50 50 Td (HIDDEN OCR) Tj ET Q")
                pdf.save(mix)

            with closing(pdfium.PdfDocument(orig)) as doc:
                pg = doc[0]
                tp = pg.get_textpage()
                w, h = pg.get_size()
                before = np.array(pg.render(scale=2).to_pil().convert("RGB"))
                orig_boxes: list[tuple[str, tuple[float, float, float, float], tuple[str | None, str]]] = []
                for i in range(tp.count_chars()):
                    ch = chr(pdfium_c.FPDFText_GetUnicode(tp, i))
                    if ch.isspace():
                        continue
                    box = tp.get_charbox(i)
                    vx0, vy0, vx1, vy1 = src_mod._page_rect_to_view_box(pg, box)
                    rect = (vx0, h - vy1, vx1, h - vy0)
                    orig_boxes.append((ch, rect, _hit_and_sel(tp, box)))

            page = Page("p0001", int(w * 2), int(h * 2), [], [], [], [], source=Source(str(mix), 0, 2.0, False, False))
            assert sp.write_searchable_pdf([page], tmp_path, out) == 1

            with closing(pdfium.PdfDocument(out)) as doc:
                pg = doc[0]
                tp = pg.get_textpage()
                after = np.array(pg.render(scale=2).to_pil().convert("RGB"))
                assert int(np.any(before != after, axis=-1).sum()) == 0
                assert tp.get_text_bounded().strip() == label
                for ch, rect, (orig_hit, orig_sel) in orig_boxes:
                    hit, sel = _hit_and_sel(tp, rect)
                    if orig_hit == ch:
                        assert hit == ch, (label, angle, ch, hit, rect)
                    if orig_sel == ch:
                        assert sel == ch, (label, angle, ch, sel, rect)


def test_stretched_captions_and_ellipses_preserve_word_order_and_spacing(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Array, Dictionary, Name

    from waraqa.book import searchable_pdf as sp
    from waraqa.book.page import Source

    cases = [
        ("Vol. IV", 180, 250, 0, "Helvetica"),
        ("Fig. 1.2", 180, 250, 0, "Helvetica"),
        ("W. I", 180, 250, 0, "Helvetica"),
        ("...", 0, 100, 0, "Helvetica"),
        ("...", 180, 250, 0, "Helvetica"),
        ("...", 0, 100, 7, "Courier"),
        ("TEXT ... END", 180, 250, 0, "Helvetica"),
    ]
    for idx, (label, angle, tz, tc, style) in enumerate(cases):
        orig = tmp_path / f"orig-{idx}.pdf"
        mix = tmp_path / f"mix-{idx}.pdf"
        out = tmp_path / f"out-{idx}.pdf"
        with pikepdf.Pdf.new() as pdf:
            pg = pdf.add_blank_page(page_size=(400, 260))
            pg.Rotate = angle
            pg.CropBox = Array([10, 10, 386, 250])
            pg.Resources = Dictionary(
                Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name(f"/{style}")))
            )
            pg.Contents = pdf.make_stream(f"q BT /F1 17 Tf {tz} Tz {tc} Tc 25 195 Td ({label}) Tj ET Q ".encode())
            pdf.save(orig)
            pg.contents_add(b"q 1 g BT /F1 13 Tf 50 50 Td (HIDDEN OCR) Tj ET Q")
            pdf.save(mix)

        with closing(pdfium.PdfDocument(orig)) as doc:
            pg = doc[0]
            w, h = pg.get_size()
            orig_text = pg.get_textpage().get_text_bounded().strip()
            before = np.array(pg.render(scale=2).to_pil().convert("RGB"))

        page = Page("p0001", int(w * 2), int(h * 2), [], [], [], [], source=Source(str(mix), 0, 2.0, False, False))
        assert sp.write_searchable_pdf([page], tmp_path, out) == 1

        with closing(pdfium.PdfDocument(out)) as doc:
            pg = doc[0]
            out_text = pg.get_textpage().get_text_bounded().strip()
            after = np.array(pg.render(scale=2).to_pil().convert("RGB"))
        assert int(np.any(before != after, axis=-1).sum()) == 0
        assert out_text == orig_text, (label, angle, tz, orig_text, out_text)


def test_varwidth_ttf_hhea_summary_metrics_match_actual_glyph_outlines_and_notdef():
    import struct

    from waraqa.book.searchable_pdf import _build_varwidth_ttf, _ttf_checksum

    # Narrow glyphs whose advances are all smaller than GID 0's 500-unit advance, plus an empty space glyph.
    metrics = [(144, 364, 0, 800), (144, 145, 0, 800), (0, 250, 0, 0)]
    ttf = _build_varwidth_ttf(metrics)
    assert _ttf_checksum(ttf) == 0xB1B0AFBA

    num_tables = struct.unpack_from(">H", ttf, 4)[0]
    tables: dict[bytes, bytes] = {}
    for i in range(num_tables):
        tag, _, offset, length = struct.unpack_from(">4sIII", ttf, 12 + i * 16)
        tables[tag] = ttf[offset : offset + length]

    adv_max, min_lsb, min_rsb, x_max_extent = struct.unpack_from(">Hhhh", tables[b"hhea"], 10)
    # GID 0 (.notdef) has advance 500; non-empty GIDs have inset=2 -> x_lo=2, x_hi=142, rsb=min(364-142, 145-142)=3.
    assert (adv_max, min_lsb, min_rsb, x_max_extent) == (500, 2, 3, 142)

    head_xmin, head_ymin, head_xmax, head_ymax = struct.unpack_from(">hhhh", tables[b"head"], 36)
    assert (head_xmin, head_ymin, head_xmax, head_ymax) == (2, 0, 142, 800)


def test_unanchored_left_table_waits_for_left_column_when_right_column_starts_with_heading_below_intro():
    import re

    from waraqa.book.page import Asset, Page
    from waraqa.book.render import BookRenderer
    from waraqa.book.rules import order_page

    boxes: list[tuple[int, int, int, int]] = []
    texts: list[str] = []
    roles: dict[int, Role] = {}

    def _add(x0: int, x1: int, y0: int, text: str, heading: bool = False) -> None:
        idx = len(boxes)
        boxes.append((x0, y0, x1, y0 + 28))
        texts.append(text)
        roles[idx] = Role.HEADING if heading else Role.BODY

    _add(100, 1100, 9, "INTRO")
    for y in (100, 240, 360, 480, 600):
        _add(650, 1100, y, f"R{y}", heading=(y == 100))
    _add(100, 550, 240, "LEFT_HEAD", heading=True)
    for y in (310, 425, 540, 655, 770):
        _add(100, 550, y, f"L{y}")

    # Anchored right table (below right column) and unanchored left table at y=55..215 above LEFT_HEAD.
    rt_idx = len(boxes)
    boxes.append((700, 680, 1050, 708))
    texts.append("RIGHT_TABLE")
    roles[rt_idx] = Role.TABLE

    order = order_page(boxes, texts, 1200, 1600, roles)
    lines = [Line(b, t, t, role=roles[i]) for i, (b, t) in enumerate(zip(boxes, texts))]
    right_asset = Asset("table", (650, 660, 1100, 820), "rt.png", 1.0, cells=[["RIGHT_TABLE"]])
    left_asset = Asset("table", (100, 55, 550, 215), "lt.png", 1.0, cells=[["LEFT_TABLE"]])
    page = Page("p0001", 1200, 1600, lines, order, [], [right_asset, left_asset])

    expected = "INTRO R100 R240 R360 R480 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770"
    plain = " ".join(page.text.split())
    html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
    assert plain == expected, plain
    assert html == expected, html


def test_narrow_paragraph_in_same_column_does_not_disqualify_column_headings_for_short_table_cell():
    import re

    from waraqa.book.page import Asset, Page
    from waraqa.book.render import BookRenderer
    from waraqa.book.rules import order_page

    boxes: list[tuple[int, int, int, int]] = []
    texts: list[str] = []
    roles: dict[int, Role] = {}

    def _add(x0: int, x1: int, y0: int, text: str, role: Role = Role.BODY) -> None:
        idx = len(boxes)
        boxes.append((x0, y0, x1, y0 + 28))
        texts.append(text)
        roles[idx] = role

    for y in (100, 225, 350, 475, 600):
        _add(650, 1100, y, f"R{y}")
    _add(360, 550, 240, "LEFT_HEAD", Role.HEADING)
    _add(285, 550, 310, "L310")
    _add(100, 550, 425, "L425", Role.HEADING)
    for y in (540, 655, 770):
        _add(100, 550, y, f"L{y}")
    _add(700, 1050, 680, "RIGHT_CELL", Role.TABLE)
    _add(120, 210, 110, "LEFT_CELL", Role.TABLE)

    order = order_page(boxes, texts, 1200, 1600, roles)
    lines = [Line(b, t, t, role=roles[i]) for i, (b, t) in enumerate(zip(boxes, texts))]
    right_asset = Asset("table", (650, 660, 1100, 820), "rt.png", 1.0, cells=[["RIGHT_TABLE"]])
    left_asset = Asset("table", (100, 85, 550, 215), "lt.png", 1.0, cells=[["LEFT_TABLE"]])
    page = Page("p0001", 1200, 1600, lines, order, [], [right_asset, left_asset])

    expected = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFT_HEAD L310 L425 L540 L655 L770"
    plain = " ".join(page.text.split())
    html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
    assert plain == expected, plain
    assert html == expected, html


def test_slanted_rule_filter_preserves_tall_scanned_digits_in_gaps_and_margins(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

    def _font(px: int):
        return ImageFont.truetype(str(font_path), px) if font_path.is_file() else ImageFont.load_default(size=px)

    # 1. Gap case: 60 pt scanned digits between two 48 pt Helvetica 'I's with baseline lowered by 3 pt.
    for bg, fg in ((255, 0), (128, 255)):
        for hidden in (False, True):
            pdf_path = tmp_path / f"gap_tall_{bg}_{fg}_{int(hidden)}.pdf"
            im = Image.new("L", (300 * 3, 800 * 3), 255)
            draw = ImageDraw.Draw(im)
            f60 = _font(60 * 3)
            digits = "7316851290"
            lines_meta: list[tuple[tuple[int, int, int, int], str]] = []
            ops_parts = ["q 300 0 0 800 0 0 cm /Im Do Q "]
            for idx, d in enumerate(digits):
                y_pdf = 744 - idx * 76
                draw.rectangle((30 * 3, (800 - y_pdf - 51) * 3, 130 * 3, (800 - y_pdf + 16) * 3), fill=bg)
                draw.text((78 * 3, (800 - y_pdf + 3) * 3), d, fg, anchor="ms", font=f60)
                for pos in (50, 94):
                    ops_parts.append(f"q {1 if fg else 0} g BT /F1 48 Tf {pos} {y_pdf} Td (I) Tj ET Q ")
                lines_meta.append(((46, 800 - y_pdf - 46, 110, 800 - y_pdf + 10), f"I{d}I"))
            if hidden:
                ops_parts.append("q 1 g BT /F1 12 Tf 180 460 Td (HIDDEN OCR) Tj ET Q")
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(300, 800))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=300 * 3,
                    Height=800 * 3,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream("".join(ops_parts).encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            s = it.source.scale
            page = Page(
                "p0001",
                *it.image.size,
                [
                    Line((round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s)), txt, txt)
                    for (x0, y0, x1, y1), txt in lines_meta
                ],
                list(range(len(lines_meta))),
                [],
                [],
                source=it.source,
            )
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                extracted = doc[0].get_textpage().get_text_bounded()
            for d in digits:
                assert f"I{d}I" in extracted, (bg, fg, hidden, d, extracted)

    # 2. Margin case: 48 pt scanned '8' and '9' beside highlighted 48 pt Helvetica 'I I I'.
    f48 = _font(48 * 3)
    for d in ("8", "9"):
        for hidden in (False, True):
            pdf_path = tmp_path / f"margin_tall_{d}_{int(hidden)}.pdf"
            im = Image.new("L", (1200, 1800), 255)
            ImageDraw.Draw(im).text((190 * 3, 55 * 3), d, 0, anchor="ls", font=f48)
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0.65 g 118 539 70 47 re f Q "
                "q 0 g BT /F1 48 Tf 120 545 Td (I I I) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            ocr = f"I I I {d}"
            page = Page("p0001", *it.image.size, [Line((271, 33, 620, 175), ocr, ocr)], [0], [], [], source=it.source)
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                extracted = doc[0].get_textpage().get_text_bounded()
            assert d in extracted, (d, hidden, extracted)


def test_overlap_area_and_span_shortcuts_preserve_scanned_outer_suffixes(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

    def _font(px: int):
        return ImageFont.truetype(str(font_path), px) if font_path.is_file() else ImageFont.load_default(size=px)

    cases = [
        # (tag, label, digit, font_pt, digit_x, low, high)
        ("area_abc_9", "ABC", "9", 36, 224, 305, 697),
        ("area_abc_8", "ABC", "8", 36, 224, 305, 697),
        ("span_iii_1_319", "I I I", "1", 32, 186, 319, 567),
        ("span_iii_1_320", "I I I", "1", 32, 186, 320, 567),
        ("span_iii_9_340", "I I I", "9", 38, 188, 340, 585),
    ]
    for tag, label, d, fs, dx, low, high in cases:
        for hidden in (False, True):
            pdf_path = tmp_path / f"{tag}_{int(hidden)}.pdf"
            im = Image.new("L", (1200, 1800), 255)
            ImageDraw.Draw(im).text((dx * 3, 55 * 3), d, 0, anchor="ls", font=_font(fs * 3))
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0.65 g 118 539 70 47 re f Q "
                f"q 0 g BT /F1 48 Tf 120 545 Td ({label}) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            ocr = f"{label} {d}"
            page = Page("p0001", *it.image.size, [Line((low, 33, high, 175), ocr, ocr)], [0], [], [], source=it.source)
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                extracted = doc[0].get_textpage().get_text_bounded()
            assert d in extracted, (tag, hidden, extracted)


def test_local_column_heading_below_second_full_width_intro_does_not_flush_left_table_early():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(prior: str, global_header: bool, anchored: bool) -> None:
        bs: list[tuple[int, int, int, int]] = []
        ts: list[str] = []
        rs: list[Region] = []

        def _line(x0: int, x1: int, y: int, txt: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 32)
            bs.append(box)
            ts.append(txt)
            if head:
                rs.append(Region("section_header", box, score=0.98))

        def _table(x0: int, x1: int, y: int, y1: int, txt: str, anchor: tuple[int, int] | None = None) -> None:
            rs.append(Region("table", (x0, y, x1, y1), score=0.98))
            if anchor is not None:
                _line(anchor[0], anchor[1], y + 12, txt)

        expected: list[str] = ["TITLE"]
        _line(100, 1100, 15, "TITLE", head=True)
        if prior == "multi":
            for y in (90, 154, 218, 282, 346):
                _line(650, 1100, y, f"A{y}")
                expected.append(f"A{y}")
            for y in (90, 154, 218, 282, 346):
                _line(100, 550, y, f"B{y}")
                expected.append(f"B{y}")
        else:
            _line(650, 1100, 100, "A")
            _line(100, 1100, 200, "B")
            expected.extend(["A", "B"])

        y0 = 450
        _line(100, 1100, y0, "INTRO", head=global_header)
        expected.append("INTRO")
        for y in (100, 225, 350, 475, 600):
            _line(650, 1100, y0 + y, f"R{y}", head=(y == 100))
        _table(650, 1100, y0 + 700, y0 + 850, "RIGHT_CELL", (650, 1100))
        _table(100, 550, y0 + 55, y0 + 217, "LEFT_CELL", (120, 210) if anchored else None)
        _line(100, 550, y0 + 240, "LEFT_HEAD", head=True)
        for y in (310, 425, 540, 655, 770):
            _line(100, 550, y0 + y, f"L{y}")
        _line(100, 1100, y0 + 960, "END", head=True)

        page = build_page(
            "p1", Image.new("L", (1200, 1700), 255), Detections(bs, ts, ts, set(), rs), _NoCouplets()
        ).page
        for a in page.assets:
            a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub(r"<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        expected.extend(
            [
                "R100",
                "R225",
                "R350",
                "R475",
                "R600",
                "RIGHT_TABLE",
                "LEFT_TABLE",
                "LEFT_HEAD",
                "L310",
                "L425",
                "L540",
                "L655",
                "L770",
                "END",
            ]
        )
        want = " ".join(expected)
        assert plain == want, (prior, global_header, anchored, plain)
        assert html == want, (prior, global_header, anchored, html)

    for prior in ("multi", "narrow"):
        for global_header in (True, False):
            for anchored in (False, True):
                _run_case(prior, global_header, anchored)


def test_later_left_column_subheading_does_not_push_right_table_past_left_column():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(anchored: bool) -> None:
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 40)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        def _table(x0: int, x1: int, y0: int, y1: int) -> None:
            regions.append(Region("table", (x0, y0, x1, y1), score=0.98))

        for y in (100, 225, 350, 475, 600):
            _line(650, 1100, y, f"R{y}")
        _table(650, 1100, 785, 905)
        if anchored:
            _line(650, 1100, 805, "RIGHTCELL")
        _table(100, 550, 85, 215)
        _line(120, 210, 105, "LEFTCELL")
        _line(360, 550, 240, "LEFTHEAD", head=True)
        _line(285, 550, 310, "L310")
        _line(100, 550, 425, "L425", head=True)
        _line(100, 550, 540, "L540")
        _line(100, 550, 655, "L655", head=True)
        _line(100, 550, 770, "L770")
        _line(100, 1100, 960, "END")

        page = build_page(
            "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for a in page.assets:
            a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub(r"<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        want = "R100 R225 R350 R475 R600 RIGHT_TABLE LEFT_TABLE LEFTHEAD L310 L425 L540 L655 L770 END"
        assert plain == want, (anchored, plain)
        assert html == want, (anchored, html)

    for anchored in (True, False):
        _run_case(anchored)


def test_nonoverlapping_short_paragraphs_in_one_column_merge_into_single_column_cluster():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.page import _disjoint_column_clusters
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    for b in (250, 285, 286, 550):
        parts = [(650.0, 1100.0), (285.0, 550.0), (100.0, float(b)), (100.0, 550.0)]
        assert _disjoint_column_clusters(parts) == [(650.0, 1100.0), (100.0, 550.0)], b

    # Genuine three-column layout with a two-column spanning intro must stay three columns.
    three_cols = [(100.0, 350.0), (420.0, 670.0), (740.0, 990.0), (100.0, 670.0)]
    assert len(_disjoint_column_clusters(three_cols)) == 3

    def _run_case(short_end: int) -> None:
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 40)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        for y in (100, 225, 350, 475, 710):
            _line(650, 1100, y, f"R{y}")
        regions.append(Region("table", (650, 785, 1100, 905), score=0.98))
        _line(650, 1100, 805, "RIGHTCELL")
        regions.append(Region("table", (100, 85, 550, 215), score=0.98))
        _line(120, 210, 105, "LEFTCELL")
        _line(360, 550, 240, "LEFTHEAD", head=True)
        _line(285, 550, 310, "L310")
        _line(100, 550, 425, "L425", head=True)
        _line(100, short_end, 540, "L540")
        _line(100, 550, 655, "L655", head=True)
        _line(100, 550, 770, "L770")
        _line(100, 1100, 960, "END")

        page = build_page(
            "p1", Image.new("L", (1200, 1600), 255), Detections(boxes, texts, texts, set(), regions), _NoCouplets()
        ).page
        for a in page.assets:
            a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub(r"<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        want = "R100 R225 R350 R475 R710 RIGHT_TABLE LEFT_TABLE LEFTHEAD L310 L425 L540 L655 L770 END"
        assert plain == want, (short_end, plain)
        assert html == want, (short_end, html)

    for short_end in (285, 250, 286, 550):
        _run_case(short_end)


def test_searchable_pdf_glyph_slot_type_annotations_match_five_field_source_slots():
    import typing

    from waraqa.book import searchable_pdf as sp
    from waraqa.book import source as src

    positioned_ret = typing.get_type_hints(src._visible_text_runs_positioned)["return"]
    raster_ret = typing.get_type_hints(sp._visible_text_runs_for_raster)["return"]
    assert raster_ret == positioned_ret, (raster_ret, positioned_ret)
    assert sp._GlyphSlot == src._GlyphSlot == tuple[str, float, float, float, float]

    five_slot = tuple[str, float, float, float, float]
    three_slot = tuple[str, float, float]
    for fn, param in (
        (sp._add_text_layer, "prefix_runs"),
        (sp._run_oriented, "glyph_slots"),
        (sp._slot_metrics, "glyph_slots"),
    ):
        hint = typing.get_type_hints(fn)[param]
        hint_str = str(hint)
        assert "tuple[str, float, float, float, float]" in hint_str, (fn.__name__, param, hint)
        assert "tuple[str, float, float]" in hint_str, (fn.__name__, param, hint)
        assert five_slot in typing.get_args(sp._GlyphSlotInput)
        assert three_slot in typing.get_args(sp._GlyphSlotInput)


def test_outer_margin_rescue_trims_covered_native_prefix_without_duplicating_native_text(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

    def _font(px: int):
        return ImageFont.truetype(str(font_path), px) if font_path.is_file() else ImageFont.load_default(size=px)

    cases = [
        (
            "abc_space_9",
            "ABC",
            "9",
            "ABC 9",
            36,
            224,
            305,
            697,
            (118.0, 540.0, 217.0, 585.0),
            (217.5, 540.0, 255.0, 585.0),
        ),
        (
            "abc_tight_8",
            "ABC",
            "8",
            "ABC8",
            36,
            224,
            305,
            697,
            (118.0, 540.0, 217.0, 585.0),
            (217.5, 540.0, 255.0, 585.0),
        ),
        (
            "iii_space_8",
            "I I I",
            "8",
            "I I I 8",
            44,
            190,
            271,
            620,
            (118.0, 540.0, 183.0, 585.0),
            (183.5, 540.0, 225.0, 585.0),
        ),
    ]
    for tag, label, d, ocr, fs, dx, low, high, native_sel, digit_sel in cases:
        for hidden in (False, True):
            pdf_path = tmp_path / f"trim_{tag}_{int(hidden)}.pdf"
            im = Image.new("L", (1200, 1800), 255)
            ImageDraw.Draw(im).text((dx * 3, 55 * 3), d, 0, anchor="ls", font=_font(fs * 3))
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0.65 g 118 539 70 47 re f Q "
                f"q 0 g BT /F1 48 Tf 120 545 Td ({label}) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            page = Page("p0001", *it.image.size, [Line((low, 33, high, 175), ocr, ocr)], [0], [], [], source=it.source)
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                tp = doc[0].get_textpage()
                full_text = tp.get_text_bounded()
                native_text = tp.get_text_bounded(*native_sel)
                digit_text = tp.get_text_bounded(*digit_sel)
            assert full_text.count(label) == 1, (tag, hidden, full_text)
            assert d in full_text, (tag, hidden, full_text)
            assert native_text.strip() == label, (tag, hidden, native_text)
            assert digit_text.strip() == d, (tag, hidden, digit_text)


def test_shorter_straight_vertical_and_slanted_dividers_do_not_duplicate_native_heading(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    for hidden in (False, True):
        for offset in (0, 2):
            for pad in (4, 5, 6, 8):
                pdf_path = tmp_path / f"short_rule_{pad}_{offset}_{int(hidden)}.pdf"
                im = Image.new("L", (400, 600), 255)
                ImageDraw.Draw(im).text((25, 200), "REAL SCAN", 0, font=ImageFont.load_default(size=36))
                ops = (
                    "q 400 0 0 600 0 0 cm /Im Do Q "
                    f"q 0.5 g 154 {545 - pad} m {154 + offset} {580 + pad} l 2 w S Q "
                    "q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q "
                )
                if hidden:
                    ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
                with pikepdf.Pdf.new() as pdf:
                    pg = pdf.add_blank_page(page_size=(400, 600))
                    img = pdf.make_stream(
                        im.tobytes(),
                        Type=Name.XObject,
                        Subtype=Name.Image,
                        ColorSpace=Name.DeviceGray,
                        BitsPerComponent=8,
                        Width=400,
                        Height=600,
                    )
                    pg.Resources = Dictionary(
                        XObject=Dictionary(Im=img),
                        Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                    )
                    pg.Contents = pdf.make_stream(ops.encode())
                    pdf.save(pdf_path)

                it = next(iter_pages(pdf_path))
                assert it.source is not None and it.source.scan
                s = it.source.scale
                page = Page(
                    "p0001",
                    *it.image.size,
                    [
                        Line(
                            (round(18 * s), round(17 * s), round(242 * s), round(60 * s)),
                            "PART TWO",
                            "PART TWO",
                        ),
                        Line(
                            (round(20 * s), round(193 * s), round(270 * s), round(243 * s)),
                            "REAL SCAN",
                            "REAL SCAN",
                        ),
                    ],
                    [0, 1],
                    [],
                    [],
                    source=it.source,
                )
                out_pdf = tmp_path / f"out_{pdf_path.name}"
                assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
                with closing(pdfium.PdfDocument(out_pdf)) as doc:
                    extracted = doc[0].get_textpage().get_text_bounded()
                assert extracted.count("PART TWO") == 1, (pad, offset, hidden, extracted)
                assert "REAL SCAN" in extracted, (pad, offset, hidden, extracted)


def test_outer_margin_ink_check_uses_local_line_and_native_height_despite_small_body_lines(tmp_path: Path):
    from contextlib import closing

    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")

    def _font(px: int):
        return ImageFont.truetype(str(font_path), px) if font_path.is_file() else ImageFont.load_default(size=px)

    for baseline in (55, 32):
        for hidden in (False, True):
            pdf_path = tmp_path / f"small_body_suffix_{baseline}_{int(hidden)}.pdf"
            im = Image.new("L", (1200, 1800), 255)
            draw = ImageDraw.Draw(im)
            draw.text((220 * 3, baseline * 3), "9", 0, anchor="ls", font=_font(18 * 3))
            extras: list[Line] = []
            body_font = _font(36)
            for u in (120, 150, 180, 210, 240):
                draw.text((80 * 3, u * 3), "A SMALLER SCANNED LINE", 0, anchor="ls", font=body_font)
                extras.append(
                    Line(
                        (
                            round(76 * 200 / 72),
                            round((u - 12) * 200 / 72),
                            round(255 * 200 / 72),
                            round((u + 3) * 200 / 72),
                        ),
                        "A SMALLER SCANNED LINE",
                        "A SMALLER SCANNED LINE",
                    )
                )
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0.65 g 118 539 70 47 re f Q "
                "q 0 g BT /F1 48 Tf 120 545 Td (ABC) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            lines = [Line((305, 33, 680, 175), "ABC 9", "ABC 9"), *extras]
            page = Page("p0001", *it.image.size, lines, list(range(len(lines))), [], [], source=it.source)
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                extracted = doc[0].get_textpage().get_text_bounded()
            assert "9" in extracted, (baseline, hidden, extracted)
            assert extracted.count("ABC") == 1, (baseline, hidden, extracted)


def test_two_column_heading_does_not_merge_concurrent_columns_when_third_column_is_wider():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.page import _disjoint_column_clusters
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(rw: int, span: str, anchor: bool) -> None:
        rx = 600 + rw
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 32)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        _line(100, 550 if span == "partial" else rx, 30, "INTRO", head=True)
        for tag, x0, x1 in (("R", 600, rx), ("M", 350, 550)):
            for y in (125, 225, 325, 425, 525):
                _line(x0, x1, y, f"{tag}{y}")
        regions.append(Region("table", (100, 90, 300, 177), score=0.98))
        if anchor:
            _line(130, 250, 107, "LEFTCELL")
        for y in (225, 325, 425, 525):
            _line(100, 300, y, f"L{y}")
        _line(100, rx, 760, "END", head=True)

        page = build_page(
            "p1",
            Image.new("L", (1100, 1500), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        for a in page.assets:
            a.cells = [["LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        want = "INTRO R125 R225 R325 R425 R525 M125 M225 M325 M425 M525 LEFT_TABLE L225 L325 L425 L525 END"
        assert plain == want, (rw, span, anchor, plain)
        assert html == want, (rw, span, anchor, html)

    for rw in (230, 270, 281, 282, 300, 340):
        rx = 600 + rw
        # A heading bridge without vertical non-concurrency evidence must not merge disjoint prose columns.
        assert _disjoint_column_clusters(
            [(600.0, float(rx)), (350.0, 550.0), (100.0, 300.0)],
            bridge_spans=[(100.0, 550.0)],
        ) == [(600.0, float(rx)), (350.0, 550.0), (100.0, 300.0)], rw

        for span in ("full", "partial"):
            for anchor in (True, False):
                _run_case(rw, span, anchor)


def test_unequal_columns_merge_nonconcurrent_prose_fragments_and_respect_table_region():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(right: int, short_end: int, *, full_l770: bool = True, headings_span: bool = True) -> None:
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 40)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        for y in (100, 225, 350, 475, 710):
            _line(right, 1100, y, f"R{y}")
        regions.append(Region("table", (right, 785, 1100, 905), score=0.98))
        _line(right, 1100, 805, "RIGHTCELL")
        regions.append(Region("table", (100, 85, 550, 215), score=0.98))
        _line(120, 210, 105, "LEFTCELL")
        _line(360, 550, 240, "LEFTHEAD", head=True)
        _line(285, 550, 310, "L310")
        _line(100 if headings_span else 285, 550, 425, "L425", head=True)
        _line(100, short_end, 540, "L540")
        _line(100 if headings_span else 285, 550, 655, "L655", head=True)
        _line(100 if full_l770 else 285, 550, 770, "L770")
        _line(100, 1100, 960, "END")

        page = build_page(
            "p1",
            Image.new("L", (1200, 1600), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        for a in page.assets:
            a.cells = [["RIGHT_TABLE" if a.box[0] > 600 else "LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        want = (
            "R100 R225 R350 R475 R710 RIGHT_TABLE LEFT_TABLE LEFTHEAD L310 L425 L540 L655 L770 END"
            if (full_l770 or headings_span)
            else "R100 R225 R350 R475 R710 RIGHT_TABLE LEFT_TABLE LEFTHEAD L310 L425 L655 L770 L540 END"
        )
        assert plain == want, (right, short_end, full_l770, headings_span, plain)
        assert html == want, (right, short_end, full_l770, headings_span, html)

    for right in (650, 770, 818, 819, 820, 850):
        for short_end in (250, 285, 286, 550):
            _run_case(right, short_end)

    # Even when no left-column prose or heading spans the full column, the enclosing table region matches its column.
    _run_case(850, 250, full_l770=False, headings_span=False)


def test_wider_antialiased_straight_and_slanted_dividers_do_not_duplicate_native_heading(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    scan_font = ImageFont.truetype(str(font_path), 72) if font_path.is_file() else ImageFont.load_default(size=72)

    for hidden in (False, True):
        for offset in (0, 2):
            for width in (3.0, 3.25, 3.5, 4.0):
                for pad in (5, 12):
                    pdf_path = tmp_path / f"wide_div_{int(hidden)}_{offset}_{width}_{pad}.pdf"
                    im = Image.new("L", (1200, 1800), 255)
                    ImageDraw.Draw(im).text((80 * 3, 210 * 3), "REAL SCAN", 0, anchor="ls", font=scan_font)
                    y0, y1 = 545 - pad, 580 + pad
                    ops = (
                        "q 400 0 0 600 0 0 cm /Im Do Q "
                        f"q 0.5 G {width} w 154 {y0} m {154 + offset} {y1} l S Q "
                        "q 0 g BT /F1 48 Tf 20 545 Td (PART TWO) Tj ET Q "
                    )
                    if hidden:
                        ops += "q 1 g BT /F1 12 Tf 25 300 Td (HIDDEN OCR) Tj ET Q"
                    with pikepdf.Pdf.new() as pdf:
                        pg = pdf.add_blank_page(page_size=(400, 600))
                        img = pdf.make_stream(
                            im.tobytes(),
                            Type=Name.XObject,
                            Subtype=Name.Image,
                            ColorSpace=Name.DeviceGray,
                            BitsPerComponent=8,
                            Width=1200,
                            Height=1800,
                        )
                        pg.Resources = Dictionary(
                            XObject=Dictionary(Im=img),
                            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                        )
                        pg.Contents = pdf.make_stream(ops.encode())
                        pdf.save(pdf_path)

                    it = next(iter_pages(pdf_path))
                    assert it.source is not None and it.source.scan
                    lines = [
                        Line((50, 35, 760, 175), "PART TWO", "PART TWO"),
                        Line((220, 520, 720, 620), "REAL SCAN", "REAL SCAN"),
                    ]
                    page = Page("p0001", *it.image.size, lines, [0, 1], [], [], source=it.source)
                    out_pdf = tmp_path / f"out_{pdf_path.name}"
                    assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
                    with closing(pdfium.PdfDocument(pdf_path)) as doc:
                        before = np.array(doc[0].render(scale=it.source.scale).to_pil().convert("RGB"))
                    with closing(pdfium.PdfDocument(out_pdf)) as doc:
                        extracted = doc[0].get_textpage().get_text_bounded()
                        after = np.array(doc[0].render(scale=it.source.scale).to_pil().convert("RGB"))
                    assert int(np.any(before != after, axis=-1).sum()) == 0
                    assert extracted.count("PART TWO") == 1, (hidden, offset, width, pad, extracted)
                    assert "REAL SCAN" in extracted, (hidden, offset, width, pad, extracted)


def test_two_sided_outer_margin_ink_splits_ocr_around_native_label_without_duplication(tmp_path: Path):
    from contextlib import closing

    import numpy as np
    import pikepdf
    import pypdfium2 as pdfium
    from pikepdf import Dictionary, Name
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    font_path = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    font = ImageFont.truetype(str(font_path), 36 * 3) if font_path.is_file() else ImageFont.load_default(size=36 * 3)

    for hidden in (False, True):
        for ocr, want_text in (("9 ABC 8", "9 ABC 8"), ("9ABC8", "9ABC8")):
            pdf_path = tmp_path / f"both_sides_{int(hidden)}_{ocr.replace(' ', '_')}.pdf"
            im = Image.new("L", (1200, 1800), 255)
            draw = ImageDraw.Draw(im)
            draw.text((94 * 3, 55 * 3), "9", 0, anchor="ls", font=font)
            draw.text((224 * 3, 55 * 3), "8", 0, anchor="ls", font=font)
            ops = (
                "q 400 0 0 600 0 0 cm /Im Do Q "
                "q 0.65 g 118 539 70 47 re f Q "
                "q 0 g BT /F1 48 Tf 120 545 Td (ABC) Tj ET Q "
            )
            if hidden:
                ops += "q 1 g BT /F1 12 Tf 25 350 Td (HIDDEN OCR) Tj ET Q"
            with pikepdf.Pdf.new() as pdf:
                pg = pdf.add_blank_page(page_size=(400, 600))
                img = pdf.make_stream(
                    im.tobytes(),
                    Type=Name.XObject,
                    Subtype=Name.Image,
                    ColorSpace=Name.DeviceGray,
                    BitsPerComponent=8,
                    Width=1200,
                    Height=1800,
                )
                pg.Resources = Dictionary(
                    XObject=Dictionary(Im=img),
                    Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica)),
                )
                pg.Contents = pdf.make_stream(ops.encode())
                pdf.save(pdf_path)

            it = next(iter_pages(pdf_path))
            assert it.source is not None and it.source.scan
            page = Page("p0001", *it.image.size, [Line((242, 33, 697, 175), ocr, ocr)], [0], [], [], source=it.source)
            out_pdf = tmp_path / f"out_{pdf_path.name}"
            assert write_searchable_pdf([page], tmp_path, out_pdf) == 1
            with closing(pdfium.PdfDocument(pdf_path)) as doc:
                before = np.array(doc[0].render(scale=it.source.scale).to_pil().convert("RGB"))
            with closing(pdfium.PdfDocument(out_pdf)) as doc:
                tp = doc[0].get_textpage()
                full_text = tp.get_text_bounded().strip()
                native_sel = tp.get_text_bounded(120, 540, 217, 585).strip()
                left_sel = tp.get_text_bounded(82, 540, 118, 585).strip()
                right_sel = tp.get_text_bounded(218, 540, 255, 585).strip()
                after = np.array(doc[0].render(scale=it.source.scale).to_pil().convert("RGB"))
            assert int(np.any(before != after, axis=-1).sum()) == 0
            assert full_text == want_text, (hidden, ocr, full_text)
            assert full_text.count("ABC") == 1, (hidden, ocr, full_text)
            assert native_sel == "ABC", (hidden, ocr, native_sel)
            assert left_sel == "9", (hidden, ocr, left_sel)
            assert right_sel == "8", (hidden, ocr, right_sel)


def test_minor_table_region_overhang_does_not_steal_table_into_adjacent_column():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    def _run_case(region_end: int, table_end: int, span: str, anchor: bool) -> None:
        rx = 600 + 270
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 32)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))

        _line(100, 550 if span == "partial" else rx, 30, "INTRO", head=True)
        for tag, x0, x1 in (("R", 600, rx), ("M", 350, 550)):
            for y in (125, 225, 325, 425, 525):
                _line(380 if y == 125 and tag == "M" else x0, x1, y, f"{tag}{y}")
        regions.append(Region("table", (100, 90, region_end, table_end), score=0.98))
        if anchor:
            _line(130, 250, 107, "LEFTCELL")
        for y in (225, 325, 425, 525):
            _line(100, 300, y, f"L{y}")
        _line(100, rx, 760, "END", head=True)

        page = build_page(
            "p1",
            Image.new("L", (1100, 1500), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        for a in page.assets:
            a.cells = [["LEFT_TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        want = "INTRO R125 R225 R325 R425 R525 M125 M225 M325 M425 M525 LEFT_TABLE L225 L325 L425 L525 END"
        assert plain == want, (region_end, table_end, span, anchor, plain)
        assert html == want, (region_end, table_end, span, anchor, html)

    for table_end in (155, 177):
        for region_end in (300, 350, 351, 355, 364, 375):
            for span in ("full", "partial"):
                for anchor in (True, False):
                    _run_case(region_end, table_end, span, anchor)


def test_repeated_edge_digits_still_split_around_unique_interior_native_span(tmp_path):
    import numpy as np
    import pikepdf
    import pypdfium2 as pf
    from PIL import Image, ImageDraw, ImageFont

    from waraqa.book.page import Line, Page, Source
    from waraqa.book.searchable_pdf import _split_matching_native_interior, write_searchable_pdf

    assert _split_matching_native_interior("998", "9") == ("9", False, "8", False)
    assert _split_matching_native_interior("999", "9") == ("9", False, "9", False)
    assert _split_matching_native_interior("799", "9") == ("7", False, "9", False)
    assert _split_matching_native_interior("887", "8") == ("8", False, "7", False)
    assert _split_matching_native_interior("877", "7") == ("8", False, "7", False)
    assert _split_matching_native_interior("777", "7") == ("7", False, "7", False)
    assert _split_matching_native_interior("9 9 8", "9") == ("9", True, "8", True)
    assert _split_matching_native_interior("5558", "55") == ("5", False, "8", False)
    # Multiple plausible interior positions must keep the conservative fallback.
    assert _split_matching_native_interior("9999", "9") is None

    font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 144)
    for hidden in (False, True):
        for spaced in (False, True):
            for left_d, label, right_d in (("9", "9", "8"), ("9", "9", "9"), ("7", "9", "9"), ("8", "8", "7")):
                right_edge = 120 + round(26.7 * len(label)) + 7
                high = round((right_edge + 27) * 200 / 72)
                transcript = (" " if spaced else "").join((left_d, label, right_d))

                im = Image.new("L", (400 * 3, 600 * 3), 255)
                draw = ImageDraw.Draw(im)
                draw.text((94 * 3, 55 * 3), left_d, 0, anchor="ls", font=font)
                draw.text((right_edge * 3, 55 * 3), right_d, 0, anchor="ls", font=font)

                src_pdf = tmp_path / f"repeat_{int(hidden)}_{int(spaced)}_{left_d}{label}{right_d}.pdf"
                with pikepdf.Pdf.new() as pdf:
                    pg = pdf.add_blank_page(page_size=(400, 600))
                    img_stream = pdf.make_stream(
                        im.tobytes(),
                        Type=pikepdf.Name.XObject,
                        Subtype=pikepdf.Name.Image,
                        ColorSpace=pikepdf.Name.DeviceGray,
                        BitsPerComponent=8,
                        Width=im.width,
                        Height=im.height,
                    )
                    f1 = pikepdf.Dictionary(
                        Type=pikepdf.Name.Font,
                        Subtype=pikepdf.Name.Type1,
                        BaseFont=pikepdf.Name.Helvetica,
                    )
                    pg.Resources = pikepdf.Dictionary(
                        XObject=pikepdf.Dictionary(Im=img_stream),
                        Font=pikepdf.Dictionary(F1=f1),
                    )
                    ops = f"q 400 0 0 600 0 0 cm /Im Do Q BT /F1 48 Tf 120 545 Td ({label}) Tj ET "
                    if hidden:
                        ops += "BT 3 Tr /F1 18 Tf 20 120 Td (STALE) Tj ET "
                    pg.Contents = pdf.make_stream(ops.encode())
                    pdf.save(src_pdf)

                scale = 200 / 72
                box = (round(94 * scale), 36, high, 242)
                page = Page(
                    "p0001",
                    round(400 * scale),
                    round(600 * scale),
                    [Line(box, transcript, transcript)],
                    [0],
                    [],
                    [],
                    source=Source(str(src_pdf), 0, scale, has_text=False, scan=True),
                )
                out_pdf = tmp_path / f"out_{src_pdf.name}"
                write_searchable_pdf([page], tmp_path, out_pdf)

                src_doc = pf.PdfDocument(src_pdf)
                out_doc = pf.PdfDocument(out_pdf)
                try:
                    extracted = out_doc[0].get_textpage().get_text_bounded()
                    src_arr = np.asarray(src_doc[0].render(scale=1).to_pil().convert("RGB"))
                    out_arr = np.asarray(out_doc[0].render(scale=1).to_pil().convert("RGB"))
                finally:
                    src_doc.close()
                    out_doc.close()
                assert "".join(extracted.split()) == "".join(transcript.split()), (
                    hidden,
                    spaced,
                    transcript,
                    extracted,
                )
                assert int(np.any(src_arr != out_arr, axis=-1).sum()) == 0


def test_minor_overhang_on_bottom_table_does_not_create_false_spanning_continuation_boundary():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, build_page
    from waraqa.book.layout_detector import Region
    from waraqa.book.page import column_continuation_end_y
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_a):
            return []

    # Direct continuation-boundary check: 1–42 px graze on M (350..550) from R table (508..870) is not spanning,
    # whereas a genuine full-width spanning table (100..870) still caps the vertical boundary.
    assert column_continuation_end_y((600, 125, 870), (350, 125, 550), [(549, 500, 870)], section_end_y=760) == 760
    assert column_continuation_end_y((600, 125, 870), (350, 125, 550), [(508, 500, 870)], section_end_y=760) == 760
    assert column_continuation_end_y((600, 125, 870), (350, 125, 550), [(100, 500, 870)], section_end_y=760) == 500

    def _run_case(owner: str, side: str, span: str | None, over: int) -> None:
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        want: list[str] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            box = (x0, y, x1, y + 32)
            boxes.append(box)
            texts.append(name)
            if head:
                regions.append(Region("section_header", box, score=0.98))
            want.append(name)

        if span:
            _line(100, 870 if span == "full" else 550, 30, "INTRO", head=True)
        for tag, x0, x1 in (("R", 600, 870), ("M", 350, 550), ("L", 100, 300)):
            times = (125, 225, 325, 425, 525)
            if tag == owner:
                lo = x0 - (50 + over if side == "left" else 0)
                hi = x1 + (50 + over if side == "right" else 0)
                regions.append(Region("table", (lo, 525 - 25, hi, 525 + 49), score=0.98))
            for idx, y in enumerate(times):
                if tag == owner and idx == 4:
                    want.append("TABLE")
                else:
                    _line(x0, x1, y, f"{tag}{y}")
        _line(100, 870, 760, "END", head=True)

        page = build_page(
            "p1",
            Image.new("L", (1100, 1500), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        for a in page.assets:
            a.cells = [["TABLE"]]
        plain = " ".join(page.text.split())
        html = " ".join(re.sub("<[^>]+>", " ", BookRenderer().render([page])[0]).split())
        expected = " ".join(want)
        assert plain == expected, (owner, side, span, over, plain)
        assert html == expected, (owner, side, span, over, html)

    for owner, side in (("R", "left"), ("M", "left")):
        for span in ("full", "partial", None):
            for over in (0, 1, 25, 42):
                _run_case(owner, side, span, over)


def test_two_column_adjacent_tables_with_minor_gutter_overhang_keep_reading_order():
    import re

    from PIL import Image

    from waraqa.book.analyze import Detections, Region, build_page
    from waraqa.book.render import BookRenderer

    class _NoCouplets:
        def pairs(self, *_args, **_kwargs):
            return []

    def _run(left_over: int, right_over: int, anchor_right: bool, anchor_left: bool, with_header: bool):
        boxes: list[tuple[int, int, int, int]] = []
        texts: list[str] = []
        regions: list[Region] = []
        want: list[str] = []

        def _line(x0: int, x1: int, y: int, name: str, head: bool = False) -> None:
            b = (x0, y, x1, y + 32)
            boxes.append(b)
            texts.append(name)
            if head:
                regions.append(Region("section_header", b, score=0.98))
            if not name.endswith("CELL"):
                want.append(name)

        if with_header:
            _line(100, 1100, 30, "INTRO", head=True)
        for y in (125, 225, 325, 425, 525):
            _line(650, 1100, y, f"R{y}")
        regions.append(Region("table", (550 - right_over, 600, 1100, 680), score=0.98))
        if anchor_right:
            _line(710, 1020, 620, "RCELL")
        want.append("RIGHT")
        regions.append(Region("table", (100, 95, 650 + left_over, 175), score=0.98))
        if anchor_left:
            _line(190, 450, 125, "LCELL")
        want.append("LEFT")
        for y in (225, 325, 425, 525, 625, 725):
            _line(100, 550, y, f"L{y}")
        _line(100, 1100, 865, "END", head=True)

        p = build_page(
            "p1",
            Image.new("L", (1200, 1600), 255),
            Detections(boxes, texts, texts, set(), regions),
            _NoCouplets(),
        ).page
        for a in p.assets:
            a.cells = [["LEFT" if a.box[0] < 300 else "RIGHT"]]
        plain = " ".join(p.text.split())
        html = " ".join(re.sub(r"<[^>]+>", " ", BookRenderer().render([p])[0]).split())
        return plain, html, " ".join(want)

    for anchor_right, anchor_left in ((False, True), (True, False)):
        for with_header in (False, True):
            for left_over, right_over in ((-100, 1), (1, -100), (15, 0), (50, 50), (90, 90)):
                plain, html, expected = _run(left_over, right_over, anchor_right, anchor_left, with_header)
                assert plain == expected, (anchor_right, anchor_left, with_header, left_over, right_over, plain)
                assert html == expected, (anchor_right, anchor_left, with_header, left_over, right_over, html)


def test_paths_helpers_collision_index_and_benchmark_read_guards(tmp_path: Path):
    import hashlib
    import os

    import pytest

    from eval import benchmark
    from waraqa.book._paths import (
        _check_destination_file_type,
        _check_regular_read_target,
        _cleanup_empty_dirs,
        _copy_and_hash_regular_file,
        _file_sha256,
        _InputProtectionIndex,
        _mkdir_tracked,
        _validate_safe_component,
    )

    real_file = tmp_path / "real.pdf"
    payload = b"%PDF-1.4\nhello world\n"
    real_file.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()
    assert _file_sha256(real_file) == expected_sha

    link1 = tmp_path / "hop1.pdf"
    link2 = tmp_path / "hop2.pdf"
    link1.symlink_to(real_file)
    link2.symlink_to(link1)
    hard = tmp_path / "hard.pdf"
    os.link(real_file, hard)

    # _file_sha256 refuses symlinks; _copy_and_hash_regular_file follows input symlinks safely.
    with pytest.raises(ValueError, match="symlink"):
        _file_sha256(link1)
    snap = tmp_path / "snap.pdf"
    assert _copy_and_hash_regular_file(link2, snap) == expected_sha
    assert snap.read_bytes() == payload

    # _InputProtectionIndex detects direct paths, symlink chains, targets, and hard links.
    idx = _InputProtectionIndex([link2])
    assert idx.colliding_source(link2) == link2
    assert idx.colliding_source(link1) == link2
    assert idx.colliding_source(real_file) == link2
    assert idx.colliding_source(hard) == link2
    assert idx.colliding_source(tmp_path / "other.pdf") is None

    # Destination type & safe-component checks reject symlinks, directories, FIFOs, and traversal names.
    with pytest.raises(ValueError, match="symlink"):
        _check_destination_file_type(link1)
    with pytest.raises(ValueError, match="non-regular"):
        _check_destination_file_type(tmp_path)
    for bad in ("", ".", "..", "a/b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError):
            _validate_safe_component(bad)

    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="non-regular"):
        _check_regular_read_target(fifo)
    with pytest.raises(ValueError, match="non-regular"):
        _check_destination_file_type(fifo)
    with pytest.raises(ValueError, match="non-regular"):
        _file_sha256(fifo)

    # Benchmark refuses FIFO or dangling symlink manifest and FIFO ground-truth files without blocking.
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    os.mkfifo(pred_dir / "manifest.json")
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    (truth_dir / "p0001.txt").write_text("ok\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-regular"):
        benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)])
    (pred_dir / "manifest.json").unlink()
    (pred_dir / "manifest.json").symlink_to(tmp_path / "does_not_exist.json")
    with pytest.raises(FileNotFoundError):
        benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(truth_dir)])
    (pred_dir / "manifest.json").unlink()
    fifo_truth = tmp_path / "fifo_truth"
    fifo_truth.mkdir()
    os.mkfifo(fifo_truth / "p0001.txt")
    with pytest.raises(ValueError, match="non-regular"):
        benchmark.main(["pages", "--pred-dir", str(pred_dir), "--truth-dir", str(fifo_truth)])

    # POSIX directory-symlink + '..' traversal resolves the real target (never collapsing '..' lexically first).
    deep_parent = tmp_path / "real_root" / "sub"
    deep_parent.mkdir(parents=True)
    real_via_dotdot = tmp_path / "real_root" / "target.png"
    real_via_dotdot.write_bytes(b"real")
    decoy_lex = tmp_path / "target.png"
    decoy_lex.write_bytes(b"decoy")
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(deep_parent)
    traversed = dir_link / ".." / "target.png"
    idx_dotdot = _InputProtectionIndex([traversed])
    assert idx_dotdot.colliding_source(real_via_dotdot) == traversed
    assert idx_dotdot.colliding_source(dir_link) == traversed
    assert idx_dotdot.colliding_source(decoy_lex) is None

    # Tracked mkdir + rollback removes only newly created empty dirs.
    nested = tmp_path / "new_a" / "new_b"
    created = _mkdir_tracked(nested)
    assert created == [tmp_path / "new_a", nested]
    _cleanup_empty_dirs(created)
    assert not (tmp_path / "new_a").exists()


def test_versioned_page_schema_immutable_source_and_pdf_sha256_capture(tmp_path: Path):
    import dataclasses
    import hashlib

    import pytest
    from PIL import Image

    from waraqa.book.page import SCHEMA_VERSION
    from waraqa.book.source import iter_pages

    # PDF input captures canonical resolved path and exact SHA-256 digest on an immutable Source.
    real_pdf = tmp_path / "volume1.pdf"
    Image.new("RGB", (200, 300), "white").save(real_pdf)
    pdf_sha = hashlib.sha256(real_pdf.read_bytes()).hexdigest()
    pdf_alias = tmp_path / "alias.pdf"
    pdf_alias.symlink_to(real_pdf)

    item = next(iter_pages(pdf_alias))
    assert item.source is not None
    assert item.source.pdf == str(real_pdf.resolve())
    assert item.source.sha256 == pdf_sha
    assert item.source_path == str(real_pdf.resolve())
    assert item.image_path is None
    assert item.name == "alias_p0001"
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.source.pdf = "other.pdf"  # type: ignore[misc]

    # Standalone image captures canonical image_path with source=None and derived source_path.
    real_img = tmp_path / "scan.png"
    Image.new("L", (120, 160), 255).save(real_img)
    img_item = next(iter_pages(real_img))
    assert img_item.source is None
    assert img_item.image_path == str(real_img.resolve())
    assert img_item.source_path == str(real_img.resolve())

    # Page cannot hold both source and image_path simultaneously.
    with pytest.raises(ValueError, match="both source and image_path"):
        Page("p0001", 200, 300, [], [], [], [], source=item.source, image_path=str(real_img))

    # Pure serialization writes schema_version=1 and reloads offline even after the PDF is deleted.
    pg = Page(
        "p0001",
        200,
        300,
        [Line((10, 10, 180, 40), "مرحبا", "ابحرم", Role.BODY, start=True)],
        [0],
        [],
        [],
        source=item.source,
        source_name=item.name,
    )
    rec = pg.to_dict()
    assert rec["schema_version"] == SCHEMA_VERSION
    assert rec["image_path"] is None
    assert rec["source"] == {
        "pdf": str(real_pdf.resolve()),
        "sha256": pdf_sha,
        "index": 0,
        "scale": item.source.scale,
        "has_text": item.source.has_text,
        "scan": item.source.scan,
    }
    real_pdf.unlink()
    reloaded = Page.from_dict(rec)
    assert reloaded == pg
    assert reloaded.text == "مرحبا"
    assert reloaded.source_path == str(real_pdf.resolve())

    # Missing or unsupported schema_version fails with an actionable regeneration message.
    legacy_rec = dict(rec)
    legacy_rec.pop("schema_version")
    with pytest.raises(ValueError, match="regenerate into a fresh output directory"):
        Page.from_dict(legacy_rec)
    with pytest.raises(ValueError, match="unsupported page schema_version"):
        Page.from_dict({**rec, "schema_version": 99})
    with pytest.raises(ValueError, match="unsupported page schema_version"):
        Page.from_dict({**rec, "schema_version": True})
    with pytest.raises(ValueError, match="sha256"):
        Page.from_dict({**rec, "source": {**rec["source"], "sha256": "not-a-digest"}})


def test_standalone_searchable_pdf_verifies_sha256_snapshots_and_guards_destinations(tmp_path: Path):
    import os

    import pytest
    from PIL import Image

    from waraqa.book.page import Source
    from waraqa.book.searchable_pdf import write_searchable_pdf
    from waraqa.book.source import iter_pages

    src_pdf = tmp_path / "book.pdf"
    Image.new("RGB", (200, 300), "red").save(src_pdf)
    orig_bytes = src_pdf.read_bytes()
    item = next(iter_pages(src_pdf))
    assert item.source is not None and item.source.sha256 is not None

    img_input = tmp_path / "cover.png"
    Image.new("L", (100, 100), 255).save(img_input)
    pg_pdf = Page(
        "p0001",
        item.image.width,
        item.image.height,
        [Line((10, 10, 120, 40), "SCAN", "SCAN", Role.BODY)],
        [0],
        [],
        [],
        source=item.source,
    )
    pg_img = Page(
        "p0002",
        100,
        100,
        [Line((5, 5, 50, 20), "IMG", "IMG", Role.BODY)],
        [0],
        [],
        [],
        image_path=str(img_input.resolve()),
    )

    # Refuse overwriting current input PDF, hard link to input PDF, standalone image input, symlinks, or FIFOs.
    hard_pdf = tmp_path / "hard.pdf"
    os.link(src_pdf, hard_pdf)
    sym_out = tmp_path / "link_out.pdf"
    sym_out.symlink_to(tmp_path / "target.pdf")
    fifo_out = tmp_path / "fifo_out.pdf"
    os.mkfifo(fifo_out)

    for bad_dst in (src_pdf, hard_pdf, img_input, sym_out, fifo_out):
        with pytest.raises(ValueError):
            write_searchable_pdf([pg_pdf, pg_img], tmp_path, bad_dst)
    assert src_pdf.read_bytes() == orig_bytes

    # Normal write succeeds into a fresh nested path, then refuses overwrite unless overwrite=True.
    out_pdf = tmp_path / "nested" / "searchable.pdf"
    assert write_searchable_pdf([pg_pdf, pg_img], tmp_path, out_pdf) == 1
    assert out_pdf.is_file()
    out_pdf.write_bytes(b"user edited pdf")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_searchable_pdf([pg_pdf, pg_img], tmp_path, out_pdf)
    assert out_pdf.read_bytes() == b"user edited pdf"
    assert write_searchable_pdf([pg_pdf, pg_img], tmp_path, out_pdf, overwrite=True) == 1
    assert out_pdf.read_bytes() != b"user edited pdf"
    # Even with overwrite=True, current inputs and symlinks are never overwritten.
    with pytest.raises(ValueError, match="input source"):
        write_searchable_pdf([pg_pdf], tmp_path, src_pdf, overwrite=True)
    with pytest.raises(ValueError, match="symlink"):
        write_searchable_pdf([pg_pdf], tmp_path, sym_out, overwrite=True)

    # Hard-linked PDF aliases deduplicate to a single snapshot during standalone export.
    import waraqa.book.searchable_pdf as sp_mod

    orig_copy = sp_mod._copy_and_hash_regular_file
    copy_calls = {"n": 0}

    def counted_copy(src, dst):
        copy_calls["n"] += 1
        return orig_copy(src, dst)

    pg_hard = Page(
        "p0003",
        item.image.width,
        item.image.height,
        [Line((10, 10, 120, 40), "HARD", "HARD", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(hard_pdf), 0, item.source.scale, False, True, sha256=item.source.sha256),
    )
    old_fn = sp_mod._copy_and_hash_regular_file
    sp_mod._copy_and_hash_regular_file = counted_copy
    try:
        assert write_searchable_pdf([pg_pdf, pg_hard], tmp_path, tmp_path / "dedup_hard.pdf") == 2
    finally:
        sp_mod._copy_and_hash_regular_file = old_fn
    assert copy_calls["n"] == 1

    # Without hard-link support on Linux, concurrent overwrite=False processes publish atomically via renameat2
    # with 0600 mode, and never overwrite or delete a concurrent overwrite=True replacement.
    import errno as errno_mod
    import stat as stat_mod
    import subprocess
    import sys

    orig_link = sp_mod.os.link
    orig_rename = sp_mod._rename_noreplace
    if sys.platform == "linux":
        worker_code = (
            "import errno, os, sys, time\n"
            "from pathlib import Path\n"
            "import waraqa.book.searchable_pdf as sp\n"
            "from waraqa.book.page import Line, Page, Role, Source\n"
            "src_pdf, dst_pdf, ready_dir, idx, sha = sys.argv[1:6]\n"
            "def no_hardlink(_s, _d):\n"
            "    Path(ready_dir, f'ready_{idx}').write_text('1')\n"
            "    deadline = time.monotonic() + 10.0\n"
            "    while not (Path(ready_dir, 'ready_0').exists() and Path(ready_dir, 'ready_1').exists()):\n"
            "        if time.monotonic() > deadline:\n"
            "            break\n"
            "        time.sleep(0.001)\n"
            "    raise OSError(errno.EOPNOTSUPP, 'hard links unsupported')\n"
            "sp.os.link = no_hardlink\n"
            "pg = Page('p1', 200, 300, [Line((10, 10, 120, 40), f'W{idx}', f'W{idx}', Role.BODY)],\n"
            "          [0], [], [], source=Source(src_pdf, 0, 1.0, False, True, sha256=sha))\n"
            "try:\n"
            "    assert sp.write_searchable_pdf([pg], Path(src_pdf).parent, dst_pdf, overwrite=False) == 1\n"
            "    sys.exit(0)\n"
            "except FileExistsError:\n"
            "    sys.exit(2)\n"
        )
        for trial in range(4):
            race_dst = tmp_path / f"race_{trial}.pdf"
            ready_dir = tmp_path / f"ready_{trial}"
            ready_dir.mkdir()
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        worker_code,
                        str(src_pdf),
                        str(race_dst),
                        str(ready_dir),
                        str(i),
                        item.source.sha256,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for i in range(2)
            ]
            rcs = []
            for proc in procs:
                _out, err = proc.communicate(timeout=30)
                assert proc.returncode in (0, 2), err
                rcs.append(proc.returncode)
            assert sorted(rcs) == [0, 2], rcs
            assert race_dst.is_file() and race_dst.stat().st_size > 0
            assert stat_mod.S_IMODE(race_dst.stat().st_mode) == 0o600

        replaced_dst = tmp_path / "replace_race.pdf"
        writer_b_bytes: dict[str, bytes] = {}

        def link_fail_after_writer_b(_s, _d):
            sp_mod.os.link = orig_link
            assert write_searchable_pdf([pg_pdf], tmp_path, replaced_dst, overwrite=True) == 1
            writer_b_bytes["data"] = replaced_dst.read_bytes()
            raise OSError(errno_mod.EOPNOTSUPP, "hard links unsupported")

        sp_mod.os.link = link_fail_after_writer_b
        try:
            with pytest.raises(FileExistsError):
                write_searchable_pdf([pg_pdf], tmp_path, replaced_dst, overwrite=False)
        finally:
            sp_mod.os.link = orig_link
        assert replaced_dst.is_file() and replaced_dst.read_bytes() == writer_b_bytes["data"]
        assert not list(tmp_path.glob(f".{replaced_dst.name}.*.tmp"))

    # When neither os.link nor renameat2(RENAME_NOREPLACE) is supported, fail safely without creating dst.
    unsupported_dst = tmp_path / "unsupported_fs.pdf"

    def no_hardlink_local(_s, _d):
        raise OSError(errno_mod.EOPNOTSUPP, "hard links unsupported")

    sp_mod.os.link = no_hardlink_local
    sp_mod._rename_noreplace = lambda _s, _d: False
    try:
        with pytest.raises(OSError, match="overwrite=True"):
            write_searchable_pdf([pg_pdf], tmp_path, unsupported_dst, overwrite=False)
    finally:
        sp_mod.os.link = orig_link
        sp_mod._rename_noreplace = orig_rename
    assert not unsupported_dst.exists()
    assert not list(tmp_path.glob(f".{unsupported_dst.name}.*.tmp"))

    # Dangling parent symlink with '..' is never resolved past the broken symlink even if target is cached.
    dangling_parent = tmp_path / "broken_dir"
    dangling_parent.symlink_to(tmp_path / "deleted_sub")
    pg_dangling = Page(
        "p0004",
        item.image.width,
        item.image.height,
        [Line((10, 10, 120, 40), "BROKEN", "BROKEN", Role.BODY)],
        [0],
        [],
        [],
        source=Source(str(dangling_parent / ".." / src_pdf.name), 0, item.source.scale, False, True),
    )
    with pytest.raises(FileNotFoundError):
        write_searchable_pdf([pg_pdf, pg_dangling], tmp_path, tmp_path / "should_not_exist.pdf")
    assert not (tmp_path / "should_not_exist.pdf").exists()

    # Replacing source PDF content on disk is rejected by SHA-256 verification and leaves no stray dirs.
    Image.new("RGB", (200, 300), "blue").save(src_pdf)
    bad_nested = tmp_path / "fresh_fail" / "searchable.pdf"
    with pytest.raises(ValueError, match="content changed"):
        write_searchable_pdf([pg_pdf], tmp_path, bad_nested)
    assert not bad_nested.parent.exists()


def test_uniform_sha256_ownership_protects_untracked_and_modified_artifacts(tmp_path: Path, monkeypatch):
    import importlib
    import json

    import pytest
    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage, _safe_asset_stem
    from waraqa.book.convert import build_outputs

    conv = importlib.import_module("waraqa.book.convert")

    def fake_analyze(models, name, image, source=None, **kwargs):
        stem = _safe_asset_stem(name)
        crop_name = f"{stem}_00_picture.png"
        pg = Page(
            name,
            image.width,
            image.height,
            [Line((10, 10, 140, 40), f"نص {name}", f"نص {name}", Role.BODY, start=True)],
            [0],
            [],
            [Asset("picture", (10, 50, 80, 110), crop_name, 0.95)],
            source=source,
        )
        return AnalyzedPage(pg, {crop_name: Image.new("RGB", (30, 30), "green")})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)

    pdf1 = tmp_path / "scan1.pdf"
    pdf2 = tmp_path / "scan2.pdf"
    Image.new("RGB", (200, 260), "red").save(pdf1)
    Image.new("RGB", (200, 260), "blue").save(pdf2)
    img1 = tmp_path / "single.png"
    Image.new("L", (160, 200), 255).save(img1)

    # 1. Untracked pre-existing files at any export destination (root, pages, assets) are never overwritten.
    for rel, content in (
        ("book.txt", b"user notes"),
        ("searchable.pdf", b"user pdf"),
        ("pages/p0001.json", b'{"custom": true}'),
        ("pages/p0001.jpg", b"user photo"),
        ("assets/p0001_00_picture.png", b"user art"),
    ):
        d = tmp_path / f"untracked_{rel.replace('/', '_')}"
        target = d / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        with pytest.raises(ValueError, match="unowned or modified"):
            conv.convert(pdf1, d, models=object())
        assert target.read_bytes() == content

    # 2. Valid initial conversion produces manifest v1 with uniform artifact_digests.
    out = tmp_path / "book_out"
    res1 = conv.convert([pdf1, pdf2], out, models=object())
    assert res1.searchable_pdf is not None and res1.searchable_pdf.is_file()
    m1 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m1["schema_version"] == 1
    assert "manifest.json" not in m1["artifact_digests"]
    assert {
        "book.txt",
        "searchable.pdf",
        "pages/p0001.json",
        "pages/p0001.jpg",
        "pages/p0002.json",
        "pages/p0002.jpg",
        "assets/p0001_00_picture.png",
        "assets/p0002_00_picture.png",
    } <= set(m1["artifact_digests"])

    # 3. Modifying ANY owned artifact blocks overwrite and preserves every file intact.
    for rel in (
        "book.txt",
        "searchable.pdf",
        "pages/p0001.json",
        "pages/p0001.jpg",
        "assets/p0001_00_picture.png",
    ):
        target = out / rel
        orig = target.read_bytes()
        target.write_bytes(orig + b"\nUSER_EDIT")
        with pytest.raises(ValueError, match="unowned or modified"):
            conv.convert(pdf1, out, models=object())
        assert target.read_bytes() == orig + b"\nUSER_EDIT"
        target.write_bytes(orig)

    # 4. Unrelated files and user-modified stale artifacts survive rerun; unmodified stale artifacts are retired.
    unrelated = out / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    edited_stale = out / "pages" / "p0002.jpg"
    edited_stale.write_bytes(b"edited stale scan")

    res2 = conv.convert(img1, out, models=object())
    assert res2.searchable_pdf is None
    assert unrelated.read_text(encoding="utf-8") == "keep me"
    assert edited_stale.read_bytes() == b"edited stale scan"
    assert not (out / "searchable.pdf").exists()
    assert not (out / "pages" / "p0002.json").exists()
    assert not (out / "pages" / "p0001.jpg").exists()
    assert not (out / "assets" / "p0002_00_picture.png").exists()

    # 5. Direct build_outputs also refuses to overwrite an edited root export or untracked page JSON.
    (out / "book.md").write_text("# user edited markdown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned or modified"):
        build_outputs(res2.pages, out, "rebuild")
    assert (out / "book.md").read_text(encoding="utf-8") == "# user edited markdown\n"


def test_convert_and_build_outputs_reject_input_collisions_symlinks_fifos_and_unsafe_names(tmp_path: Path, monkeypatch):
    import importlib
    import os

    import pytest
    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage
    from waraqa.book.convert import build_outputs

    conv = importlib.import_module("waraqa.book.convert")

    def fake_analyze(models, name, image, source=None, **kwargs):
        pg = Page(
            name, image.width, image.height, [Line((5, 5, 80, 25), "ok", "ok", Role.BODY)], [0], [], [], source=source
        )
        return AnalyzedPage(pg, {})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)

    # 1. Input PDF named searchable.pdf inside output dir (and hard-linked input) cannot be overwritten.
    out_in = tmp_path / "in_out"
    out_in.mkdir()
    src_pdf = out_in / "searchable.pdf"
    Image.new("RGB", (180, 220), "red").save(src_pdf)
    orig_pdf = src_pdf.read_bytes()
    with pytest.raises(ValueError, match="collides with input"):
        conv.convert(src_pdf, out_in, models=object())
    assert src_pdf.read_bytes() == orig_pdf

    # Input image inside out/pages/p0001.jpg survives conversion even if a scan PDF would write p0001.jpg.
    out_hl = tmp_path / "hl_out"
    (out_hl / "pages").mkdir(parents=True)
    real_img = tmp_path / "real.jpg"
    Image.new("RGB", (120, 120), "yellow").save(real_img)
    os.link(real_img, out_hl / "pages" / "p0001.jpg")
    other_pdf = tmp_path / "other.pdf"
    Image.new("RGB", (160, 200), "red").save(other_pdf)
    with pytest.raises(ValueError, match="collides with input|unowned or modified"):
        conv.convert([other_pdf, real_img], out_hl, models=object())
    assert (out_hl / "pages" / "p0001.jpg").read_bytes() == real_img.read_bytes()

    # 2. Symlinked output subdirectories, symlink manifest, dangling output symlink, and FIFO destinations are rejected.
    base_pg = Page("p0001", 200, 300, [Line((10, 10, 100, 30), "x", "x", Role.BODY)], [0], [], [])

    sym_pages_out = tmp_path / "sym_pages"
    sym_pages_out.mkdir()
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    (sym_pages_out / "pages").symlink_to(ext_dir)
    with pytest.raises(ValueError, match="symlinked output subdirectory"):
        build_outputs([base_pg], sym_pages_out, "t")

    sym_assets_out = tmp_path / "sym_assets"
    sym_assets_out.mkdir()
    (sym_assets_out / "assets").symlink_to(ext_dir)
    with pytest.raises(ValueError, match="symlinked output subdirectory"):
        build_outputs([base_pg], sym_assets_out, "t")

    sym_manifest_out = tmp_path / "sym_manifest"
    sym_manifest_out.mkdir()
    real_m = tmp_path / "real_manifest.json"
    real_m.write_text('{"schema_version": 1, "pages": [], "artifact_digests": {}}', encoding="utf-8")
    (sym_manifest_out / "manifest.json").symlink_to(real_m)
    with pytest.raises(ValueError, match="symlink destination"):
        build_outputs([base_pg], sym_manifest_out, "t")

    dangling_out = tmp_path / "dangling_out"
    dangling_out.symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(ValueError, match="dangling symlink"):
        build_outputs([base_pg], dangling_out, "t")
    with pytest.raises(ValueError, match="dangling symlink"):
        build_outputs([base_pg], dangling_out / "nested", "t")
    assert not (tmp_path / "nonexistent_target").exists()

    fifo_out = tmp_path / "fifo_out"
    fifo_out.mkdir()
    os.mkfifo(fifo_out / "book.txt")
    with pytest.raises(ValueError, match="non-regular destination"):
        build_outputs([base_pg], fifo_out, "t")

    # 3. Unsafe and duplicate Page.name / Asset.file are rejected before writing anything.
    bad_dir = tmp_path / "bad_names"
    for bad_pages in (
        [Page("../escape", 200, 300, [], [], [], [])],
        [Page("a/b", 200, 300, [], [], [], [])],
        [Page("p0001", 200, 300, [], [], [], []), Page("p0001", 200, 300, [], [], [], [])],
        [Page("p0001", 200, 300, [], [], [], [Asset("picture", (0, 0, 10, 10), "../x.png", 0.9)])],
    ):
        with pytest.raises(ValueError):
            build_outputs(bad_pages, bad_dir, "t")
    assert not bad_dir.exists()


def test_atomic_publication_rollback_preserves_prior_book_on_failure(tmp_path: Path, monkeypatch):
    import importlib
    import os

    import pytest

    from waraqa.book.convert import build_outputs, load_pages

    conv = importlib.import_module("waraqa.book.convert")
    out = tmp_path / "book"
    p_v1 = Page("p0001", 200, 300, [Line((10, 10, 120, 35), "النسخة الأولى", "", Role.BODY, start=True)], [0], [], [])
    build_outputs([p_v1], out, "v1")
    snap_before = {
        rel: (out / rel).read_bytes() for rel in ("manifest.json", "book.txt", "book.md", "pages/p0001.json")
    }

    p_v2 = Page("p0001", 200, 300, [Line((10, 10, 120, 35), "النسخة الثانية", "", Role.BODY, start=True)], [0], [], [])
    p_new = Page("p0002", 200, 300, [Line((10, 10, 120, 35), "صفحة جديدة", "", Role.BODY, start=True)], [0], [], [])

    real_replace = os.replace
    calls = {"n": 0}

    def failing_replace(src, dst):
        calls["n"] += 1
        # Fail partway through promotion after backing up & replacing early files.
        if str(dst).endswith("manifest.json"):
            raise OSError("simulated disk full during manifest promotion")
        return real_replace(src, dst)

    monkeypatch.setattr(conv.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated disk full"):
        build_outputs([p_v2, p_new], out, "v2")

    # Every prior file is restored byte-for-byte, newly placed p0002.json is removed, no stage dir lingers.
    for rel, expected in snap_before.items():
        assert (out / rel).read_bytes() == expected
    assert not (out / "pages" / "p0002.json").exists()
    assert not list(out.glob(".waraqa-stage-*"))
    assert [p.text for p in load_pages(out)] == ["النسخة الأولى"]

    # Failed fresh build into a non-existent nested directory cleans up all newly created empty dirs.
    fresh_nested = tmp_path / "new_parent" / "new_book"
    with pytest.raises(OSError, match="simulated disk full"):
        build_outputs([p_v1], fresh_nested, "v1")
    assert not (tmp_path / "new_parent").exists()


def test_cached_rebuild_preserves_caller_assets_reads_offline_and_rejects_modified_pdf_or_old_schema(
    tmp_path: Path, monkeypatch
):
    import importlib
    import json

    import pikepdf
    import pytest
    from pikepdf import Dictionary, Name
    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage, _safe_asset_stem
    from waraqa.book.convert import build_outputs, load_pages

    conv = importlib.import_module("waraqa.book.convert")

    # Mixed 2-page PDF: page 1 digital text, page 2 scanned image.
    mixed_pdf = tmp_path / "mixed.pdf"
    scan_tmp = tmp_path / "scan_tmp.pdf"
    Image.new("RGB", (200, 280), "red").save(scan_tmp)
    with pikepdf.Pdf.new() as doc, pikepdf.Pdf.open(scan_tmp) as sdoc:
        p1 = doc.add_blank_page(page_size=(200, 280))
        p1.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p1.Contents = doc.make_stream(
            b"BT /F1 12 Tf 20 200 Td (This is a real digital text page with plenty of chars) Tj ET"
        )
        doc.pages.append(sdoc.pages[0])
        doc.save(mixed_pdf)
    orig_pdf_bytes = mixed_pdf.read_bytes()

    def fake_analyze(models, name, image, source=None, **kwargs):
        stem = _safe_asset_stem(name)
        crop_name = f"{stem}_00_picture.png"
        pg = Page(
            name,
            image.width,
            image.height,
            [Line((10, 10, 150, 40), f"صفحة {name}", f"صفحة {name}", Role.BODY, start=True)],
            [0],
            [],
            [Asset("picture", (10, 60, 90, 120), crop_name, 0.9)],
            source=source,
        )
        return AnalyzedPage(pg, {crop_name: Image.new("RGB", (24, 24), "purple")})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)

    out = tmp_path / "cached_book"
    res = conv.convert(mixed_pdf, out, models=object())
    assert [p.source.has_text for p in res.pages] == [True, False]
    assert res.searchable_pdf is not None and res.searchable_pdf.is_file()

    # 1. Offline readability: cached pages remain loadable even when the source PDF is deleted.
    mixed_pdf.unlink()
    loaded = load_pages(out)
    assert [p.name for p in loaded] == ["p0001", "p0002"]
    assert [p.text for p in loaded] == ["صفحة p0001", "صفحة p0002"]
    assert all(p.source is not None and p.source.sha256 is not None for p in loaded)

    # 2. Replacing source PDF with different bytes causes cached rebuild to fail loudly.
    Image.new("RGB", (200, 280), "green").save(mixed_pdf)
    with pytest.raises(ValueError, match="content changed"):
        build_outputs(loaded, out, "changed")

    # 3. Restoring original PDF allows cached rebuild, retains unmodified converter crops, and preserves caller assets.
    mixed_pdf.write_bytes(orig_pdf_bytes)
    caller_asset = out / "assets" / "caller_logo.png"
    Image.new("RGB", (16, 16), "orange").save(caller_asset)
    caller_bytes = caller_asset.read_bytes()
    loaded[0].assets.append(Asset("picture", (100, 60, 140, 100), "caller_logo.png", 1.0))

    res_rebuilt = build_outputs(loaded, out, "rebuilt")
    assert res_rebuilt.searchable_pdf is not None and res_rebuilt.searchable_pdf.is_file()
    m_rebuilt = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "assets/p0001_00_picture.png" in m_rebuilt["artifact_digests"]
    assert "pages/p0002.jpg" in m_rebuilt["artifact_digests"]
    assert (out / "pages" / "p0002.jpg").is_file()
    assert "assets/caller_logo.png" not in m_rebuilt["artifact_digests"]
    assert caller_asset.read_bytes() == caller_bytes

    # Dropping page 2 retires p0002's owned crop and scan JPEG while keeping caller_logo.png intact.
    build_outputs([loaded[0]], out, "page1_only")
    assert not (out / "assets" / "p0002_00_picture.png").exists()
    assert not (out / "pages" / "p0002.jpg").exists()
    assert caller_asset.read_bytes() == caller_bytes

    # 4. Incompatible caches (missing manifest, legacy v0.1.1 manifest, bad digest key, name mismatch) fail clearly.
    no_manifest = tmp_path / "no_manifest"
    (no_manifest / "pages").mkdir(parents=True)
    (no_manifest / "pages" / "p0001.json").write_text(json.dumps(loaded[0].to_dict()), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing manifest.json"):
        load_pages(no_manifest)

    legacy_dir = tmp_path / "legacy_cache"
    legacy_dir.mkdir()
    (legacy_dir / "manifest.json").write_text(
        json.dumps({"pages": [{"id": "p0001", "file": "pages/p0001.json"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="regenerate into a fresh output directory"):
        load_pages(legacy_dir)
    with pytest.raises(ValueError, match="regenerate into a fresh output directory"):
        build_outputs([loaded[0]], legacy_dir, "legacy")

    bad_key_dir = tmp_path / "bad_digest_key"
    bad_key_dir.mkdir()
    (bad_key_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [{"id": "p0001", "source_name": "x"}],
                "artifact_digests": {"manifest.json": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid artifact_digests key"):
        build_outputs([loaded[0]], bad_key_dir, "bad")

    mismatch_dir = tmp_path / "mismatch"
    (mismatch_dir / "pages").mkdir(parents=True)
    (mismatch_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pages": [{"id": "p0001", "source_name": None}],
                "artifact_digests": {},
            }
        ),
        encoding="utf-8",
    )
    wrong_name = Page("p9999", 200, 300, [], [], [], [])
    (mismatch_dir / "pages" / "p0001.json").write_text(json.dumps(wrong_name.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 'p0001'"):
        load_pages(mismatch_dir)


def test_convert_extensionless_symlink_input_and_single_snapshot_worker_chunk(tmp_path: Path, monkeypatch):
    import importlib

    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage

    conv = importlib.import_module("waraqa.book.convert")

    # Extensionless backing blob accessed through a .pdf symlink works for planning, workers, and searchable PDF.
    blob = tmp_path / "blob_data"
    tmp_pdf = tmp_path / "tmp.pdf"
    Image.new("RGB", (180, 240), "red").save(tmp_pdf)
    blob.write_bytes(tmp_pdf.read_bytes())
    tmp_pdf.unlink()
    pdf_alias = tmp_path / "volume.pdf"
    pdf_alias.symlink_to(blob)

    def fake_analyze(models, name, image, source=None, **kwargs):
        pg = Page(
            name,
            image.width,
            image.height,
            [Line((10, 10, 120, 35), "محتوى", "محتوى", Role.BODY, start=True)],
            [0],
            [],
            [],
            source=source,
        )
        return AnalyzedPage(pg, {})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)
    monkeypatch.setattr(conv, "_WORKER_MODELS", object())

    # Exercise _worker_run_chunk directly with a verified snapshot (same path ProcessPoolExecutor runs).
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    snaps = conv._snapshot_pdf_inputs([pdf_alias], snap_dir)
    canonical = str(blob.resolve())
    assert canonical in snaps
    snap_path, sha = snaps[canonical]

    stage = tmp_path / "stage"
    (stage / "pages").mkdir(parents=True)
    (stage / "assets").mkdir(parents=True)
    chunk_out = conv._worker_run_chunk((str(pdf_alias), canonical, str(snap_path), sha, [1], str(stage), [0], 1))
    assert len(chunk_out) == 1
    idx, page_dict, scan_rel, gen_assets = chunk_out[0]
    assert idx == 0
    assert scan_rel == "pages/p0001.jpg"
    assert gen_assets == {}
    reloaded = Page.from_dict(page_dict)
    assert reloaded.source is not None
    assert reloaded.source.pdf == canonical
    assert reloaded.source.sha256 == sha
    assert reloaded.source_name == "volume_p0001"

    # Full convert() also handles the extensionless symlink cleanly and deletes the PDF mid-progress without breaking.
    def remove_pdf_in_progress(_i, _p):
        blob.unlink()

    out = tmp_path / "out_sym"
    res = conv.convert(pdf_alias, out, models=object(), progress=remove_pdf_in_progress)
    assert res.searchable_pdf is not None and res.searchable_pdf.is_file()
    assert res.pages[0].source is not None and res.pages[0].source.pdf == canonical


def test_convert_dotdot_symlink_referenced_asset_manifest_edits_digital_verify_and_hardlink_dedup(
    tmp_path: Path, monkeypatch
):
    import importlib
    import json
    import os

    import pikepdf
    import pytest
    from pikepdf import Dictionary, Name
    from PIL import Image

    from waraqa.book.analyze import AnalyzedPage, _safe_asset_stem
    from waraqa.book.convert import build_outputs, load_pages

    conv = importlib.import_module("waraqa.book.convert")

    def fake_analyze(models, name, image, source=None, **kwargs):
        stem = _safe_asset_stem(name)
        crop_name = f"{stem}_00_picture.png"
        pg = Page(
            name,
            image.width,
            image.height,
            [Line((10, 10, 140, 40), f"نص {name}", f"نص {name}", Role.BODY, start=True)],
            [0],
            [],
            [Asset("picture", (10, 50, 90, 110), crop_name, 0.9)],
            source=source,
        )
        return AnalyzedPage(pg, {crop_name: Image.new("RGB", (24, 24), "teal")})

    monkeypatch.setattr(conv, "analyze_page", fake_analyze)

    # 1. Directory-symlink + '..' input path resolves via POSIX semantics and is never deleted during stale cleanup.
    pdf1 = tmp_path / "p1.pdf"
    pdf2 = tmp_path / "p2.pdf"
    Image.new("RGB", (180, 220), "red").save(pdf1)
    Image.new("RGB", (180, 220), "blue").save(pdf2)
    out = tmp_path / "book_out"
    conv.convert([pdf1, pdf2], out, models=object())
    stale_scan = out / "pages" / "p0002.jpg"
    assert stale_scan.is_file()
    stale_scan_bytes = stale_scan.read_bytes()

    # Decoy at lexical tmp_path/p0002.jpg vs real target via dir_link/../p0002.jpg -> out/pages/p0002.jpg.
    decoy = tmp_path / "p0002.jpg"
    Image.new("RGB", (50, 50), "yellow").save(decoy)
    nested = out / "pages" / "nested"
    nested.mkdir()
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(nested)
    via_dotdot = dir_link / ".." / "p0002.jpg"

    res_dotdot = conv.convert(via_dotdot, out, models=object())
    assert res_dotdot.pages[0].image_path == str(stale_scan.resolve())
    assert stale_scan.is_file() and stale_scan.read_bytes() == stale_scan_bytes

    # 1b. Dangling directory symlink + '..' (current -> library/deleted; current/../photo.png) must fail and keep book.
    out_keep = tmp_path / "keep_book"
    res_keep = conv.convert(pdf1, out_keep, models=object())
    assert res_keep.searchable_pdf is not None and res_keep.searchable_pdf.is_file()
    keep_pdf_bytes = res_keep.searchable_pdf.read_bytes()
    keep_scan_bytes = (out_keep / "pages" / "p0001.jpg").read_bytes()
    library = tmp_path / "library"
    library.mkdir()
    lib_photo = library / "photo.png"
    Image.new("RGB", (80, 80), "green").save(lib_photo)
    dangling_cur = tmp_path / "current"
    dangling_cur.symlink_to(library / "deleted")
    with pytest.raises(FileNotFoundError):
        conv.convert(dangling_cur / ".." / "photo.png", out_keep, models=object())
    assert res_keep.searchable_pdf.read_bytes() == keep_pdf_bytes
    assert (out_keep / "pages" / "p0001.jpg").read_bytes() == keep_scan_bytes

    # 2. Directly referenced symlinked asset target survives stale cleanup and subsequent rebuilds.
    out_ref = tmp_path / "ref_asset_out"
    conv.convert([pdf1, pdf2], out_ref, models=object())
    loaded_ref = load_pages(out_ref)
    crop2 = out_ref / "assets" / "p0002_00_picture.png"
    assert crop2.is_file()
    crop2_bytes = crop2.read_bytes()
    cover_link = out_ref / "assets" / "cover.png"
    cover_link.symlink_to(crop2.name)
    loaded_ref[0].assets.append(Asset("picture", (100, 50, 150, 100), "cover.png", 1.0))

    build_outputs([loaded_ref[0]], out_ref, "drop_p2_keep_cover")
    assert crop2.is_file() and crop2.read_bytes() == crop2_bytes
    assert cover_link.exists()
    # Second rebuild continues to succeed with intact cover.png -> p0002_00_picture.png.
    build_outputs(load_pages(out_ref), out_ref, "second_rebuild")
    assert crop2.is_file() and crop2.read_bytes() == crop2_bytes

    # 3. Manual edits to manifest.json (changed source_name or added custom metadata) are not overwritten on rebuild.
    m_path = out_ref / "manifest.json"
    orig_manifest_bytes = m_path.read_bytes()
    edited_src_name = json.loads(orig_manifest_bytes.decode("utf-8"))
    edited_src_name["pages"][0]["source_name"] = "manually_corrected_name"
    m_path.write_text(json.dumps(edited_src_name, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert len(load_pages(out_ref)) == 1
    with pytest.raises(ValueError, match="unowned or modified manifest"):
        build_outputs(load_pages(out_ref), out_ref, "should_fail_name_edit")

    edited_custom = json.loads(orig_manifest_bytes.decode("utf-8"))
    edited_custom["custom_metadata"] = {"editor": "user"}
    m_path.write_text(json.dumps(edited_custom, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned or modified manifest"):
        build_outputs(load_pages(out_ref), out_ref, "should_fail_custom_key")
    m_path.write_bytes(orig_manifest_bytes)

    # 4. Digital-only cached rebuild rejects replaced PDF contents while remaining offline-safe when PDF is absent.
    digital_pdf = tmp_path / "digital.pdf"
    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(220, 300))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"BT /F1 12 Tf 20 220 Td (Original digital book page with enough characters for has_text) Tj ET"
        )
        doc.save(digital_pdf)
    out_dig = tmp_path / "digital_out"
    res_dig = conv.convert(digital_pdf, out_dig, models=object())
    assert res_dig.searchable_pdf is None
    assert res_dig.pages[0].source is not None and res_dig.pages[0].source.has_text is True
    loaded_dig = load_pages(out_dig)

    with pikepdf.Pdf.new() as doc:
        p = doc.add_blank_page(page_size=(220, 300))
        p.Resources = Dictionary(
            Font=Dictionary(F1=Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        )
        p.Contents = doc.make_stream(
            b"BT /F1 12 Tf 20 220 Td (Replaced digital book page with completely different content) Tj ET"
        )
        doc.save(digital_pdf)
    with pytest.raises(ValueError, match="content changed"):
        build_outputs(loaded_dig, out_dig, "replaced_digital")

    # Deleting the digital PDF still allows offline cached rebuild.
    digital_pdf.unlink()
    res_dig_offline = build_outputs(loaded_dig, out_dig, "offline_digital")
    assert res_dig_offline.searchable_pdf is None

    # 5. Hard-linked PDF aliases deduplicate to a single snapshot in _snapshot_pdf_inputs.
    hard_pdf = tmp_path / "p1_hard.pdf"
    os.link(pdf1, hard_pdf)
    snap_dir = tmp_path / "hard_snaps"
    snap_dir.mkdir()
    snaps = conv._snapshot_pdf_inputs([pdf1, hard_pdf], snap_dir)
    assert snaps[str(pdf1.resolve())] == snaps[str(hard_pdf.resolve())]
    assert len(list(snap_dir.iterdir())) == 1

    # 6. Staged conversion succeeds even on filesystems lacking os.link and renameat2, while keeping destination checks.
    import errno as errno_mod

    import waraqa.book.searchable_pdf as sp_mod

    out_no_atomic = tmp_path / "no_atomic_out"
    monkeypatch.setattr(
        sp_mod.os, "link", lambda _s, _d: (_ for _ in ()).throw(OSError(errno_mod.EOPNOTSUPP, "no link"))
    )
    monkeypatch.setattr(sp_mod, "_rename_noreplace", lambda _s, _d: False)
    res_no_atomic = conv.convert(pdf1, out_no_atomic, models=object())
    assert res_no_atomic.searchable_pdf is not None and res_no_atomic.searchable_pdf.is_file()
    # Destination ownership check still rejects overwriting a user-edited searchable.pdf.
    res_no_atomic.searchable_pdf.write_bytes(b"edited searchable")
    with pytest.raises(ValueError, match="unowned or modified"):
        conv.convert(pdf1, out_no_atomic, models=object())
    assert res_no_atomic.searchable_pdf.read_bytes() == b"edited searchable"
