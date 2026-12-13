"""Tests for synthetic Arabic lines, synthetic turath pages, real-book Gemini consensus, and benchmarks."""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

from data.align_books import (
    ConsensusConfig,
    GeminiBatchVerifier,
    extract_digital_text,
    filter_consensus_lines,
    parse_gemini_batch_results,
)
from data.synth_lines import ArabicLineRenderer, augment_arabic_text, generate_dataset
from data.synth_turath_pages import TurathPageSynthesizer, generate_coco_dataset
from eval.benchmark import evaluate_line_predictions


def test_synthetic_arabic_line_rendering_and_augmentation(tmp_path: Path):
    fonts_dir = Path("data/fonts") if Path("data/fonts").exists() else None
    renderer = ArabicLineRenderer(fonts_dir=fonts_dir)
    rng = random.Random(7)
    arr = renderer.render_line("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ", rng=rng, degrade=True)
    assert arr is not None
    assert arr.ndim == 2
    assert arr.shape[0] > 10 and arr.shape[1] > 40
    assert int(arr.max()) - int(arr.min()) > 30

    # Egyptian dotless and digit augmentations keep non-empty normalized labels
    aug = augment_arabic_text("في كتابه عام 1929", random.Random(1))
    assert aug

    labels_tsv = generate_dataset(tmp_path / "synth", count=5, fonts_dir=fonts_dir, seed=0)
    rows = [r.split("\t") for r in labels_tsv.read_text(encoding="utf-8").splitlines() if r.strip()]
    assert len(rows) == 5
    assert all((tmp_path / "synth" / name).exists() for name, _ in rows)


def test_synthetic_turath_pages_all_archetypes_and_coco(tmp_path: Path):
    fonts_dir = Path("data/fonts") if Path("data/fonts").exists() else None
    synth = TurathPageSynthesizer(fonts_dir=fonts_dir)
    rng = random.Random(42)

    seen_labels: set[str] = set()
    for arch in ("matn_sharh", "matn_sharh_marginalia", "modern_prose", "poetry_turath", "table_figure"):
        rgb, anns, got = synth.render_page(rng, archetype=arch, page_num=5)
        assert got == arch
        h, w = rgb.shape[:2]
        assert h > 800 and w > 800
        assert anns
        for a in anns:
            x0, y0, x1, y1 = a.box
            assert 0 <= x0 < x1 <= w
            assert 0 <= y0 < y1 <= h
            seen_labels.add(a.label)
    assert {"matn", "sharh", "marginalia", "footnote", "table", "picture"}.issubset(seen_labels)

    ann_path = generate_coco_dataset(tmp_path / "coco", count=4, fonts_dir=fonts_dir, seed=1, save_debug=True)
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 4
    assert len(coco["annotations"]) > 10
    assert len(coco["categories"]) == 20


def test_epub_gemini_batch_and_consensus_filtering(tmp_path: Path):
    # Create a tiny valid Arabic EPUB
    epub_path = tmp_path / "sample.epub"
    with zipfile.ZipFile(epub_path, "w") as z:
        z.writestr(
            "OEBPS/ch1.xhtml",
            '<html lang="ar"><body><p>قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.</p>'
            "<p>وهذا حديث عظيم في أصول الإسلام.</p></body></html>",
        )
    digital = extract_digital_text(epub_path)
    assert "إِنَّمَا الْأَعْمَالُ" in digital

    # Build Gemini Batch JSONL and parse simulated Gemini Batch response
    dummy_jpg = tmp_path / "p0001.jpg"
    dummy_jpg.write_bytes(b"\xff\xd8\xff\xe0dummy")
    verifier = GeminiBatchVerifier(api_key="test", model="gemini-3.8-flash")
    batch_in = verifier.write_batch_jsonl([("p0001", dummy_jpg)], tmp_path / "in.jsonl")
    req_obj = json.loads(batch_in.read_text(encoding="utf-8").splitlines()[0])
    assert req_obj["key"] == "p0001"
    assert req_obj["request"]["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/jpeg"

    batch_out = tmp_path / "out.jsonl"
    batch_out.write_text(
        json.dumps(
            {
                "key": "p0001",
                "response": {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.\n"
                                        "وهذا حديث عظيم في أصول الإسلام.\n"
                                    }
                                ]
                            }
                        }
                    ]
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    verifier_pages = parse_gemini_batch_results(batch_out)
    assert len(verifier_pages["p0001"]) == 2

    stage1 = [
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c1.png",
            "stage1_text": "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ.",
            "confidence": 0.95,
        },
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c2.png",
            "stage1_text": "سطر خاطئ تماماً لا يطابق شيئاً",
            "confidence": 0.95,
        },
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c3.png",
            "stage1_text": "وهذا حديث عظيم في أصول الإسلام.",
            "confidence": 0.40,  # below min_confidence
        },
    ]
    kept, stats = filter_consensus_lines(stage1, verifier_pages, digital_text=digital, config=ConsensusConfig())
    assert len(kept) == 1
    assert kept[0]["label"] == "قَالَ رَسُولُ اللَّهِ ﷺ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ."
    assert stats["drop_verifier"] == 1
    assert stats["drop_conf"] == 1


def test_benchmark_line_metrics_and_confusions():
    truths = ["بِسْمِ اللَّهِ الرَّحْمَٰنِ", "في القاهرة ١٩٢٩"]
    preds = ["بسم الله الرحمن", "فى القاهرة 1929"]
    rep = evaluate_line_predictions(preds, truths, elapsed_sec=0.5)
    assert rep.cer_strict > 0.1  # strict penalizes dropped tashkeel & dotless ى / digit change
    assert rep.cer_no_tashkeel < rep.cer_strict
    assert rep.cer_base == 0.0  # identical once tashkeel/dots/digits are folded!
    assert rep.top_confusions


def test_build_corpus_excludes_heldout_eval_books_and_lines(tmp_path: Path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import data.build_corpus as bc

    eval_dir = tmp_path / "eval"
    hind_truth = eval_dir / "hindawi_pages" / "truth"
    hind_truth.mkdir(parents=True)
    leaked_sentence = "كان الكاتب يتأمل شوارع القاهرة القديمة عند غروب الشمس في فصل الخريف الهادئ"
    (hind_truth / "hindawi_0001.txt").write_text(leaked_sentence + "\n", encoding="utf-8")

    pats_dir = eval_dir / "pats"
    pats_dir.mkdir(parents=True)
    pats_line = "حدثنا عبد الله بن يوسف قال أخبرنا مالك عن نافع عن ابن عمر رضي الله عنهما"
    (pats_dir / "labels.tsv").write_text(f"images/pats_0000.png\t{pats_line}\n", encoding="utf-8")

    p_shamela = tmp_path / "shamela.parquet"
    pq.write_table(
        pa.table(
            {
                "text": [
                    pats_line + " في هذا الباب العظيم من أبواب العلم والعمل الصالح.",
                    "قال الإمام الشافعي رحمه الله في كتاب الرسالة كلاماً نفيساً في أصول الفقه واللغة العربية.",
                    "وهذا فصل جليل في بيان مقاصد الشريعة ومناهج العلماء في التحقيق والتدقيق العلمي.",
                ]
            }
        ),
        p_shamela,
    )
    p_tash = tmp_path / "tash.parquet"
    pq.write_table(
        pa.table(
            {
                "diacratized": [
                    "الْعِلْمُ نُورٌ يَهْدِي الْإِنْسَانَ إِلَى سَبِيلِ الرَّشَادِ وَالْحِكْمَةِ فِي كُلِّ زَمَانٍ وَمَكَانٍ.",
                ],
                "text": [
                    "العلم نور يهدي الإنسان إلى سبيل الرشاد والحكمة في كل زمان ومكان.",
                ],
            }
        ),
        p_tash,
    )
    p_hind = tmp_path / "hindawi.parquet"
    pq.write_table(
        pa.table(
            {
                "BookName": ["كتاب مسرب", "كتاب مسرب", "كتاب نظيف"],
                "ChapterText": [
                    f"{leaked_sentence} ثم عاد إلى مكتبته الصغيرة ليقرأ فصلًا جديدًا من الرواية.",
                    "فصل ثانٍ من الكتاب المسرب نفسه يجب استبعاده بالكامل لأن الكتاب متداخل مع التقييم.",
                    "يتناول هذا الكتاب النظيف تاريخ الهندسة المعمارية والحدائق التراثية في المدن العربية.",
                ],
            }
        ),
        p_hind,
    )

    def _fake_download(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
        if "shamela" in repo_id:
            return str(p_shamela)
        if "tashkeela" in repo_id:
            return str(p_tash)
        return str(p_hind)

    monkeypatch.setattr(bc, "hf_hub_download", _fake_download)

    out_corpus = tmp_path / "corpus.txt"
    bc.build_corpus(out_corpus, max_lines=20, seed=7, exclude_eval_dirs=[eval_dir])

    lines = [ln for ln in out_corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines
    exclusion = bc.BenchmarkExclusionIndex.from_eval_dirs([eval_dir])
    assert all(not exclusion.matches_line(ln) for ln in lines)
    assert all("الكتاب المسرب" not in ln for ln in lines)
    assert any("الكتاب النظيف" in ln for ln in lines)
    assert any("الحدائق التراثية" in ln for ln in lines)

    manifest = json.loads(out_corpus.with_suffix(".exclusions.json").read_text(encoding="utf-8"))
    assert manifest["indexed_eval_files"] == 2
    assert manifest["sources"]["hindawi"]["excluded_books"] == 1
    assert manifest["sources"]["hindawi"]["excluded_book_names"] == ["كتاب مسرب"]
    assert manifest["sources"]["shamela"]["excluded_documents"] >= 1


def test_build_corpus_excludes_all_sibling_volumes_and_editions_of_shamela_work(tmp_path: Path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import data.build_corpus as bc

    assert bc._normalize_shamela_work_title("المبدع في شرح المقنع - جـ ٢") == "المبدع في شرح المقنع"
    assert bc._normalize_shamela_work_title("المبدع في شرح المقنع - جـ ٥") == "المبدع في شرح المقنع"
    assert bc._normalize_shamela_work_title("المصنف - ابن أبي شيبة - ت الحوت - جـ ١") == "المصنف - ابن أبي شيبة"
    assert bc._normalize_shamela_work_title("المصنف - ابن أبي شيبة - ت الشثري - جـ ٤") == "المصنف - ابن أبي شيبة"
    assert bc._normalize_shamela_work_title("المصنف - عبد الرزاق - ت الأعظمي - جـ ١") == "المصنف - عبد الرزاق"
    assert bc._normalize_shamela_work_title("المجروحين لابن حبان ت زايد - جـ ٢") == "المجروحين لابن حبان"
    assert bc._normalize_shamela_work_title("المجروحين لابن حبان ت حمدي - جـ ١") == "المجروحين لابن حبان"
    assert bc._normalize_shamela_work_title("القسم الثاني من المعجم الأوسط للطبراني - جـ ١") == "المعجم الأوسط للطبراني"
    assert bc._normalize_shamela_work_title("القسم الثالث من المعجم الأوسط للطبراني - جـ ٢") == "المعجم الأوسط للطبراني"

    ev = tmp_path / "eval"
    ev.mkdir()
    held = "هذه مسألة فقهية فريدة من كتاب المبدع في شرح المقنع يجب حظرها"
    held_ed = "قال أبو حاتم وهو الذي روى عن محمد بن يونس الحارثي عن قتادة"
    held_sec = "حدثنا أحمد بن عبد الرحمن بن عقال الحراني قال نا أبو جعفر النفيلي"
    (ev / "held.txt").write_text(f"{held}\n{held_ed}\n{held_sec}\n", encoding="utf-8")

    p_shamela = tmp_path / "sh.parquet"
    pq.write_table(
        pa.table(
            {
                "title": [
                    "المبدع في شرح المقنع - جـ ٢",
                    "المبدع في شرح المقنع - جـ ٥",
                    "المجروحين لابن حبان ت زايد - جـ ٢",
                    "المجروحين لابن حبان ت حمدي - جـ ١",
                    "المعجم الأوسط للطبراني - جـ ٤",
                    "القسم الثاني من المعجم الأوسط للطبراني - جـ ١",
                    "القسم الثالث من المعجم الأوسط للطبراني - جـ ٢",
                    "المصنف - عبد الرزاق - ت الأعظمي - جـ ١",
                ],
                "page": [1, 2, 1, 2, 1, 2, 3, 1],
                "text": [
                    held,
                    "وهذا نص من المجلد الخامس للكتاب نفسه يجب استبعاده مع سائر المجلدات",
                    held_ed,
                    "نص من طبعة حمدي لكتاب المجروحين يجب استبعاده مع سائر طبعاته",
                    held_sec,
                    "نص من القسم الثاني للمعجم الأوسط يجب استبعاده مع الكتاب الأصلي",
                    "نص من القسم الثالث للمعجم الأوسط يجب استبعاده كذلك دون استثناء",
                    "هذا كتاب مستقل تماما عن المصنفات المحظورة ويبقى في مجموعة التدريب بنجاح",
                ],
            }
        ),
        p_shamela,
    )
    p_tash = tmp_path / "ta.parquet"
    pq.write_table(pa.table({"text": [""], "diacratized": [""]}), p_tash)
    p_hind = tmp_path / "hi.parquet"
    pq.write_table(pa.table({"ChapterText": [""], "BookName": [""]}), p_hind)

    monkeypatch.setattr(
        bc,
        "hf_hub_download",
        lambda repo, *_a, **_kw: str(p_shamela if "shamela" in repo else p_tash if "tashkeela" in repo else p_hind),
    )

    out = tmp_path / "corpus.txt"
    bc.build_corpus(out, max_lines=30, seed=7, exclude_eval_dirs=[ev])
    body = out.read_text(encoding="utf-8")
    assert "المجلد الخامس" not in body
    assert "طبعة حمدي" not in body
    assert "القسم الثاني" not in body
    assert "القسم الثالث" not in body
    assert "كتاب مستقل تماما" in body
    manifest = json.loads(out.with_suffix(".exclusions.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["shamela"]["excluded_works"] == 3
    assert manifest["sources"]["shamela"]["excluded_work_names"] == [
        "المبدع في شرح المقنع",
        "المجروحين لابن حبان",
        "المعجم الأوسط للطبراني",
    ]
    assert manifest["sources"]["shamela"]["excluded_volumes"] == 7


def test_build_real_lines_indexes_custom_blind_out_across_repeat_runs(tmp_path: Path):
    import data.build_real_lines as brl

    blind_out = tmp_path / "custom_blind"
    (blind_out / "truth").mkdir(parents=True)
    (blind_out / "manifest.json").write_text('{"count": 1}\n', encoding="utf-8")
    blind_passage = "هذا نص فريد للغاية مخصص لمجموعة الاختبار العمياء المخصصة ولا يجوز تدريبه أبدا"
    (blind_out / "truth" / "seemorg_blind_0000.txt").write_text(blind_passage, encoding="utf-8")

    # Even when manifest.json already exists on a repeat run, custom blind_out 5-grams must be indexed.
    ng = brl.build_eval_5grams(extra_roots=[blind_out])
    assert brl.overlaps_eval(blind_passage, ng) is True


def test_consensus_preserves_unanimous_printed_spelling_over_digital_edition():
    # Both Stage-1 and Verifier see dotted printed 'في', whereas digital EPUB has Egyptian dotless 'فى' (<2% diff).
    printed = "قال المؤلف في كتابه المشهور في تاريخ اللغة العربية وآدابها"
    digital = "قال المؤلف فى كتابه المشهور في تاريخ اللغة العربية وآدابها"
    stage1 = [
        {
            "book_id": "b1",
            "page_name": "p0001",
            "crop_rel": "c1.png",
            "stage1_text": printed,
            "confidence": 0.96,
        }
    ]
    kept, stats = filter_consensus_lines(stage1, {"p0001": [printed]}, digital_text=digital, config=ConsensusConfig())
    assert len(kept) == 1
    assert stats["kept_3way"] == 1
    assert kept[0]["label"] == printed
    assert "فى" not in kept[0]["label"]


def test_synth_batch_stream_rejects_unencodable_corpus_and_bounds_render_failures(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    assert torch is not None
    import data.synth_lines as synth_lines
    from train.reader import SynthBatchStream
    from waraqa.alphabet import DEFAULT_ALPHABET

    # 1. Corpus with only out-of-alphabet characters fails immediately instead of looping forever.
    with pytest.raises(ValueError, match="no lines encodable"):
        SynthBatchStream(["你好世界", "こんにちは"], None, list(DEFAULT_ALPHABET), 64, 2048, 64 * 1024, seed=0)

    # 2. If renderer consistently returns None, __iter__ fails after bounded retries instead of hanging.
    stream = SynthBatchStream(["بسم الله"], None, list(DEFAULT_ALPHABET), 64, 2048, 64 * 1024, seed=0)
    monkeypatch.setattr(synth_lines.ArabicLineRenderer, "render_line", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="failed to produce a valid sample"):
        next(iter(stream))


def test_reader_split_real_lines_honors_zero_val_split_and_rejects_empty_train():
    import numpy as np
    import pytest

    pytest.importorskip("torch")
    from train.reader import split_real_lines

    one = [(np.zeros((64, 40), dtype=np.uint8), [1, 2], "اب")]
    # --val-split 0 keeps the single training line instead of stealing it for validation
    train_real, val_lines = split_real_lines(one, 0.0)
    assert len(train_real) == 1 and len(val_lines) == 0

    # Non-zero val_split on a 1-line dataset fails explicitly instead of leaving train_real empty
    with pytest.raises(ValueError, match="fewer than 2 real lines"):
        split_real_lines(one, 0.1)

    # Out-of-range val_split rejected
    with pytest.raises(ValueError, match="val-split"):
        split_real_lines(one * 4, 1.0)

    # Normal split always retains >= 1 train line and >= 1 val line
    train_real, val_lines = split_real_lines(one * 5, 0.2)
    assert len(train_real) == 4 and len(val_lines) == 1


def test_ctc_min_steps_counts_repeated_adjacent_labels(tmp_path: Path):
    import numpy as np
    import pytest
    from PIL import Image

    pytest.importorskip("torch")
    from train.reader import augment_real_ink, ctc_min_steps, load_tsv_lines
    from waraqa.alphabet import DEFAULT_ALPHABET

    assert ctc_min_steps([5, 5, 5, 5, 5]) == 9
    assert ctc_min_steps([1, 2, 3, 4, 5]) == 5
    assert ctc_min_steps([1, 2, 2, 3]) == 5

    # Narrow 24px image -> 6 CTC steps: impossible for "١١١١١" (needs 9), feasible for 40px -> 10 steps.
    Image.new("L", (24, 64), 255).save(tmp_path / "narrow.png")
    Image.new("L", (40, 64), 255).save(tmp_path / "wide.png")
    (tmp_path / "labels.tsv").write_text("narrow.png\t١١١١١\nwide.png\t١١١١١\n", encoding="utf-8")
    loaded = load_tsv_lines(tmp_path, list(DEFAULT_ALPHABET), line_height=64, crop=False)
    assert len(loaded) == 1
    assert loaded[0][0].shape[1] == 40

    # Horizontal squeeze augmentation must never reduce width below ctc_min_steps=9 (min width >= 33px).
    base_ink = np.zeros((64, 36), dtype=np.uint8)  # 9 CTC steps exactly
    for seed in range(40):
        aug = augment_real_ink(base_ink, ctc_min_steps([5, 5, 5, 5, 5]), random.Random(seed))
        assert (aug.shape[1] + 3) // 4 >= 9


def test_train_optional_dependencies_include_scipy():
    import re

    text = Path("pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r"train\s*=\s*\[([^\]]+)\]", text, re.DOTALL)
    assert m is not None
    assert '"scipy"' in m.group(1) or "'scipy'" in m.group(1)


def test_layout_evaluate_loss_rejects_empty_validation_loader():
    import pytest

    torch = pytest.importorskip("torch")
    from train.layout import evaluate_loss

    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="zero batches"):
        evaluate_loss(model, [], "cpu")
    assert model.training is True


def test_extract_digital_text_uses_epub_opf_spine_and_separates_table_cells(tmp_path: Path):
    epub_path = tmp_path / "ordered.epub"
    with zipfile.ZipFile(epub_path, "w") as z:
        z.writestr(
            "META-INF/container.xml",
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr(
            "OEBPS/content.opf",
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            "<manifest>"
            '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c10" href="ch10.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            '<spine><itemref idref="c2"/><itemref idref="c10"/></spine>'
            "</package>",
        )
        # Lexicographically ch10.xhtml sorts BEFORE ch2.xhtml, but spine specifies ch2 -> ch10!
        z.writestr("OEBPS/ch10.xhtml", "<html><body><p>الفصل العاشر</p></body></html>")
        z.writestr(
            "OEBPS/ch2.xhtml",
            "<html><body><p>الفصل الثاني</p><table><tr><td>لغة</td><td>عربية</td></tr></table></body></html>",
        )

    text = extract_digital_text(epub_path)
    assert text.index("الفصل الثاني") < text.index("الفصل العاشر")
    assert "لغة عربية" in text
    assert "لغةعربية" not in text


def test_synth_batch_stream_is_deterministic_for_fixed_seed():
    import pytest

    torch = pytest.importorskip("torch")
    from train.reader import SynthBatchStream
    from waraqa.alphabet import DEFAULT_ALPHABET

    corpus = [
        "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
        "الحمد لله رب العالمين في كل وقت وحين",
        "العلم نور يهدي إلى الحق والرشاد",
    ]
    fonts_dir = Path("data/fonts") if Path("data/fonts").exists() else None
    s1 = SynthBatchStream(corpus, fonts_dir, list(DEFAULT_ALPHABET), 64, 2048, 64 * 1024, seed=12345)
    s2 = SynthBatchStream(corpus, fonts_dir, list(DEFAULT_ALPHABET), 64, 2048, 64 * 1024, seed=12345)
    x1, w1, t1, tl1 = next(iter(s1))
    x2, w2, t2, tl2 = next(iter(s2))
    assert torch.equal(w1, w2)
    assert torch.equal(t1, t2)
    assert torch.equal(tl1, tl2)
    assert torch.equal(x1, x2)


def test_corpus_exclusion_normalization_strips_arabic_punctuation():
    import data.build_corpus as bc

    idx = bc.BenchmarkExclusionIndex()
    idx._add_text("قَالَ: «حَدَّثَنَا عَبْدُ اللَّهِ بْنُ يُوسُفَ»، وَقَالَ؛ كَيْفَ؟")
    assert idx.matches_line("قال حدثنا عبد الله بن يوسف وقال كيف")
    assert bc._norm_eval_words("قال، «السلام»؛ كيف؟") == ["قال", "السلام", "كىف"]


def test_build_corpus_excludes_whole_shamela_books_and_uses_safe_defaults(tmp_path: Path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import data.build_corpus as bc

    ev = tmp_path / "eval"
    ev.mkdir()
    held = "هذه صفحة اختبار فريدة وهي ممنوعة تماما من دخول مجموعة التدريب"
    same_book_other_page = "وهذا فصل آخر من الكتاب الشاملي نفسه يجب حظره كاملا دون استثناء"
    clean_book = "يتناول هذا الكتاب المستقل مباحث النحو والصرف في التراث العربي الأصيل."
    (ev / "sample.txt").write_text(held + "\n", encoding="utf-8")

    sh = tmp_path / "sh.parquet"
    ta = tmp_path / "ta.parquet"
    hi = tmp_path / "hi.parquet"
    pq.write_table(
        pa.table(
            {
                "title": ["كتاب واحد", "كتاب واحد", "كتاب نظيف"],
                "page": [1, 2, 1],
                "text": [held, same_book_other_page, clean_book],
            }
        ),
        sh,
    )
    pq.write_table(pa.table({"text": [""], "diacratized": [""]}), ta)
    pq.write_table(pa.table({"ChapterText": [""], "BookName": [""]}), hi)

    monkeypatch.setattr(
        bc,
        "hf_hub_download",
        lambda repo, *a, **kw: str(sh if "shamela" in repo else ta if "tashkeela" in repo else hi),
    )
    # 1. Explicit eval dir excludes ALL pages of the overlapping Shamela book ('كتاب واحد').
    out1 = tmp_path / "corpus1.txt"
    bc.build_corpus(out1, max_lines=40, seed=7, exclude_eval_dirs=[ev])
    text1 = out1.read_text(encoding="utf-8")
    assert "فصل آخر من الكتاب الشاملي" not in text1
    assert "مباحث النحو" in text1
    m1 = json.loads(out1.with_suffix(".exclusions.json").read_text(encoding="utf-8"))
    assert m1["sources"]["shamela"]["excluded_books"] == 1
    assert m1["sources"]["shamela"]["excluded_book_names"] == ["كتاب واحد"]

    # 2. Direct build_corpus() with omitted exclude_eval_dirs uses DEFAULT_EVAL_DIRS instead of disabling exclusion.
    monkeypatch.setattr(bc, "DEFAULT_EVAL_DIRS", (ev,))
    out2 = tmp_path / "corpus2.txt"
    bc.build_corpus(out2, max_lines=40, seed=7)
    text2 = out2.read_text(encoding="utf-8")
    assert "فصل آخر من الكتاب الشاملي" not in text2
    m2 = json.loads(out2.with_suffix(".exclusions.json").read_text(encoding="utf-8"))
    assert m2["indexed_eval_files"] == 1


def test_clean_checkout_uses_tracked_exclusion_digest_and_fails_loudly_when_empty(tmp_path: Path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest

    import data.build_corpus as bc

    assert bc.DEFAULT_EXCLUSION_DIGEST.is_file(), "tracked benchmark exclusion digest must exist in repo"
    loaded = bc.BenchmarkExclusionIndex()
    loaded.load_digest(bc.DEFAULT_EXCLUSION_DIGEST)
    assert loaded.digest_indexed_files >= 400
    assert len(loaded.ngram_digests) >= 50_000

    # Round-trip save/load digest matches exact 5-grams and short lines without storing raw text.
    ev = tmp_path / "eval"
    ev.mkdir()
    held_long = "هذا سطر اختبار فريد من مجموعة التقييم يجب حجبه على النسخة النظيفة"
    held_short = "عنوان اختباري قصير"
    (ev / "sample.txt").write_text(f"{held_long}\n{held_short}\n", encoding="utf-8")
    digest_file = tmp_path / "custom.bin.gz"
    bc.BenchmarkExclusionIndex.from_eval_dirs([ev]).save_digest(digest_file)
    rt = bc.BenchmarkExclusionIndex.from_eval_dirs([], digest_path=digest_file)
    assert rt.matches_line(held_long)
    assert rt.matches_line(held_short)
    assert not rt.matches_line("نص عربي مستقل تماما لا يطابق أي سطر محجوب")

    sh = tmp_path / "sh.parquet"
    ta = tmp_path / "ta.parquet"
    hi = tmp_path / "hi.parquet"
    pq.write_table(
        pa.table({"title": ["كتاب نظيف"], "text": ["هذا نص تدريبي نظيف تماما عن علوم اللغة العربية وآدابها."]}),
        sh,
    )
    pq.write_table(pa.table({"text": [""], "diacratized": [""]}), ta)
    pq.write_table(
        pa.table(
            {
                "BookName": ["كتاب مسرب", "كتاب نظيف"],
                "ChapterText": [held_long, "وهذا كتاب حديث مستقل في تاريخ العلوم والهندسة."],
            }
        ),
        hi,
    )
    monkeypatch.setattr(
        bc,
        "hf_hub_download",
        lambda repo, *a, **kw: str(sh if "shamela" in repo else ta if "tashkeela" in repo else hi),
    )

    # 1. Clean checkout (no local eval dirs at all) still enforces the digest automatically.
    missing_a = tmp_path / "missing_eval"
    missing_b = tmp_path / "missing_vlm"
    monkeypatch.setattr(bc, "DEFAULT_EVAL_DIRS", (missing_a, missing_b))
    monkeypatch.setattr(bc, "DEFAULT_EXCLUSION_DIGEST", digest_file)
    out_clean = tmp_path / "clean_corpus.txt"
    bc.build_corpus(out_clean, max_lines=20, seed=7)
    assert held_long not in out_clean.read_text(encoding="utf-8")
    manifest = json.loads(out_clean.with_suffix(".exclusions.json").read_text(encoding="utf-8"))
    assert manifest["digest_indexed_files"] == 1
    assert manifest["sources"]["hindawi"]["excluded_books"] == 1

    # 2. Missing eval dirs AND missing digest must raise loudly unless explicitly disabled via exclude_eval_dirs=().
    monkeypatch.setattr(bc, "DEFAULT_EXCLUSION_DIGEST", tmp_path / "does_not_exist.bin.gz")
    with pytest.raises(FileNotFoundError, match="no held-out benchmark exclusion data found"):
        bc.build_corpus(tmp_path / "fail_corpus.txt", max_lines=20, seed=7)

    # Explicit opt-out still succeeds intentionally.
    out_unfiltered = tmp_path / "unfiltered.txt"
    bc.build_corpus(out_unfiltered, max_lines=20, seed=7, exclude_eval_dirs=())
    assert out_unfiltered.exists()
