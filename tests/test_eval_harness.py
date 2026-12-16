"""Unit and acceptance tests for the reproducible Waraqa evaluation harness (eval/)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval.audit_contamination import render_contamination_markdown, run_contamination_audit
from eval.render_report import render_benchmarks_markdown, render_pareto_svg, render_precommitted_verdict
from eval.run_waraqa import (
    DEFAULT_LOCK_PATH,
    is_page,
    load_lock,
    render_page_with_pipe_tables,
    resolve_pinned_models,
    route_image,
    serialize_page,
)
from eval.score_suite import (
    DEFAULT_DEV_IDS_PATH,
    load_prediction_rows,
    normalize_exact_letter,
    normalize_strict_nfc,
    paired_bootstrap_cer_diff,
    paired_bootstrap_kitab_macro_diff,
    paired_bootstrap_teds_diff,
    score_dataset_rows,
    strip_markup_keep_cells,
    tashkeel_and_confusion_metrics,
    token_multiset_f1,
    verify_vendor_digests,
)
from eval.vendor import nuqta_score
from waraqa.book.book_rules import fix_book
from waraqa.book.page import Asset, Line, Page
from waraqa.book.roles import Role


def test_vendor_digests_unchanged() -> None:
    verify_vendor_digests()


def test_datasets_lock_integrity() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    assert lock["external_total_items"] == 4222
    assert lock["kitab_printed_items"] == 1750
    assert lock["kitab_out_of_scope_items"] == 2010
    assert lock["mixed_documents_items"] == 462
    assert lock["turath_case_study_items"] == 50

    # Upstream khattparagraph bug protection: MUST pin train-only parquet (200 rows), NEVER old-*.parquet.
    kp = lock["datasets"]["kitab_khattparagraph"]
    assert kp["parquet_files"] == ["data/train-00000-of-00001.parquet"]
    assert kp["row_count"] == 200
    assert all("old" not in f for f in kp["parquet_files"])

    # Al-Ghayah-50 CC BY-NC-ND 4.0 protection
    ag = lock["datasets"]["al_ghayah_50"]
    assert ag["row_count"] == 50
    assert ag["redistribute_allowed"] is False
    assert 750 not in ag["row_indices"]

    # All Waraqa ONNX models pinned with 64-char SHA-256 digests
    wm = lock["waraqa_models"]["files"]
    for key in (
        "models/v1.onnx",
        "models/v1-int8.onnx",
        "book/lines.onnx",
        "book/layout.onnx",
        "book/couplets.onnx",
        "book/english.onnx",
        "book/tables.onnx",
    ):
        assert key in wm
        assert len(wm[key]["sha256"]) == 64


def test_dev_ids_integrity() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    dev = json.loads(DEFAULT_DEV_IDS_PATH.read_text(encoding="utf-8"))
    for ds_name, spec in lock["datasets"].items():
        info = dev["datasets"][ds_name]
        assert info["total_items"] == spec["row_count"]
        assert info["dev_items_count"] == len(info["dev_ids"])
        assert info["dev_items_count"] + info["never_seen_items_count"] == info["total_items"]
        assert len(set(info["dev_ids"])) == len(info["dev_ids"])


def test_geometry_router_matches_nuqta_is_page() -> None:
    assert is_page(612, 792) is True  # Hindawi page
    assert is_page(450, 900) is True  # exact aspect 2.0 boundary
    assert is_page(450, 901) is False  # aspect > 2.0
    assert is_page(449, 449) is False  # short side < 450
    assert is_page(689, 162) is False  # ArabicOCR block
    assert is_page(1327, 77) is False  # PATS line
    assert is_page(1600, 531) is False  # wide banner in Misraj
    assert route_image(612, 792) == "page"
    assert route_image(689, 162) == "line-split"
    assert route_image(1327, 77, force_mode="line-nosplit") == "line-nosplit"


def test_strict_model_resolution_rejects_missing_and_corrupt(tmp_path: Path) -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    # Missing required models under --model-dir must fail loudly (no silent fallback)
    with pytest.raises(FileNotFoundError):
        resolve_pinned_models(lock, variant="fp16", model_dir=tmp_path)

    # Create dummy files with wrong hashes -> must fail SHA-256 verification
    for rel in (
        "models/v1.onnx",
        "book/lines.onnx",
        "book/layout.onnx",
        "book/couplets.onnx",
        "book/english.onnx",
        "book/tables.onnx",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        resolve_pinned_models(lock, variant="fp16", model_dir=tmp_path, verify_pinned_hashes=True)


def test_single_page_isolation_prevents_cross_page_header_leakage() -> None:
    def _make_page(name: str) -> Page:
        return Page(
            name=name,
            width=1000,
            height=1400,
            lines=[
                Line(box=(300, 40, 700, 80), text="عنوان يتكرر كثيرا", visual="عنوان يتكرر كثيرا", role=Role.BODY),
                Line(
                    box=(100, 200, 900, 250),
                    text="نص المتن الأساسي في الصفحة",
                    visual="نص المتن الأساسي في الصفحة",
                    role=Role.BODY,
                ),
            ],
            order=[0, 1],
            pairs=[],
            assets=[],
        )

    # Batched across 4 pages, fix_book promotes repeated top line to Role.HEADER.
    batched = [_make_page(f"p{i}") for i in range(4)]
    fix_book(batched)
    assert batched[0].lines[0].role == Role.HEADER

    # Isolated 1-page call MUST NOT see other benchmark pages.
    single = _make_page("p0001")
    fix_book([single])
    assert single.lines[0].role == Role.BODY


def test_pipe_table_serialization_preserves_order_headers_and_baseer_teds() -> None:
    page = Page(
        name="p0001",
        width=1000,
        height=1400,
        lines=[
            Line(box=(400, 30, 600, 70), text="رأس الصفحة 12", visual="رأس الصفحة 12", role=Role.HEADER),
            Line(box=(100, 150, 900, 200), text="مقدمة قبل الجدول", visual="مقدمة قبل الجدول", role=Role.BODY),
            Line(box=(100, 300, 900, 500), text="داخل الجدول", visual="داخل الجدول", role=Role.TABLE),
            Line(box=(100, 600, 900, 650), text="خاتمة بعد الجدول", visual="خاتمة بعد الجدول", role=Role.BODY),
        ],
        order=[0, 1, 2, 3],
        pairs=[],
        assets=[
            Asset(
                label="table",
                box=(100, 280, 900, 520),
                file="p0001_0_table.png",
                score=0.95,
                cells=[["الاسم", "القيمة"], ["أ | ب", "١٠"]],
                spans=[[[1, 1], [1, 1]], [[1, 1], [1, 1]]],
            )
        ],
    )
    ser = serialize_page(page, recipe="misraj")
    assert "رأس الصفحة 12" in ser["hyp"]
    assert "رأس الصفحة 12" in ser["hyp_plain"]
    assert "رأس الصفحة 12" not in ser["hyp_noheaders"]

    # Pipe table appears strictly between مقدمة and خاتمة
    text_md = render_page_with_pipe_tables(page, include_headers=True)
    assert text_md.index("مقدمة قبل الجدول") < text_md.index("| الاسم | القيمة |") < text_md.index("خاتمة بعد الجدول")

    # Baseer/Misraj scorer parses the pipe table and achieves TEDS = 100.0 against identical reference!
    res = nuqta_score.score_misraj([{"id": "t:0", "ref": text_md, "hyp": text_md}], with_teds=True)
    assert res["gt_tables"] == 1
    assert res["pred_tables"] == 1
    assert res["teds"] == pytest.approx(100.0)
    assert res["cer"] == pytest.approx(0.0)


def test_nfc_exact_letter_and_symmetric_plain_normalizers() -> None:
    # Shadda + fatha vs fatha + shadda collapse under NFC; ligature ﷺ MUST survive (no NFKC!)
    a = "اللّٰهِ ﷺ فِي كِتَابٍ"
    b = "اللّٰهِ ﷺ فِي كِتَابٍ"
    assert normalize_strict_nfc(a) == normalize_strict_nfc(b)
    assert "ﷺ" in normalize_strict_nfc(a)
    assert "ﷺ" in normalize_exact_letter(a)

    # Exact-letter keeps ي vs ى and ة vs ه distinct while dropping harakat & tatweel
    assert normalize_exact_letter("عَلَى كِتَابِـي") == "على كتابي"
    assert normalize_exact_letter("مدرسة") != normalize_exact_letter("مدرسه")
    assert normalize_exact_letter("إسلام") != normalize_exact_letter("اسلام")

    # Symmetric plain normalizer strips markup & bare 'image here' while keeping table cells
    md = (
        "# عنوان\n\n<img>logo</img>\nimage here\n\n| العمود الأول | العمود الثاني |\n| --- | --- |\n| **قيمة** | 42 |\n"
    )
    plain = strip_markup_keep_cells(md)
    assert "image here" not in plain.lower()
    assert "logo" not in plain
    assert "عنوان" in plain and "العمود الأول" in plain and "قيمة" in plain and "42" in plain

    # Order-insensitive token-multiset F1 = 1.0 under paragraph reordering
    assert token_multiset_f1(["ألف باء جيم"], ["جيم ألف باء"]) == pytest.approx(1.0)


def test_tashkeel_and_directional_confusions() -> None:
    # Ref has 2 vocalized bases (ك with fatha, ت with damma) and 1 unvocalized (ب);
    # Hyp gets ك right, misses ت, invents kasra on ب, and flips ة->ه and ي->ى.
    ref = "كَتُب ة ي"
    hyp = "كَتبِ ه ى"
    m = tashkeel_and_confusion_metrics([ref], [hyp])
    assert m["ref_vocalized_bases"] == 2
    assert m["tashkeel_precision"] == pytest.approx(0.5)  # 1 TP, 1 FP (invented kasra)
    assert m["tashkeel_recall"] == pytest.approx(0.5)  # 1 TP, 1 FN (missed damma)
    assert m["tashkeel_f1"] == pytest.approx(0.5)
    assert m["tashkeel_conditional_der"] == pytest.approx(0.5)
    assert m["confusions_per_1k"]["teh_marbuta_to_heh"] == pytest.approx(1000.0)
    assert m["confusions_per_1k"]["yeh_to_alef_maksura"] == pytest.approx(1000.0)


def test_strict_validation_and_error_scoring(tmp_path: Path) -> None:
    # Error rows MUST be scored as empty string (not silently skipped) and counted in errors.
    p = tmp_path / "preds.jsonl"
    p.write_text(
        json.dumps({"id": "a:0", "ref": "مرحبا بالعالم", "hyp": "مرحبا بالعالم"})
        + "\n"
        + json.dumps({"id": "a:1", "ref": "كتاب قديم", "hyp": "<<ERROR Timeout>>"})
        + "\n",
        encoding="utf-8",
    )
    rows, errs = load_prediction_rows(p, strict=False)
    assert errs == 1
    assert rows[1]["hyp"] == ""
    s = score_dataset_rows(rows, recipe="kitab", n_errors=errs)
    assert s["errors"] == 1
    assert s["cer"] > 0.3
    assert s["successful_only"]["samples"] == 1
    assert s["successful_only"]["cer"] == pytest.approx(0.0)

    # Duplicate IDs MUST raise
    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        json.dumps({"id": "a:0", "ref": "س", "hyp": "س"})
        + "\n"
        + json.dumps({"id": "a:0", "ref": "س", "hyp": "س"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_prediction_rows(dup, strict=False)


def test_paired_cluster_bootstrap_determinism_and_clustering() -> None:
    # Duplicate reference text on items 0 and 1 MUST collapse into 1 cluster (n_clusters == 9 for 10 items)
    rows_a = [
        {
            "id": f"x:{i}",
            "ref": ("نفس النص المكرر" if i < 2 else f"جملة فريدة رقم {i}"),
            "hyp": ("نفس النص المكرر" if i < 2 else f"جملة فريدة رقم {i}"),
        }
        for i in range(10)
    ]
    rows_b = [{"id": f"x:{i}", "ref": r["ref"], "hyp": "خطأ كبير جدا"} for i, r in enumerate(rows_a)]
    sa = score_dataset_rows(rows_a, recipe="kitab")
    sb = score_dataset_rows(rows_b, recipe="kitab")

    d1 = paired_bootstrap_cer_diff(sa, sb, n_replicates=2000, seed=0)
    d2 = paired_bootstrap_cer_diff(sa, sb, n_replicates=2000, seed=0)
    assert d1 == d2
    assert d1["n_items"] == 10
    assert d1["n_clusters"] == 9
    assert d1["significant"] is True
    assert d1["winner"] == "A"

    # Identical models MUST tie with CI [0, 0]
    tie = paired_bootstrap_cer_diff(sa, sa, n_replicates=1000, seed=0)
    assert tie["significant"] is False
    assert tie["winner"] == "tie"
    assert tie["ci95"] == [0.0, 0.0]

    # Macro bootstrap across 2 subsets
    mac = paired_bootstrap_kitab_macro_diff(
        {"s1": sa, "s2": sa}, {"s1": sb, "s2": sb}, ["s1", "s2"], n_replicates=1000, seed=0
    )
    assert mac["significant"] is True and mac["winner"] == "A"

    # Paired TEDS bootstrap on table pages
    tbl_ref = "| أ | ب |\n| --- | --- |\n| ١ | ٢ |"
    m_a = score_dataset_rows([{"id": f"m:{i}", "ref": tbl_ref, "hyp": tbl_ref} for i in range(6)], recipe="misraj")
    m_b = score_dataset_rows(
        [{"id": f"m:{i}", "ref": tbl_ref, "hyp": "نص بلا جدول"} for i in range(6)], recipe="misraj"
    )
    td = paired_bootstrap_teds_diff(m_a, m_b, n_replicates=1000, seed=0)
    assert td["point_a"] == pytest.approx(100.0)
    assert td["point_b"] == pytest.approx(0.0)
    assert td["significant"] is True and td["winner"] == "A"


def test_contamination_audit_detects_both_5gram_and_shingle50(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build synthetic training dir with corpus.txt + page-grouped TSV
    data_root = tmp_path / "data"
    (data_root / "stage2_train").mkdir(parents=True)
    (data_root / "corpus.txt").write_text("بسم الله الرحمن الرحيم الحمد لله رب العالمين\n", encoding="utf-8")
    (data_root / "stage2_train" / "labels.tsv").write_text(
        "images/book1_0001_000.png\tهذا نص عربي طويل جدا للاختبار المتصل عبر السطور\n"
        "images/book1_0001_001.png\tفي الصفحة الواحدة للتأكد من اكتشاف التداخل الكامل\n",
        encoding="utf-8",
    )

    fake_lock = {"datasets": {"mock_ds": {"recipe": "kitab"}}}
    fake_refs = {
        "train:0": "بسم الله الرحمن الرحيم الحمد لله",  # 5-gram hit in corpus.txt
        # Cross-line TSV hit (both 5-gram & 50-char shingle!)
        "train:1": (
            "هذا نص عربي طويل جدا للاختبار المتصل عبر السطور في الصفحة الواحدة للتأكد من اكتشاف التداخل الكامل"
        ),
        "train:2": "نص مختلف تماما غير موجود في أي ملف تدريب على الإطلاق",  # clean
    }
    monkeypatch.setattr("eval.audit_contamination.load_locked_references", lambda ds, lock, data_dir=None: fake_refs)
    audit = run_contamination_audit(lock=fake_lock, data_root=data_root, dataset_names=["mock_ds"])
    info = audit["datasets"]["mock_ds"]
    assert info["waraqa_5gram_hits"] == 2
    assert info["waraqa_shingle50_hits"] >= 1
    assert set(info["waraqa_flagged_ids"]) == {"train:0", "train:1"}
    assert info["clean_both_count"] == 1
    md = render_contamination_markdown(audit)
    assert "`mock_ds`" in md


def test_render_report_verdict_bolding_and_pareto_svg() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    scores = {
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 0,
        "models": {
            "waraqa": {
                "datasets": {"kitab_hindawi": {"cer": 0.015, "errors": 0, "runaways": 0, "recipe": "kitab"}},
                "kitab_summary": {
                    "kitab_printed_5": {"subsets": 5, "items": 1750, "cer_official_2dp": 0.04, "cer_unrounded": 0.038},
                    "kitab_oos_8": {"subsets": 8, "items": 2010, "cer_official_2dp": 0.40, "cer_unrounded": 0.40},
                    "kitab_all_13": {"subsets": 13, "items": 3760, "cer_official_2dp": 0.26, "cer_unrounded": 0.26},
                },
                "sensitivity": {},
            },
            "nuqta4b": {
                "datasets": {"kitab_hindawi": {"cer": 0.014, "errors": 0, "runaways": 0, "recipe": "kitab"}},
                "kitab_summary": {
                    "kitab_printed_5": {"subsets": 5, "items": 1750, "cer_official_2dp": 0.03, "cer_unrounded": 0.032},
                    "kitab_oos_8": {"subsets": 8, "items": 2010, "cer_official_2dp": 0.08, "cer_unrounded": 0.08},
                    "kitab_all_13": {"subsets": 13, "items": 3760, "cer_official_2dp": 0.06, "cer_unrounded": 0.06},
                },
                "sensitivity": {},
            },
        },
        "row_winners": {
            "datasets": {
                "kitab_hindawi": {
                    "best": "nuqta4b",
                    "runner_up": "waraqa",
                    "bold_winner": None,
                    "ci95_diff": [-0.005, 0.003],
                }
            },
            "kitab_macro": {
                "kitab_printed_5": {
                    "best": "nuqta4b",
                    "runner_up": "waraqa",
                    "bold_winner": "nuqta4b",
                    "ci95_diff": [-0.009, -0.003],
                }
            },
        },
        "comparisons": {},
    }
    verdict = render_precommitted_verdict(scores, waraqa_key="waraqa", nuqta4b_key="nuqta4b")
    assert "3.80% CER" in verdict
    assert "0.60 pp behind" in verdict
    assert "5.0× lower error" in verdict

    md = render_benchmarks_markdown(
        scores,
        lock=lock,
        model_order=["waraqa", "nuqta4b"],
        display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
        waraqa_key="waraqa",
        nuqta4b_key="nuqta4b",
    )
    # Statistically tied Hindawi cell MUST NOT be bolded; significant Printed-5 winner MUST be bolded.
    assert "| KITAB Hindawi | Printed modern books | 200 | 1.50% | 1.40% |" in md
    assert "**3.00% (3.20%)**" in md

    svg = render_pareto_svg(
        [{"label": "Waraqa v1", "disk_mb": 29.1, "cer_pct": 3.8, "highlight": True}],
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 26.0, "highlight": True}],
        cloud_refs_printed=[{"label": "Gemini", "cer_pct": 2.1}],
        cloud_refs_all13=[{"label": "Gemini", "cer_pct": 7.5}],
    )
    assert svg.startswith("<svg")
    assert "stroke-dasharray" in svg
    assert "Cloud)" in svg


# --------------------------------------------------------------------------- Exact Acceptance Tests (when cached)
_NUQTA_MISRAJ_CACHE = Path.home() / ".cache/review-nuqta/misraj_dococr"


@pytest.mark.skipif(
    not (_NUQTA_MISRAJ_CACHE / "nuqta-ocr-4b_recommended.jsonl").is_file(),
    reason="Cached Salah Misraj prediction JSONLs not present locally",
)
@pytest.mark.parametrize(
    ("filename", "expected_mars"),
    [
        ("nuqta-ocr-4b_recommended.jsonl", 82.78),
        ("nuqta-ocr-4b_as-given.jsonl", 81.00),
        ("nuqta-ocr-0.8b_recommended.jsonl", 77.09),
        ("nuqta-ocr-0.8b_as-given.jsonl", 76.28),
    ],
)
def test_acceptance_salah_misraj_mars_exact(filename: str, expected_mars: float) -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    rows, errs = load_prediction_rows(
        _NUQTA_MISRAJ_CACHE / filename,
        dataset_name="misraj_dococr",
        lock=lock,
        strict=True,
    )
    assert errs == 0
    assert len(rows) == 400
    res = score_dataset_rows(rows, recipe="misraj", teds_jobs=4, with_teds=True, n_errors=errs)
    assert round(res["mars"], 2) == expected_mars
    assert not math.isnan(res["teds"])


_SALAH_WARAQA_V1_CACHE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--SalahALHaismawi--Arabic-OCR-benchmark-predictions/snapshots"
    / "85f609220fdbd4e843b509730622f153d4d63a59/waraqa-v1"
)


@pytest.mark.skipif(
    not (_SALAH_WARAQA_V1_CACHE / "scores_page.misraj.json").is_file(),
    reason="Cached Salah waraqa-v1 HF predictions not present locally",
)
def test_acceptance_salah_waraqa_v1_exact() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    pub_misraj = next(iter(json.loads((_SALAH_WARAQA_V1_CACHE / "scores_page.misraj.json").read_text()).values()))
    m_rows, m_err = load_prediction_rows(
        _SALAH_WARAQA_V1_CACHE / "page/misraj_dococr.jsonl",
        dataset_name="misraj_dococr",
        lock=lock,
        strict=True,
    )
    m_res = score_dataset_rows(m_rows, recipe="misraj", teds_jobs=4, with_teds=True, n_errors=m_err)
    assert m_res["cer"] == pytest.approx(pub_misraj["cer"], abs=1e-9)
    assert m_res["teds"] == pytest.approx(pub_misraj["teds"], abs=1e-9)
    assert m_res["mars"] == pytest.approx(pub_misraj["mars"], abs=1e-9)

    for mode in ("page", "line", "line-nosplit"):
        pub = json.loads((_SALAH_WARAQA_V1_CACHE / f"scores_{mode}.kitab.json").read_text(encoding="utf-8"))
        for key, val in pub.items():
            if not key.endswith(".jsonl"):
                continue
            stem = Path(key).stem
            raw_rows, _ = nuqta_score.read_rows(_SALAH_WARAQA_V1_CACHE / mode / f"{stem}.jsonl")
            scored = nuqta_score.score_kitab(raw_rows)
            assert scored["cer"] == pytest.approx(val["cer"], abs=1e-9)
            if stem == "kitab_khattparagraph" and mode == "page":
                train_only = [r for r in raw_rows if str(r["id"]).startswith("train-")]
                assert len(train_only) == 200
                assert round(100.0 * nuqta_score.score_kitab(train_only)["cer"], 2) == 46.08
