"""Unit, fairness, statistical, and acceptance tests for the reproducible Waraqa evaluation harness (eval/)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from sacrebleu import corpus_chrf

from eval.audit_contamination import render_contamination_markdown, run_contamination_audit
from eval.render_report import (
    render_benchmarks_markdown,
    render_pareto_svg,
    render_precommitted_verdict,
    validate_scores_for_publication,
)
from eval.run_waraqa import (
    DEFAULT_LOCK_PATH,
    is_page,
    iter_jsonl_strict,
    load_existing_jsonl_for_resume,
    load_lock,
    render_page_with_pipe_tables,
    resolve_pinned_models,
    route_image,
    serialize_page,
)
from eval.score_suite import (
    DEFAULT_DEV_IDS_PATH,
    _chrf_from_summed_stats,
    _chrf_per_page_stats,
    apply_holm_bonferroni,
    load_prediction_rows,
    normalize_exact_letter,
    normalize_strict_nfc,
    paired_bootstrap_cer_diff,
    paired_bootstrap_chrf_and_mars_diff,
    paired_bootstrap_kitab_macro_diff,
    paired_bootstrap_teds_diff,
    sanitize_json,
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

    kp = lock["datasets"]["kitab_khattparagraph"]
    assert kp["parquet_files"] == ["data/train-00000-of-00001.parquet"]
    assert kp["row_count"] == 200
    assert all("old" not in f for f in kp["parquet_files"])

    # Al-Ghayah-50 deterministic stride range(30, 1991, 40) with zero ad-hoc omissions (keeps 750)
    ag = lock["datasets"]["al_ghayah_50"]
    assert ag["row_count"] == 50
    assert ag["redistribute_allowed"] is False
    assert ag["row_indices"] == list(range(30, 1991, 40))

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


def test_dev_ids_truthful_exposure() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    dev = json.loads(DEFAULT_DEV_IDS_PATH.read_text(encoding="utf-8"))
    for ds_name, spec in lock["datasets"].items():
        info = dev["datasets"][ds_name]
        assert info["total_items"] == spec["row_count"]
        assert info["dev_items_count"] == len(info["dev_ids"])
        assert info["dev_items_count"] + info["never_seen_items_count"] == info["total_items"]
        assert len(set(info["dev_ids"])) == len(info["dev_ids"])

    # All 200 Hindawi pages (README.md:123) and all 50 Al-Ghayah pages (single dev book) MUST be flagged!
    assert dev["datasets"]["kitab_hindawi"]["previously_evaluated_count"] == 200
    assert dev["datasets"]["kitab_hindawi"]["never_seen_items_count"] == 0
    assert dev["datasets"]["al_ghayah_50"]["dev_items_count"] == 50
    assert dev["datasets"]["al_ghayah_50"]["never_seen_items_count"] == 0
    # Duplicate passage clusters in SynthesizeAr (9), KHATT (1), HistoryAr (1) MUST be excluded from never_seen!
    assert dev["datasets"]["kitab_synthesizear"]["same_book_or_cluster_exposed_count"] == 9
    assert dev["datasets"]["kitab_khatt"]["same_book_or_cluster_exposed_count"] == 1
    assert dev["datasets"]["kitab_historyar"]["same_book_or_cluster_exposed_count"] == 1


def test_geometry_router_matches_nuqta_is_page() -> None:
    assert is_page(612, 792) is True
    assert is_page(450, 900) is True
    assert is_page(450, 901) is False
    assert is_page(449, 449) is False
    assert is_page(689, 162) is False
    assert is_page(1327, 77) is False
    assert is_page(1600, 531) is False
    assert route_image(612, 792) == "page"
    assert route_image(689, 162) == "line-split"
    assert route_image(1327, 77, force_mode="line-nosplit") == "line-nosplit"


def test_strict_model_resolution_enforces_aux_hashes_even_with_reader_override(tmp_path: Path) -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    with pytest.raises(FileNotFoundError):
        resolve_pinned_models(lock, variant="fp16", model_dir=tmp_path)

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

    # Even with --reader-path override, corrupt auxiliary models MUST still fail SHA-256 verification!
    custom_reader = tmp_path / "custom_v2.onnx"
    custom_reader.write_bytes(b"custom-v2")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        resolve_pinned_models(lock, variant="fp16", model_dir=tmp_path, reader_path=custom_reader)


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

    batched = [_make_page(f"p{i}") for i in range(4)]
    fix_book(batched)
    assert batched[0].lines[0].role == Role.HEADER

    single = _make_page("p0001")
    fix_book([single])
    assert single.lines[0].role == Role.BODY


def test_faithful_shipped_markdown_primary_and_heading_levels() -> None:
    page = Page(
        name="p0001",
        width=1000,
        height=1400,
        lines=[
            Line(box=(400, 30, 600, 70), text="رأس الصفحة 12", visual="رأس الصفحة 12", role=Role.HEADER),
            Line(box=(300, 100, 700, 140), text="الباب الأول", visual="الباب الأول", role=Role.HEADING, start=True),
            Line(box=(100, 180, 900, 220), text="مقدمة قبل الجدول", visual="مقدمة قبل الجدول", role=Role.BODY),
            Line(box=(100, 300, 900, 500), text="داخل الجدول", visual="داخل الجدول", role=Role.TABLE),
            Line(box=(100, 600, 900, 650), text="خاتمة بعد الجدول", visual="خاتمة بعد الجدول", role=Role.BODY),
        ],
        order=[0, 1, 2, 3, 4],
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
    # Primary misraj hyp MUST equal verbatim shipped export.markdown (matching convert.py heading levels `##`)!
    assert ser["hyp"] == ser["hyp_export_md"]
    assert ser["hyp_export_md"].startswith("## الباب الأول")
    assert "رأس الصفحة 12" in ser["hyp_plain"]
    assert "رأس الصفحة 12" not in ser["hyp_noheaders"]

    # Diagnostic pipe-table serialization is stored separately and preserves reading order
    text_md = render_page_with_pipe_tables(page, include_headers=True)
    assert ser["hyp_diag_plain_tables"] == text_md
    assert text_md.index("مقدمة قبل الجدول") < text_md.index("| الاسم | القيمة |") < text_md.index("خاتمة بعد الجدول")
    res = nuqta_score.score_misraj([{"id": "t:0", "ref": text_md, "hyp": text_md}], with_teds=True)
    assert res["teds"] == pytest.approx(100.0)


def test_resume_provenance_validation_and_truncated_tail_recovery(tmp_path: Path) -> None:
    p = tmp_path / "kitab_hindawi.jsonl"
    good_row = {
        "id": "train-00000-of-00001:0",
        "dataset": "kitab_hindawi",
        "model_reader_sha256": "abc123",
        "route": "page",
        "hyp": "مرحبا\u2028بالعالم",  # Unicode line separator inside string MUST survive!
    }
    # Write one valid line + one half-written trailing line without newline
    p.write_bytes((json.dumps(good_row, ensure_ascii=False) + "\n" + '{"id": "train-00000-of-00001:1", "hyp').encode())

    done, recovered = load_existing_jsonl_for_resume(
        p,
        dataset_name="kitab_hindawi",
        expected_force_mode="router",
        expected_reader_sha256="abc123",
        expected_omit_ref=True,
    )
    assert recovered == 1
    assert done == {"train-00000-of-00001:0"}
    rows = list(iter_jsonl_strict(p))
    assert len(rows) == 1 and rows[0]["hyp"] == "مرحبا\u2028بالعالم"

    # Mismatched force_mode / dataset / ref policy MUST fail loudly!
    with pytest.raises(RuntimeError, match="incompatible with force_mode"):
        load_existing_jsonl_for_resume(
            p,
            dataset_name="kitab_hindawi",
            expected_force_mode="line-nosplit",
            expected_reader_sha256="abc123",
            expected_omit_ref=True,
        )
    with pytest.raises(RuntimeError, match="dataset provenance mismatch"):
        load_existing_jsonl_for_resume(
            p,
            dataset_name="kitab_khatt",
            expected_force_mode="router",
            expected_reader_sha256="abc123",
            expected_omit_ref=True,
        )


def test_nfc_exact_letter_and_symmetric_plain_normalizers() -> None:
    a = "اللّٰهِ ﷺ فِي كِتَابٍ"
    b = "اللّٰهِ ﷺ فِي كِتَابٍ"
    assert normalize_strict_nfc(a) == normalize_strict_nfc(b)
    assert "ﷺ" in normalize_strict_nfc(a)
    assert "ﷺ" in normalize_exact_letter(a)

    assert normalize_exact_letter("عَلَى كِتَابِـي") == "على كتابي"
    assert normalize_exact_letter("مدرسة") != normalize_exact_letter("مدرسه")
    assert normalize_exact_letter("إسلام") != normalize_exact_letter("اسلام")

    # Self-closing <img/> followed by real text and later <img>...</img> MUST NOT erase real text!
    md = (
        "# عنوان\n\n"
        '<img src="a.png"/> نص مهم بين الصورتين <img>ignored</img>\n'
        "image here\n\n"
        "[رابط](https://example.com) &amp; \\| نص\n\n"
        "| العمود الأول | العمود الثاني |\n| --- | --- |\n| **قيمة** | 42 |\n"
    )
    plain = strip_markup_keep_cells(md)
    assert "نص مهم بين الصورتين" in plain
    assert "ignored" not in plain
    assert "image here" not in plain.lower()
    assert "رابط" in plain and "https://example.com" not in plain
    assert "&" in plain and "&amp;" not in plain
    assert "عنوان" in plain and "العمود الأول" in plain and "قيمة" in plain and "42" in plain

    assert token_multiset_f1(["ألف باء جيم"], ["جيم ألف باء"]) == pytest.approx(1.0)


def test_tashkeel_arabic_letter_denominator_and_confusions() -> None:
    # Spaces, punctuation, and digits MUST NOT inflate ref_unvocalized_arabic_letters!
    ref = "كَتُب 123 ! ة ي"
    hyp = "كَتبِ 123 ! ه ى"
    m = tashkeel_and_confusion_metrics([ref], [hyp])
    assert m["ref_vocalized_bases"] == 2  # ك, ت
    assert m["ref_unvocalized_arabic_letters"] == 1  # ONLY ب (ة, ي were substituted; digits/spaces excluded)
    assert m["tashkeel_invented_mark_rate"] == pytest.approx(1.0)  # ب got invented kasra
    assert m["tashkeel_f1"] == pytest.approx(0.5)
    assert m["confusions_per_1k"]["teh_marbuta_to_heh"] == pytest.approx(1000.0)
    assert m["confusions_per_1k"]["yeh_to_alef_maksura"] == pytest.approx(1000.0)


def test_strict_validation_refusals_partials_khattparagraph_and_hyp_field(tmp_path: Path) -> None:
    # Refusals with empty hyp -> counted as error & refusal; usable partial output with error flag -> kept intact!
    p = tmp_path / "preds.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"id": "a:0", "ref": "مرحبا بالعالم", "hyp": "مرحبا بالعالم", "alt": "بديل"}),
                json.dumps({"id": "a:1", "ref": "كتاب قديم", "hyp": "<<ERROR Timeout>>"}),
                json.dumps({"id": "a:2", "ref": "نص ثالث", "hyp": "", "finish_reason": "SAFETY"}),
                json.dumps({"id": "a:3", "ref": "نص رابع", "hyp": "نص را", "error": "max_tokens_partial"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows, errs, refusals = load_prediction_rows(p, strict=False)
    assert errs == 2 and refusals == 1
    assert rows[1]["hyp"] == "" and rows[2]["hyp"] == ""
    assert rows[3]["hyp"] == "نص را" and rows[3]["is_error"] is False

    # Missing requested --hyp-field MUST raise KeyError (no silent fallback to 'hyp')!
    with pytest.raises(KeyError, match="hyp_noheaders"):
        load_prediction_rows(p, hyp_field="hyp_noheaders", strict=False)

    # Obsolete old-* rows in kitab_khattparagraph MUST be rejected even with strict=False!
    kp_bad = tmp_path / "kitab_khattparagraph.jsonl"
    kp_bad.write_text(json.dumps({"id": "old-00000-of-00001:0", "ref": "س", "hyp": "س"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="old-"):
        load_prediction_rows(kp_bad, dataset_name="kitab_khattparagraph", strict=False)

    # sanitize_json replaces NaN with None and strips private keys -> strict JSON succeeds
    cleaned = sanitize_json({"a": float("nan"), "_priv": [1, 2], "b": 1.5})
    assert cleaned == {"a": None, "b": 1.5}
    json.dumps(cleaned, allow_nan=False)


def test_paired_bootstrap_chrf_mars_cluster_guard_and_holm() -> None:
    # Verify exact vectorized chrF2 parity with sacrebleu.corpus_chrf to 1e-11
    refs = ["بسم الله الرحمن الرحيم", "الحمد لله رب العالمين", "الرحمن الرحيم مالك يوم الدين", ""]
    hyps = ["بسم الله الرحمن الرحىم", "الحمد لله العالمين", "الرحمن الرحيم مالك يوم الدين", "خطأ"]
    stats = _chrf_per_page_stats(refs, hyps)
    vec = float(_chrf_from_summed_stats(stats.sum(axis=0)))
    sb = corpus_chrf(hyps, [refs]).score
    assert vec == pytest.approx(sb, abs=1e-11)

    # 1-cluster dataset MUST be marked underpowered (never significant!)
    same_rows_a = [{"id": f"x:{i}", "ref": "نفس الجملة بالضبط", "hyp": "نفس الجملة بالضبط"} for i in range(30)]
    same_rows_b = [{"id": f"x:{i}", "ref": "نفس الجملة بالضبط", "hyp": "نفس الجملة خطأ"} for i in range(30)]
    sa1 = score_dataset_rows(same_rows_a, recipe="kitab")
    sb1 = score_dataset_rows(same_rows_b, recipe="kitab")
    res_1cl = paired_bootstrap_cer_diff(sa1, sb1, n_replicates=1000, seed=0)
    assert res_1cl["n_clusters"] == 1
    assert res_1cl["ci_reliable"] is False
    assert res_1cl["significant"] is False
    assert res_1cl["winner"] == "underpowered"

    # 25 independent clusters -> reliable, deterministic, exact MARS & TEDS bootstrap
    rows_a = [
        {
            "id": f"x:{i}",
            "ref": f"جملة فريدة رقم {i}\n| أ | ب |\n| --- | --- |\n| {i} | ٢ |",
            "hyp": f"جملة فريدة رقم {i}\n| أ | ب |\n| --- | --- |\n| {i} | ٢ |",
        }
        for i in range(25)
    ]
    rows_b = [{"id": f"x:{i}", "ref": r["ref"], "hyp": f"خطأ رقم {i}"} for i, r in enumerate(rows_a)]
    ma = score_dataset_rows(rows_a, recipe="misraj")
    mb = score_dataset_rows(rows_b, recipe="misraj")
    chrf_d, mars_d = paired_bootstrap_chrf_and_mars_diff(ma, mb, n_replicates=1000, seed=0)
    assert chrf_d["ci_reliable"] is True and chrf_d["winner"] == "A"
    assert mars_d is not None and mars_d["ci_reliable"] is True and mars_d["winner"] == "A"
    assert mars_d["point_a"] == pytest.approx(ma["mars"], abs=1e-9)
    assert mars_d["point_b"] == pytest.approx(mb["mars"], abs=1e-9)

    td = paired_bootstrap_teds_diff(ma, mb, n_replicates=1000, seed=0)
    assert td["ci_reliable"] is True and td["winner"] == "A"

    mac = paired_bootstrap_kitab_macro_diff({"s1": ma}, {"s1": mb}, ["s1"], n_replicates=1000, seed=0)
    assert mac["ci_reliable"] is True and mac["winner"] == "A"

    # Holm-Bonferroni correction across 2 candidates
    cands = [
        {"best": "A", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.001},
        {"best": "B", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.04},
        {"best": "C", "ci_reliable": True, "all_beat_unadjusted": False, "max_p_value": 0.001},
    ]
    apply_holm_bonferroni(cands, alpha=0.05)
    assert cands[0]["bold_winner"] == "A"
    assert cands[1]["bold_winner"] == "B"  # 0.04 * 1 < 0.05
    assert cands[2]["bold_winner"] is None


def test_contamination_audit_shuffled_tsv_stream_shingles_and_short_substrings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    (data_root / "stage3_train").mkdir(parents=True)
    # Short lines (<50 chars each!) in corpus.txt whose concatenated stream matches a 60+ char benchmark item
    (data_root / "corpus.txt").write_text(
        "هذا نص عربي قصير أول في السطر\nوهذا تكملة نفس النص العربي الطويل جدا هنا\nقال السلام عليكم ورحمة الله\n",
        encoding="utf-8",
    )
    # Shuffled Stage 3 TSV: line 002 appears BEFORE line 001! Numeric sorting MUST restore 001 -> 002!
    (data_root / "stage3_train" / "labels.tsv").write_text(
        "images/book1_r0010_000002.png\tالسطر الثاني بعد الأول مباشرة في نفس الصفحة\n"
        "images/book1_r0010_000001.png\tالسطر الأول من الصفحة التراثية الكاملة قبل\n",
        encoding="utf-8",
    )

    fake_lock = {"datasets": {"mock_ds": {"recipe": "kitab"}}}
    fake_refs = {
        # Spans 2 short lines in corpus.txt -> MUST be caught by stream shingle50!
        "train:0": "هذا نص عربي قصير أول في السطر وهذا تكملة نفس النص العربي الطويل جدا هنا",
        # Spans shuffled Stage 3 lines 001 + 002 -> MUST be caught after numeric sorting!
        "train:1": "الصفحة التراثية الكاملة قبل السطر الثاني بعد الأول",
        # Short item (<50 chars, <5 words) appearing as a substring inside corpus.txt
        "train:2": "السلام عليكم",
        # Clean item
        "train:3": "نص مختلف تماما غير موجود في أي ملف تدريب على الإطلاق",
    }
    monkeypatch.setattr("eval.audit_contamination.load_locked_references", lambda ds, lock, data_dir=None: fake_refs)

    # Missing required active sources MUST fail loudly unless allow_missing_sources=True
    with pytest.raises(FileNotFoundError):
        run_contamination_audit(lock=fake_lock, data_root=data_root, dataset_names=["mock_ds"])

    audit = run_contamination_audit(
        lock=fake_lock, data_root=data_root, dataset_names=["mock_ds"], allow_missing_sources=True
    )
    info = audit["datasets"]["mock_ds"]
    assert info["waraqa_active_stream_shingle50_hits"] >= 1
    assert "train:0" in info["waraqa_active_flagged_ids"]
    assert "train:1" in info["waraqa_active_flagged_ids"]
    assert info["waraqa_active_short_substring_hits"] == 1
    assert "train:3" not in info["waraqa_active_flagged_ids"]
    md = render_contamination_markdown(audit)
    assert "Unflagged by Avail. Screens" in md


def test_publication_gate_verdict_and_pareto_honesty() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    incomplete_scores = {
        "strict_validated": False,
        "all_complete": False,
        "models": {"waraqa": {"provenance": {"has_run_config": False}}},
    }
    with pytest.raises(ValueError, match="not strict"):
        validate_scores_for_publication(incomplete_scores, ["waraqa"], allow_draft=False)

    scores = {
        "strict_validated": True,
        "all_complete": True,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 0,
        "models": {
            "waraqa": {
                "provenance": {
                    "has_run_config": True,
                    "status": "complete",
                    "diagnostic_override": False,
                    "total_model_bytes": 224123345,
                },
                "datasets": {
                    "kitab_hindawi": {"samples": 200, "cer": 0.015, "errors": 0, "runaways": 0, "recipe": "kitab"},
                    "al_ghayah_50": {
                        "samples": 50,
                        "cer": 0.02,
                        "legacy_base_cer": 0.018,
                        "cer_page_median": 0.019,
                        "errors": 0,
                        "runaways": 0,
                        "recipe": "kitab",
                    },
                },
                "kitab_summary": {
                    "kitab_printed_5": {"subsets": 5, "items": 1750, "cer_official_2dp": 0.04, "cer_unrounded": 0.038},
                    "kitab_oos_8": {"subsets": 8, "items": 2010, "cer_official_2dp": 0.40, "cer_unrounded": 0.40},
                    "kitab_all_13": {"subsets": 13, "items": 3760, "cer_official_2dp": 0.26, "cer_unrounded": 0.26},
                },
                "sensitivity": {
                    "kitab_hindawi": {"never_seen": {"samples": 0, "note": "0 unseen items (all 200 evaluated)"}}
                },
            },
            "nuqta4b": {
                "provenance": {
                    "has_run_config": False,
                    "status": "external_or_untracked",
                    "diagnostic_override": False,
                },
                "datasets": {
                    "kitab_hindawi": {"samples": 200, "cer": 0.014, "errors": 0, "runaways": 0, "recipe": "kitab"},
                    "al_ghayah_50": {
                        "samples": 50,
                        "cer": 0.017,
                        "legacy_base_cer": 0.016,
                        "cer_page_median": 0.016,
                        "errors": 0,
                        "runaways": 0,
                        "recipe": "kitab",
                    },
                },
                "kitab_summary": {
                    "kitab_printed_5": {"subsets": 5, "items": 1750, "cer_official_2dp": 0.03, "cer_unrounded": 0.032},
                    "kitab_oos_8": {"subsets": 8, "items": 2010, "cer_official_2dp": 0.08, "cer_unrounded": 0.08},
                    "kitab_all_13": {"subsets": 13, "items": 3760, "cer_official_2dp": 0.06, "cer_unrounded": 0.06},
                },
                "sensitivity": {},
            },
        },
        "row_winners": {
            "datasets": {"kitab_hindawi": {"best": "nuqta4b", "runner_up": "waraqa", "bold_winner": None}},
            "kitab_macro": {"kitab_printed_5": {"best": "nuqta4b", "runner_up": "waraqa", "bold_winner": "nuqta4b"}},
        },
        "comparisons": {
            "waraqa__vs__nuqta4b": {
                "model_a": "waraqa",
                "model_b": "nuqta4b",
                "kitab_macro": {
                    "kitab_printed_5": {
                        "diff_a_minus_b": 0.006,
                        "ci95": [-0.002, 0.014],
                        "p_value": 0.12,
                        "ci_reliable": True,
                        "winner": "tie",
                    }
                },
            }
        },
    }
    verdict = render_precommitted_verdict(scores, waraqa_key="waraqa", nuqta4b_key="nuqta4b")
    assert "`224.1 MB` complete CPU pipeline" in verdict
    assert "statistically tied with" in verdict
    assert "complex mixed documents" not in verdict  # Must NOT mislabel 8-set OOS as mixed docs!
    assert "5.0× lower error" in verdict

    md = render_benchmarks_markdown(
        scores,
        lock=lock,
        model_order=["waraqa", "nuqta4b"],
        display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
        waraqa_key="waraqa",
        nuqta4b_key="nuqta4b",
    )
    assert "| KITAB Hindawi | Printed modern books | 200 | 1.50% | 1.40% |" in md
    assert "**3.00% (3.20%)**" in md
    assert "0 unseen items (all 200 evaluated)" in md
    assert "Plain Exact-Letter CER (w/ cells)" in md
    # Al-Ghayah-50 table MUST NOT display an Exact-Letter CER column!
    ag_sec = md.split("## Track 3 (Phase 1)")[1].split("## Sensitivity")[0]
    assert "Exact-Letter" not in ag_sec

    svg = render_pareto_svg(
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 3.8, "highlight": True}],
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 26.0, "highlight": True}],
        cloud_refs_printed=[{"label": "Gemini", "cer_pct": 2.1}],
        cloud_refs_all13=[{"label": "Gemini", "cer_pct": 7.5}],
    )
    assert svg.startswith("<svg") and "stroke-dasharray" in svg and "Cloud)" in svg


def test_direct_script_execution_help() -> None:
    """Every eval script MUST work both via ``python -m eval.<name>`` and direct ``python eval/<name>.py``."""
    repo = Path(__file__).resolve().parent.parent
    for script in ("eval/run_waraqa.py", "eval/score_suite.py", "eval/audit_contamination.py", "eval/render_report.py"):
        proc = subprocess.run(
            [sys.executable, str(repo / script), "--help"], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"{script} failed direct execution: {proc.stderr}"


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
    rows, errs, refusals = load_prediction_rows(
        _NUQTA_MISRAJ_CACHE / filename,
        dataset_name="misraj_dococr",
        lock=lock,
        strict=True,
    )
    assert errs == 0 and refusals == 0 and len(rows) == 400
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
    m_rows, m_err, _ = load_prediction_rows(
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
            p = _SALAH_WARAQA_V1_CACHE / mode / f"{stem}.jsonl"
            raw_rows, _ = nuqta_score.read_rows(p)
            scored = nuqta_score.score_kitab(raw_rows)
            assert scored["cer"] == pytest.approx(val["cer"], abs=1e-9)
            if stem != "kitab_khattparagraph":
                # Also verify strict locked-ID & ref parity via load_prediction_rows!
                locked_rows, _, _ = load_prediction_rows(p, dataset_name=stem, lock=lock, strict=True)
                assert len(locked_rows) == lock["datasets"][stem]["row_count"]
            elif mode == "page":
                train_only = [r for r in raw_rows if str(r["id"]).startswith("train-")]
                assert len(train_only) == 200
                assert round(100.0 * nuqta_score.score_kitab(train_only)["cer"], 2) == 46.08
