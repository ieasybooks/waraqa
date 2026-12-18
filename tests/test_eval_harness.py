"""Unit, fairness, statistical, and acceptance tests for the reproducible Waraqa evaluation harness (eval/)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub.constants import HF_HUB_CACHE
from sacrebleu import corpus_chrf

from eval.audit_contamination import (
    DEFAULT_HINDAWI_PROVENANCE_PATH,
    render_contamination_markdown,
    run_contamination_audit,
)
from eval.fetch_acceptance_fixtures import HF_PRED_COMMIT, HF_PRED_REPO, MISRAJ_CACHE_DIR
from eval.render_report import (
    _resolve_verified_disk_mb,
    render_benchmarks_markdown,
    render_pareto_svg,
    render_precommitted_verdict,
    render_verdict_notes,
    validate_scores_for_publication,
)
from eval.run_waraqa import (
    DATASET_GROUPS,
    DEFAULT_LOCK_PATH,
    is_page,
    iter_jsonl_strict,
    load_existing_jsonl_for_resume,
    load_lock,
    render_page_with_pipe_tables,
    resolve_pinned_models,
    route_image,
    serialize_page,
    sha256_file,
)
from eval.score_suite import (
    DEFAULT_CLUSTER_MAPS_PATH,
    DEFAULT_DEV_IDS_PATH,
    _build_clusters,
    _chrf_from_summed_stats,
    _chrf_per_page_stats,
    apply_holm_bonferroni,
    check_declared_inventory,
    expected_prep_size,
    load_contamination_slices,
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


def test_datasets_lock_and_pinned_artifacts_integrity() -> None:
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

    # Frozen Hindawi provenance (all 200 pages across 29 books in shards 0-2) & book-level cluster map
    h_prov = json.loads(DEFAULT_HINDAWI_PROVENANCE_PATH.read_text(encoding="utf-8"))
    kh = h_prov["kitab_hindawi"]
    assert kh["attributed_pages"] == 200
    assert kh["unique_books"] == 29
    assert len(kh["exact_sampled_chapter_ids"]) == 4
    assert len(kh["sampled_book_ids"]) == 50
    assert len(kh["unsampled_book_ids"]) == 150
    assert kh["unattributed_ids"] == []
    cmaps = json.loads(DEFAULT_CLUSTER_MAPS_PATH.read_text(encoding="utf-8"))
    assert len(cmaps["kitab_hindawi"]) == 200
    assert len(set(cmaps["kitab_hindawi"].values())) == 29
    assert len(cmaps["al_ghayah_50"]) == 50

    # Frozen competitor lock: Tesseract two-branch router + tessdata_best SHA, Gemini thinking_level, GGUF protocol
    comp_lock = json.loads((DEFAULT_LOCK_PATH.parent / "competitors.lock.json").read_text(encoding="utf-8"))
    tess = comp_lock["competitors"]["tesseract-5"]
    assert tess["tessdata_model"]["sha256"] == "ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896"
    assert "4.0" not in json.dumps(tess["psm_router"])
    gem = comp_lock["competitors"]["gemini"]
    assert gem["decoding"]["thinking_level"] == "LOW"
    assert gem["decoding"]["temperature"] is None
    assert "thinking_budget" not in gem["decoding"]
    gguf = comp_lock["competitors"]["nuqta-0.8b-gguf-cpu"]
    assert "primary_cpu_timing" in gguf["preprocessing"] and "kitab_hindawi" in gguf["prompts"]
    assert "nuqta.text.PROMPTS['as-written']" in gguf["prompts"]["kitab_hindawi"]
    assert "nuqta.text.PROMPTS['markdown']" in gguf["prompts"]["misraj_dococr"]


def test_dev_ids_truthful_exposure_and_v1_scoping() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    dev = json.loads(DEFAULT_DEV_IDS_PATH.read_text(encoding="utf-8"))
    assert dev["applies_to_model_version"] == "v1"
    assert dev["cluster_rule"] == "exact_normalized_reference_duplicates"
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

    # Passing pinned INT8 reader via --reader-path with --variant fp16 MUST fail loudly (no variant spoofing)!
    fake_lock = json.loads(json.dumps(lock))
    for rel in (
        "models/v1.onnx",
        "models/v1-int8.onnx",
        "book/lines.onnx",
        "book/layout.onnx",
        "book/couplets.onnx",
        "book/english.onnx",
        "book/tables.onnx",
    ):
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(rel.encode("utf-8"))
        fake_lock["waraqa_models"]["files"][rel]["sha256"] = sha256_file(fp)

    with pytest.raises(ValueError, match="conflicting with --variant 'fp16'"):
        resolve_pinned_models(
            fake_lock,
            variant="fp16",
            model_dir=tmp_path,
            reader_path=tmp_path / "models/v1-int8.onnx",
        )
    res_int8 = resolve_pinned_models(
        fake_lock,
        variant="int8",
        model_dir=tmp_path,
        reader_path=tmp_path / "models/v1-int8.onnx",
    )
    assert res_int8.resolved_variant == "int8" and res_int8.custom_reader is False
    res_custom = resolve_pinned_models(
        fake_lock,
        variant="fp16",
        model_dir=tmp_path,
        reader_path=custom_reader,
    )
    assert res_custom.resolved_variant == "custom" and res_custom.custom_reader is True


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
    # Primary misraj hyp MUST equal verbatim shipped export.markdown (preserving trailing newline & `##` levels)!
    assert ser["hyp"] == ser["hyp_export_md"]
    assert ser["hyp_export_md"].startswith("## الباب الأول")
    assert ser["hyp_export_md"].endswith("\n")
    assert "رأس الصفحة 12" in ser["hyp_plain"]
    assert "رأس الصفحة 12" not in ser["hyp_noheaders"]

    # Diagnostic pipe-table serialization is stored separately and preserves reading order
    text_md = render_page_with_pipe_tables(page, include_headers=True)
    assert ser["hyp_diag_plain_tables"] == text_md
    assert text_md.index("مقدمة قبل الجدول") < text_md.index("| الاسم | القيمة |") < text_md.index("خاتمة بعد الجدول")
    res = nuqta_score.score_misraj([{"id": "t:0", "ref": text_md, "hyp": text_md}], with_teds=True)
    assert res["teds"] == pytest.approx(100.0)


def test_resume_provenance_validation_missing_newline_error_route_and_truncated_tail(tmp_path: Path) -> None:
    p = tmp_path / "kitab_hindawi.jsonl"
    good_row = {
        "id": "train-00000-of-00001:0",
        "dataset": "kitab_hindawi",
        "dataset_commit_sha": "commit1",
        "model_reader_sha256": "abc123",
        "waraqa_version": "0.1.2",
        "git_sha": "deadbeef",
        "route": "page",
        "width": 600,
        "height": 900,
        "hyp": "مرحبا\u2028بالعالم",  # Unicode line separator inside string MUST survive!
    }
    err_row = {
        "id": "train-00000-of-00001:1",
        "dataset": "kitab_hindawi",
        "dataset_commit_sha": "commit1",
        "model_reader_sha256": "abc123",
        "waraqa_version": "0.1.2",
        "git_sha": "deadbeef",
        "route": "error",
        "width": 0,
        "height": 0,
        "hyp": "<<ERROR UnidentifiedImageError: corrupt>>",
        "error": "UnidentifiedImageError: corrupt",
    }
    # 1. Valid last line WITHOUT trailing LF -> resume MUST append '\n' so next append never corrupts JSONL!
    p.write_bytes(
        (json.dumps(good_row, ensure_ascii=False) + "\n" + json.dumps(err_row, ensure_ascii=False)).encode("utf-8")
    )
    done, recovered = load_existing_jsonl_for_resume(
        p,
        dataset_name="kitab_hindawi",
        expected_force_mode="router",
        expected_reader_sha256="abc123",
        expected_omit_ref=True,
        expected_commit_sha="commit1",
        expected_waraqa_version="0.1.2",
        expected_git_sha="deadbeef",
    )
    assert recovered == 0
    assert done == {"train-00000-of-00001:0", "train-00000-of-00001:1"}
    assert p.read_bytes().endswith(b"\n")

    # 2. Half-written trailing line -> truncated cleanly
    with p.open("ab") as fh:
        fh.write(b'{"id": "train-00000-of-00001:2", "hyp')
    done2, recovered2 = load_existing_jsonl_for_resume(
        p,
        dataset_name="kitab_hindawi",
        expected_force_mode="router",
        expected_reader_sha256="abc123",
        expected_omit_ref=True,
        expected_commit_sha="commit1",
        expected_waraqa_version="0.1.2",
        expected_git_sha="deadbeef",
    )
    assert recovered2 == 1 and done2 == done
    rows = list(iter_jsonl_strict(p))
    assert len(rows) == 2 and rows[0]["hyp"] == "مرحبا\u2028بالعالم"

    # 3. Mismatched git_sha, dataset_commit_sha, or geometry-incompatible route MUST fail loudly!
    with pytest.raises(RuntimeError, match="git_sha mismatch"):
        load_existing_jsonl_for_resume(
            p,
            dataset_name="kitab_hindawi",
            expected_force_mode="router",
            expected_reader_sha256="abc123",
            expected_omit_ref=True,
            expected_git_sha="other_sha",
        )
    with pytest.raises(RuntimeError, match="dataset_commit_sha mismatch"):
        load_existing_jsonl_for_resume(
            p,
            dataset_name="kitab_hindawi",
            expected_force_mode="router",
            expected_reader_sha256="abc123",
            expected_omit_ref=True,
            expected_commit_sha="other_commit",
        )

    bad_route = tmp_path / "bad_route.jsonl"
    bad_row = dict(good_row, route="line-split", width=579, height=920)
    bad_route.write_text(json.dumps(bad_row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incompatible with geometry"):
        load_existing_jsonl_for_resume(
            bad_route,
            dataset_name="kitab_hindawi",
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

    # Test ALL image tag forms: <image>image here</image> (Misraj :10), self-closing <img/>,
    # AND unclosed <img src="a"> followed by real text and paired <img>ignored</img>!
    md = (
        "# عنوان\n\n"
        "<image>image here</image>\n"
        '<img src="a.png"> نص مهم أول <img>ignored1</img>\n'
        '<img src="b.png"/> نص مهم ثاني <img>ignored2</img>\n'
        "image here\n\n"
        "[رابط](https://example.com) &amp; \\| نص\n\n"
        "| العمود الأول | العمود الثاني |\n| --- | --- |\n| **قيمة** | 42 |\n"
    )
    plain = strip_markup_keep_cells(md)
    assert "نص مهم أول" in plain
    assert "نص مهم ثاني" in plain
    assert "ignored1" not in plain and "ignored2" not in plain
    assert "image here" not in plain.lower()
    assert "رابط" in plain and "https://example.com" not in plain
    assert "&" in plain and "&amp;" not in plain
    assert "عنوان" in plain and "العمود الأول" in plain and "قيمة" in plain and "42" in plain

    assert token_multiset_f1(["ألف باء جيم"], ["جيم ألف باء"]) == pytest.approx(1.0)


def test_tashkeel_arabic_letter_denominator_and_confusions() -> None:
    ref = "كَتُب 123 ! ة ي"
    hyp = "كَتبِ 123 ! ه ى"
    m = tashkeel_and_confusion_metrics([ref], [hyp])
    assert m["ref_vocalized_bases"] == 2  # ك, ت
    assert m["ref_unvocalized_arabic_letters"] == 1  # ONLY ب
    assert m["tashkeel_invented_mark_rate"] == pytest.approx(1.0)
    assert m["tashkeel_f1"] == pytest.approx(0.5)
    assert m["confusions_per_1k"]["teh_marbuta_to_heh"] == pytest.approx(1000.0)
    assert m["confusions_per_1k"]["yeh_to_alef_maksura"] == pytest.approx(1000.0)


def test_strict_validation_forbidden_fields_errors_refusals_partials_and_al_ghayah_scope(tmp_path: Path) -> None:
    p = tmp_path / "preds.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps({"id": "a:0", "ref": "مرحبا بالعالم", "hyp": "مرحبا بالعالم", "alt": "بديل"}),
                json.dumps({"id": "a:1", "ref": "كتاب قديم", "hyp": "<<ERROR SAFETY>>", "finish_reason": "SAFETY"}),
                json.dumps({"id": "a:2", "ref": "نص ثالث", "hyp": "", "finish_reason": "RECITATION"}),
                json.dumps({"id": "a:3", "ref": "نص رابع", "hyp": None, "error": "TimeoutError"}),
                json.dumps({"id": "a:4", "ref": "نص خامس", "hyp": "نص خا", "error": "max_tokens_partial"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Forbidden hyp_fields (e.g. 'ref') MUST fail loudly immediately!
    for bad in ("ref", "reference", "id", "dataset", "error"):
        with pytest.raises(ValueError, match="forbidden --hyp-field"):
            load_prediction_rows(p, hyp_field=bad, strict=False)

    # Error sentinel with SAFETY counts as BOTH error and refusal; null hyp with error flag avoids KeyError;
    # non-empty partial retains text AND partial_with_error metadata!
    rows, errs, refusals = load_prediction_rows(p, strict=False)
    assert errs == 3 and refusals == 2
    assert rows[1]["hyp"] == "" and rows[1]["is_refusal"] is True
    assert rows[2]["hyp"] == "" and rows[2]["is_refusal"] is True
    assert rows[3]["hyp"] == "" and rows[3]["is_error"] is True
    assert rows[4]["hyp"] == "نص خا" and rows[4]["is_error"] is False and rows[4]["partial_with_error"] is True

    scored = score_dataset_rows(rows, recipe="kitab", n_errors=errs, n_refusals=refusals)
    assert scored["partial_errors"] == 1

    # Al-Ghayah-50 MUST omit strict_nfc_cer & exact_letter_cer and forbid include_tashkeel!
    ag_scored = score_dataset_rows(rows, recipe="kitab", dataset_name="al_ghayah_50", n_errors=errs)
    assert "strict_nfc_cer" not in ag_scored
    assert "exact_letter_cer" not in ag_scored
    assert "legacy_base_cer" in ag_scored
    with pytest.raises(ValueError, match="forbidden on al_ghayah_50"):
        score_dataset_rows(rows, recipe="kitab", dataset_name="al_ghayah_50", include_tashkeel=True)

    # Missing requested --hyp-field on a non-error row MUST raise KeyError (no silent fallback)!
    with pytest.raises(KeyError, match="hyp_noheaders"):
        load_prediction_rows(p, hyp_field="hyp_noheaders", strict=False)

    # Obsolete old-* rows in kitab_khattparagraph MUST be rejected even with strict=False!
    kp_bad = tmp_path / "kitab_khattparagraph.jsonl"
    kp_bad.write_text(json.dumps({"id": "old-00000-of-00001:0", "ref": "س", "hyp": "س"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="old-"):
        load_prediction_rows(kp_bad, dataset_name="kitab_khattparagraph", strict=False)

    cleaned = sanitize_json({"a": float("nan"), "_priv": [1, 2], "b": 1.5})
    assert cleaned == {"a": None, "b": 1.5}
    json.dumps(cleaned, allow_nan=False)


def test_paired_bootstrap_union_find_clustering_and_exact_holm_bonferroni() -> None:
    # Verify exact vectorized chrF2 parity with sacrebleu.corpus_chrf to 1e-11
    refs = ["بسم الله الرحمن الرحيم", "الحمد لله رب العالمين", "الرحمن الرحيم مالك يوم الدين", ""]
    hyps = ["بسم الله الرحمن الرحىم", "الحمد لله العالمين", "الرحمن الرحيم مالك يوم الدين", "خطأ"]
    stats = _chrf_per_page_stats(refs, hyps)
    vec = float(_chrf_from_summed_stats(stats.sum(axis=0)))
    sb = corpus_chrf(hyps, [refs]).score
    assert vec == pytest.approx(sb, abs=1e-11)

    # Union-find clustering: partial book map MUST NOT split an identical-reference cluster!
    clusters = _build_clusters(
        ids=["p:0", "p:1", "p:2", "p:3"],
        default_cluster_keys=["same_ref", "same_ref", "other_ref", "unique_ref"],
        cluster_map={"p:0": "bookA", "p:2": "bookA"},
    )
    assert len(clusters) == 2
    assert sorted(clusters[0]) == [0, 1, 2]
    assert clusters[1] == [3]

    # 1-cluster dataset MUST be marked underpowered (never significant!)
    same_rows_a = [{"id": f"x:{i}", "ref": "نفس الجملة بالضبط", "hyp": "نفس الجملة بالضبط"} for i in range(30)]
    same_rows_b = [{"id": f"x:{i}", "ref": "نفس الجملة بالضبط", "hyp": "نفس الجملة خطأ"} for i in range(30)]
    sa1 = score_dataset_rows(same_rows_a, recipe="kitab")
    sb1 = score_dataset_rows(same_rows_b, recipe="kitab")
    res_1cl = paired_bootstrap_cer_diff(sa1, sb1, n_replicates=1000, seed=0)
    assert res_1cl["n_clusters"] == 1 and res_1cl["ci_reliable"] is False and res_1cl["winner"] == "underpowered"

    # 25 independent clusters -> reliable exact MARS & TEDS bootstrap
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
    assert paired_bootstrap_teds_diff(ma, mb, n_replicates=1000, seed=0)["winner"] == "A"
    assert paired_bootstrap_kitab_macro_diff({"s1": ma}, {"s1": mb}, ["s1"], n_replicates=1000, seed=0)["winner"] == "A"

    # Holm counterexample #1 (Opus P2-1): 1 row at p=0.01 + 19 non-sig powered rows -> p_holm=0.20, NO bold!
    cands_20 = [{"best": "A", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.01}] + [
        {"best": "B", "ci_reliable": True, "all_beat_unadjusted": False, "max_p_value": 0.50} for _ in range(19)
    ]
    apply_holm_bonferroni(cands_20, alpha=0.05)
    assert cands_20[0]["holm_family_size"] == 20
    assert cands_20[0]["p_holm"] == pytest.approx(0.20)
    assert cands_20[0]["bold_winner"] is None

    # Holm-Bonferroni counterexample #2 (Astra P1 #3): ArabicOCR p=0.029297 + KHATT p=1.0 -> p_holm=0.058594, NO bold!
    cands_2 = [
        {"best": "A", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.029297},
        {"best": "B", "ci_reliable": True, "all_beat_unadjusted": False, "max_p_value": 1.0},
    ]
    apply_holm_bonferroni(cands_2, alpha=0.05)
    assert cands_2[0]["p_holm"] == pytest.approx(0.058594)
    assert cands_2[0]["bold_winner"] is None

    # Genuine wins survive Holm: 0.001 * 2 = 0.002 (< 0.05) and 0.02 * 1 = 0.02 (< 0.05); underpowered excluded from m
    cands_win = [
        {"best": "A", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.001},
        {"best": "B", "ci_reliable": True, "all_beat_unadjusted": True, "max_p_value": 0.02},
        {"best": "C", "ci_reliable": False, "all_beat_unadjusted": True, "max_p_value": 0.001},
    ]
    apply_holm_bonferroni(cands_win, alpha=0.05)
    assert cands_win[0]["bold_winner"] == "A"
    assert cands_win[1]["bold_winner"] == "B"
    assert cands_win[2]["bold_winner"] is None


def test_contamination_audit_ordered_docs_no_shuffled_join_short_substrings_and_hindawi_books(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    (data_root / "stage3_train").mkdir(parents=True)
    # Two unrelated 4-word shuffled lines (zero 5-grams individually) MUST NOT be bridged into 50-ch shingles!
    (data_root / "corpus.txt").write_text(
        "المخطوطات التراثية المستقلة تماما\nالاكتشافات العلمية المختلفة كليا\nقال السلام عليكم ورحمة الله\n",
        encoding="utf-8",
    )
    # Shuffled Stage 3 TSV: line 002 appears BEFORE line 001 -> numeric sorting restores 001 -> 002!
    (data_root / "stage3_train" / "labels.tsv").write_text(
        "images/book1_r0010_000002.png\tالسطر الثاني بعد الأول مباشرة في نفس الصفحة\n"
        "images/book1_r0010_000001.png\tالسطر الأول من الصفحة التراثية الكاملة قبل\n",
        encoding="utf-8",
    )
    fake_hprov = tmp_path / "hindawi_prov.json"
    fake_hprov.write_text(
        json.dumps(
            {
                "kitab_hindawi": {
                    "exact_sampled_chapter_ids": ["train:3"],
                    "sampled_book_ids": ["train:3"],
                    "unattributed_ids": ["train:4"],
                }
            }
        ),
        encoding="utf-8",
    )

    fake_lock = {"datasets": {"kitab_hindawi": {"recipe": "kitab"}}}
    fake_refs = {
        # Joins two unrelated 4-word shuffled corpus.txt lines (66 chars) -> MUST NOT be falsely flagged!
        "train:0": "المخطوطات التراثية المستقلة تماما الاكتشافات العلمية المختلفة كليا",
        # Spans shuffled Stage 3 lines 001 + 002 -> MUST be caught after numeric sorting!
        "train:1": "الصفحة التراثية الكاملة قبل السطر الثاني بعد الأول",
        # Short item (<50 chars, <5 words) appearing as a substring inside corpus.txt -> preserved separately!
        "train:2": "السلام عليكم",
        # Same-book Hindawi training page
        "train:3": "نص من فصل آخر داخل نفس الكتاب الهنداوي المختار سابقا بدون تداخل حرفي مباشر",
        # Unattributed Hindawi page
        "train:4": "نص مختلف تماما غير موجود في أي ملف تدريب على الإطلاق ولا في أي كتاب",
    }
    monkeypatch.setattr("eval.audit_contamination.load_locked_references", lambda ds, lock, data_dir=None: fake_refs)

    with pytest.raises(FileNotFoundError):
        run_contamination_audit(
            lock=fake_lock,
            data_root=data_root,
            dataset_names=["kitab_hindawi"],
            hindawi_provenance_path=fake_hprov,
        )

    audit = run_contamination_audit(
        lock=fake_lock,
        data_root=data_root,
        dataset_names=["kitab_hindawi"],
        hindawi_provenance_path=fake_hprov,
        allow_missing_sources=True,
    )
    info = audit["datasets"]["kitab_hindawi"]
    assert "train:0" not in info["waraqa_active_flagged_ids"]  # zero false shuffled-line bridging!
    assert "train:1" in info["waraqa_active_flagged_ids"]
    assert info["waraqa_active_short_substring_ids"] == ["train:2"]
    assert info["waraqa_same_book_training_ids"] == ["train:3"]
    assert info["has_unresolved_waraqa_provenance"] is True
    assert info["has_unresolved_provenance"] is True
    assert info["unflagged_by_available_screens_count"] == 3  # excludes train:1 (active) & train:3 (same-book)
    assert info["unflagged_incl_short_substrings_count"] == 2  # also excludes train:2 (short substring)
    assert "corpus.txt" in audit["source_file_sha256"]

    # Verify load_contamination_slices wires unflagged_incl_short_substrings!
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    slices = load_contamination_slices(audit_path)
    assert "train:2" in slices["kitab_hindawi"]["unflagged_incl_short_substrings"]
    assert "train:3" in slices["kitab_hindawi"]["unflagged_by_available_screens"]

    # Whole-dataset Nuqta training exposure (HistoricalBooks 10/10) -> 0 unflagged items!
    hb_lock = {"datasets": {"kitab_historicalbooks": {"recipe": "kitab"}}}
    hb_refs = {f"train:{i}": f"كتاب تاريخي مطبوع قديم رقم {i}" for i in range(10)}
    monkeypatch.setattr("eval.audit_contamination.load_locked_references", lambda ds, lock, data_dir=None: hb_refs)
    hb_audit = run_contamination_audit(
        lock=hb_lock,
        data_root=data_root,
        dataset_names=["kitab_historicalbooks"],
        hindawi_provenance_path=fake_hprov,
        allow_missing_sources=True,
    )
    hb_info = hb_audit["datasets"]["kitab_historicalbooks"]
    assert hb_info["nuqta_whole_dataset_training_exposure"] is True
    assert hb_info["unflagged_by_available_screens_count"] == 0

    md = render_contamination_markdown(audit)
    assert "**5** locked benchmark items across **1** dataset(s)" in md  # actual count, NEVER hardcoded 4,272!
    assert "4,272" not in md
    assert "11 KHATT-line + 13 Muharaf" in md
    assert "| `kitab_hindawi` | 5 |" in md
    assert "3 *" in md


def _make_clean_pub_scores(lock_sha: str) -> dict:
    return {
        "schema_version": 3,
        "strict_validated": True,
        "all_complete": True,
        "with_teds": True,
        "lock_sha256": lock_sha,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 0,
        "models": {
            "waraqa": {
                "hyp_field": "hyp",
                "diagnostic_hyp_field": False,
                "provenance": {
                    "has_run_config": True,
                    "provenance_kind": "fresh_run",
                    "status": "complete",
                    "diagnostic_override": False,
                    "git_dirty": False,
                    "lock_matches": True,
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
                "hyp_field": "hyp",
                "diagnostic_hyp_field": False,
                "provenance": {
                    "has_run_config": True,
                    "provenance_kind": "verified_archival",
                    "source_files_sha256": {"misraj_dococr.jsonl": "0" * 64},
                    "archival_hashes_verified": True,
                    "status": "complete",
                    "diagnostic_override": False,
                    "git_dirty": False,
                    "lock_matches": True,
                    "total_model_bytes": 9749762832,
                },
                "datasets": {
                    "kitab_hindawi": {"samples": 200, "cer": 0.014, "errors": 1, "runaways": 0, "recipe": "kitab"},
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
            "headline_models": ["waraqa", "nuqta4b"],
            "datasets": {"kitab_hindawi": {"best": "nuqta4b", "runner_up": "waraqa", "bold_winner": None}},
            "kitab_macro": {"kitab_printed_5": {"best": "nuqta4b", "runner_up": "waraqa", "bold_winner": "nuqta4b"}},
        },
        "comparisons": {
            "waraqa__vs__nuqta4b": {
                "model_a": "waraqa",
                "model_b": "nuqta4b",
                "datasets": {
                    "kitab_hindawi": {
                        "matched_successful_only": {
                            "matched_ok_items": 199,
                            "total_shared_items": 200,
                            "errors_a": 0,
                            "errors_b": 1,
                            "cer_a": 0.015,
                            "cer_b": 0.011,
                        }
                    }
                },
                "kitab_macro": {
                    "kitab_printed_5": {
                        "diff_a_minus_b": 0.006,
                        "ci95": [-0.002, 0.014],
                        "p_value": 0.12,
                        "ci_reliable": True,
                        "winner": "tie",
                    },
                    "kitab_oos_8": {
                        "diff_a_minus_b": 0.32,
                        "ci95": [0.30, 0.34],
                        "p_value": 0.0001,
                        "ci_reliable": True,
                        "winner": "B",
                    },
                },
            }
        },
    }


def test_publication_gate_strict_rejections_verdict_pareto_and_appendix() -> None:
    lock = load_lock(DEFAULT_LOCK_PATH)
    lock_sha = sha256_file(DEFAULT_LOCK_PATH)

    # Verify EVERY publication gate failure mode is rejected when allow_draft=False!
    for mut_name, mut_fn in (
        (
            "diagnostic_hyp_field",
            lambda s: s["models"]["waraqa"].update(hyp_field="hyp_diag_plain_tables", diagnostic_hyp_field=True),
        ),
        ("missing_run_config", lambda s: s["models"]["nuqta4b"]["provenance"].update(has_run_config=False)),
        ("dirty_git", lambda s: s["models"]["waraqa"]["provenance"].update(git_dirty=True)),
        ("no_teds", lambda s: s.update(with_teds=False)),
        ("low_bootstrap", lambda s: s.update(bootstrap_replicates=49)),
        ("excluded_from_headline", lambda s: s["row_winners"].update(headline_models=["waraqa"])),
        ("archival_unverified", lambda s: s["models"]["nuqta4b"]["provenance"].update(archival_hashes_verified=False)),
        ("contamination_missing", lambda s: s.update(contamination_sha256="a" * 64)),
        ("lock_mismatch", lambda s: s.update(lock_sha256="0" * 64)),
    ):
        bad = _make_clean_pub_scores(lock_sha)
        mut_fn(bad)
        with pytest.raises(ValueError, match="refusing publication render"):
            validate_scores_for_publication(bad, ["waraqa", "nuqta4b"], lock_sha=lock_sha, allow_draft=False)
        # Under allow_draft=True, DRAFT banner MUST always appear in rendered Markdown & standalone verdict!
        draft_md = render_benchmarks_markdown(
            bad,
            lock=lock,
            model_order=["waraqa", "nuqta4b"],
            display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
            lock_sha=lock_sha,
            allow_draft=True,
        )
        assert "DRAFT / UNVERIFIED REPORT" in draft_md, f"missing draft banner for {mut_name}"
        draft_v = render_precommitted_verdict(
            bad, waraqa_key="waraqa", nuqta4b_key="nuqta4b", lock_sha=lock_sha, allow_draft=True
        )
        assert draft_v.startswith("**[DRAFT / UNVERIFIED]** "), f"missing draft verdict prefix for {mut_name}"

    # Single-model model_order excluded from headline_models MUST also fail strict publication!
    bad_single = _make_clean_pub_scores(lock_sha)
    bad_single["row_winners"]["headline_models"] = ["nuqta4b"]
    with pytest.raises(ValueError, match="excluded from row_winners.headline_models"):
        validate_scores_for_publication(bad_single, ["waraqa"], lock_sha=lock_sha, allow_draft=False)

    # Comparisons involving models outside model_order MUST NOT leak into Markdown!
    scores_extra_comp = _make_clean_pub_scores(lock_sha)
    scores_extra_comp["comparisons"]["waraqa__vs__diag"] = {
        "model_a": "waraqa",
        "model_b": "diag_hidden",
        "kitab_macro": {
            "kitab_printed_5": {
                "diff_a_minus_b": 0.0,
                "ci95": [0.0, 0.0],
                "p_value": 1.0,
                "ci_reliable": True,
                "winner": "tie",
            }
        },
    }
    clean_md_no_leak = render_benchmarks_markdown(
        scores_extra_comp,
        lock=lock,
        model_order=["waraqa", "nuqta4b"],
        display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
        lock_sha=lock_sha,
    )
    assert "diag_hidden" not in clean_md_no_leak

    # Pareto footprint MUST NOT accept missing provenance.total_model_bytes!
    with pytest.raises(ValueError, match="provenance.total_model_bytes"):
        _resolve_verified_disk_mb("fake", {"provenance": {}})

    # Clean scores pass strictly, render OOS CI + dynamic Nuqta-4B GB footprint, matched-OK table & Appendix!
    scores = _make_clean_pub_scores(lock_sha)
    verdict = render_precommitted_verdict(scores, waraqa_key="waraqa", nuqta4b_key="nuqta4b", lock_sha=lock_sha)
    assert "`224.1 MB` complete CPU pipeline" in verdict
    assert "`9.75 GB GPU`" in verdict
    assert "statistically tied with" in verdict
    assert "5.0× lower error" in verdict
    assert "95% CI [+30.00, +34.00] pp" in verdict

    appendix = [("Waraqa Fixed Page", scores)]
    md = render_benchmarks_markdown(
        scores,
        lock=lock,
        model_order=["waraqa", "nuqta4b"],
        display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
        waraqa_key="waraqa",
        nuqta4b_key="nuqta4b",
        appendix_scores=appendix,
        lock_sha=lock_sha,
    )
    assert "DRAFT / UNVERIFIED REPORT" not in md
    assert "| KITAB Hindawi | Printed modern books | 200 | 1.50% | 1.40% (1 err) |" in md
    assert "**3.00% (3.20%)**" in md
    assert "0 unseen items (all 200 evaluated)" in md
    assert "Matched Successful-Only Comparisons" in md
    assert "199/200" in md
    assert "## Appendix — Non-Headline Companions & Diagnostics" in md
    ag_sec = md.split("## Track 3 — ")[1].split("## Sensitivity")[0]
    assert "Exact-Letter" not in ag_sec

    svg_clean = render_pareto_svg(
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 3.8, "highlight": True}],
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 26.0, "highlight": True}],
        cloud_refs_printed=[{"label": "Gemini", "cer_pct": 2.1}],
        cloud_refs_all13=[{"label": "Gemini", "cer_pct": 7.5}],
    )
    assert svg_clean.startswith("<svg") and "stroke-dasharray" in svg_clean and "DRAFT" not in svg_clean

    svg_draft = render_pareto_svg(
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 3.8, "highlight": True}],
        [{"label": "Waraqa v1", "disk_mb": 224.1, "cer_pct": 26.0, "highlight": True}],
        n_printed=1750,
        n_all13=3760,
        draft_banner="DRAFT / UNVERIFIED CHART (1 publication check(s) failed)",
    )
    assert "DRAFT / UNVERIFIED CHART" in svg_draft and "n = 1,750" in svg_draft


def test_strict_provenance_schema_fresh_and_archival_and_pareto_cli(tmp_path: Path) -> None:
    """Verify archival lock enforcement, complete 10-row fresh provenance/geometry, exposure & atomic render CLI."""
    from eval.render_report import main as render_main
    from eval.run_waraqa import load_locked_metadata
    from eval.score_suite import main as score_main
    from eval.score_suite import score_model_dir

    lock = load_lock(DEFAULT_LOCK_PATH)
    lock_sha = sha256_file(DEFAULT_LOCK_PATH)

    # 1. Archival directory MUST fail on missing source_files_sha256, wrong digest, missing competitor_key,
    #    unknown competitor_key, missing upstream_file, OR mismatched top-level upstream_file!
    from eval.score_suite import _verify_archival_file_digest

    arch_dir = tmp_path / "arch"
    arch_dir.mkdir()
    arch_jsonl = arch_dir / "kitab_historicalbooks.jsonl"
    arch_jsonl.write_text(json.dumps({"id": "train-00000-of-00001:0", "ref": "x", "hyp": "x"}) + "\n", encoding="utf-8")
    real_sha = sha256_file(arch_jsonl)

    for cfg_obj, err_pat in (
        (
            {"provenance_kind": "verified_archival", "status": "complete", "lock_sha256": lock_sha},
            "source_files_sha256",
        ),
        (
            {
                "provenance_kind": "verified_archival",
                "status": "complete",
                "lock_sha256": lock_sha,
                "source_files_sha256": {"kitab_historicalbooks.jsonl": "0" * 64},
            },
            "archival SHA-256 mismatch",
        ),
        (
            {
                "provenance_kind": "verified_archival",
                "status": "complete",
                "lock_sha256": lock_sha,
                "source_files_sha256": {"kitab_historicalbooks.jsonl": real_sha},
            },
            "pinned 'competitor_key'",
        ),
        (
            {
                "provenance_kind": "verified_archival",
                "competitor_key": "made-up",
                "status": "complete",
                "lock_sha256": lock_sha,
                "source_files_sha256": {"kitab_historicalbooks.jsonl": real_sha},
            },
            "pinned 'competitor_key'",
        ),
    ):
        (arch_dir / "run_config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            score_model_dir(arch_dir, lock=lock, lock_sha=lock_sha, strict=False)

    # Test missing upstream_file AND top-level upstream_file variant swap directly against matching competitor pin!
    fake_by_name = {"file_a.jsonl": real_sha, "file_b.jsonl": "f" * 64}
    fake_by_comp = {"nuqta-4b": {real_sha, "f" * 64}}
    with pytest.raises(ValueError, match="must declare 'upstream_file'"):
        _verify_archival_file_digest(
            arch_jsonl,
            {
                "provenance_kind": "verified_archival",
                "competitor_key": "nuqta-4b",
                "source_files_sha256": {"kitab_historicalbooks.jsonl": real_sha},
            },
            pinned_by_name=fake_by_name,
            pinned_by_comp=fake_by_comp,
        )
    with pytest.raises(ValueError, match="mismatches pinned competitors.lock.json digest"):
        _verify_archival_file_digest(
            arch_jsonl,
            {
                "provenance_kind": "verified_archival",
                "competitor_key": "nuqta-4b",
                "upstream_file": "file_b.jsonl",
                "source_files_sha256": {"kitab_historicalbooks.jsonl": real_sha},
            },
            pinned_by_name=fake_by_name,
            pinned_by_comp=fake_by_comp,
        )
    # Exact match passes cleanly!
    _verify_archival_file_digest(
        arch_jsonl,
        {
            "provenance_kind": "verified_archival",
            "competitor_key": "nuqta-4b",
            "upstream_file": "file_a.jsonl",
            "source_files_sha256": {"kitab_historicalbooks.jsonl": real_sha.upper()},
        },
        pinned_by_name=fake_by_name,
        pinned_by_comp=fake_by_comp,
    )

    # 2. Complete 10-row fresh_run on kitab_historicalbooks: baseline PASSES; removing ANY single provenance or
    #    geometry field (on normal OR error rows!) MUST trigger THAT exact validation failure (zero coverage masking)!
    hb_sizes: dict[str, tuple[int, int]] = {}
    hb_refs, hb_imgs = load_locked_metadata(
        "kitab_historicalbooks", lock, include_image_hashes=True, out_sizes=hb_sizes
    )
    valid_rsha = "a" * 64
    base_rows = [
        {
            "id": sid,
            "dataset": "kitab_historicalbooks",
            "dataset_commit_sha": lock["datasets"]["kitab_historicalbooks"]["commit_sha"],
            "model_reader_sha256": valid_rsha,
            "waraqa_version": "0.1.2",
            "git_sha": "g" * 40,
            "image_sha256": hb_imgs[sid],
            "width": hb_sizes[sid][0],
            "height": hb_sizes[sid][1],
            "route": route_image(*hb_sizes[sid], force_mode="router"),
            "hyp": "نص",
        }
        for sid in hb_refs
    ]
    fresh_cfg = {
        "provenance_kind": "fresh_run",
        "model_family": "waraqa",
        "reader_sha256": valid_rsha,
        "waraqa_version": "0.1.2",
        "git_sha": "g" * 40,
        "force_mode": "router",
    }
    fresh_jsonl = tmp_path / "fresh.jsonl"
    fresh_jsonl.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    loaded, errs, _ = load_prediction_rows(
        fresh_jsonl, dataset_name="kitab_historicalbooks", lock=lock, strict=True, run_config=fresh_cfg
    )
    assert len(loaded) == 10 and errs == 0

    for _mut_desc, mut_fn, err_pat in (
        ("strip_git_sha", lambda r: r.pop("git_sha"), "git_sha mismatch"),
        ("strip_waraqa_version", lambda r: r.pop("waraqa_version"), "waraqa_version mismatch"),
        ("strip_image_sha256", lambda r: r.pop("image_sha256"), "invalid SHA-256"),
        ("strip_width", lambda r: r.pop("width"), "missing integer width/height"),
        ("wrong_width", lambda r: r.update(width=1), "dimensions"),
        ("wrong_route", lambda r: r.update(route="line-split"), "mismatches canonical geometry"),
        (
            "error_row_missing_geometry",
            lambda r: (r.update(hyp="<<ERROR boom>>", error="boom"), r.pop("width")),
            "missing integer width/height",
        ),
        (
            "error_row_wrong_route",
            lambda r: r.update(hyp="<<ERROR boom>>", error="boom", route="line-split"),
            "mismatches canonical geometry",
        ),
    ):
        rows_copy = [dict(r) for r in base_rows]
        mut_fn(rows_copy[0])
        fresh_jsonl.write_text("\n".join(json.dumps(r) for r in rows_copy) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=err_pat):
            load_prediction_rows(
                fresh_jsonl, dataset_name="kitab_historicalbooks", lock=lock, strict=True, run_config=fresh_cfg
            )

    # 2b. Empty, null, or missing reader_sha256 in a fresh Waraqa run_config MUST NEVER bypass strict checks
    #     or admit pinned INT8 rows into headline_models!
    for bad_cfg in (
        dict(fresh_cfg, reader_sha256=""),
        dict(fresh_cfg, reader_sha256=None),
        {k: v for k, v in fresh_cfg.items() if k != "reader_sha256"},
    ):
        fresh_jsonl.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required field 'reader_sha256'"):
            load_prediction_rows(
                fresh_jsonl, dataset_name="kitab_historicalbooks", lock=lock, strict=True, run_config=bad_cfg
            )

    # 2c. Legitimate non-Waraqa competitor fresh_run (no Waraqa keys or model_reader_sha256) passes cleanly!
    comp_ident = {
        "competitor_key": "nuqta-4b",
        "variant": "recommended",
        "model_commit_sha": "fc8aea83",
        "decoding_sha256": "d586",
        "runner_sha256": "b2b6",
    }
    comp_rows = [
        {
            "id": sid,
            "dataset": "kitab_historicalbooks",
            "image_sha256": hb_imgs[sid],
            "hyp": "نص",
            "width": hb_sizes[sid][0],
            "height": hb_sizes[sid][1],
            "prep_width": expected_prep_size(*hb_sizes[sid], "enlarge")[0],
            "prep_height": expected_prep_size(*hb_sizes[sid], "enlarge")[1],
            **comp_ident,
        }
        for sid in hb_refs
    ]
    comp_jsonl = tmp_path / "comp.jsonl"
    comp_jsonl.write_text("\n".join(json.dumps(r) for r in comp_rows) + "\n", encoding="utf-8")
    comp_cfg = {
        "provenance_kind": "fresh_run",
        "model_family": "nuqta",
        "competitor_key": "nuqta-4b",
        "variant": "recommended",
        "status": "complete",
        "lock_sha256": lock_sha,
    }
    comp_loaded, comp_errs, _ = load_prediction_rows(
        comp_jsonl, dataset_name="kitab_historicalbooks", lock=lock, strict=True, run_config=comp_cfg
    )
    assert len(comp_loaded) == 10 and comp_errs == 0

    # 3. Uppercase pinned INT8 reader SHA-256 MUST still be excluded from default headline_models!
    int8_dir = tmp_path / "waraqa_fp16_spoof"
    int8_dir.mkdir()
    upper_int8 = lock["waraqa_models"]["files"]["models/v1-int8.onnx"]["sha256"].upper()
    int8_rows = [dict(r, model_reader_sha256=upper_int8) for r in base_rows]
    (int8_dir / "kitab_historicalbooks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in int8_rows) + "\n", encoding="utf-8"
    )
    (int8_dir / "run_config.json").write_text(
        json.dumps(
            {
                "provenance_kind": "fresh_run",
                "model_family": "waraqa",
                "variant": "fp16",
                "reader_sha256": upper_int8,
                "waraqa_version": "0.1.2",
                "git_sha": "g" * 40,
                "git_dirty": False,
                "force_mode": "router",
                "status": "complete",
                "lock_sha256": lock_sha,
            }
        ),
        encoding="utf-8",
    )
    scores_int8_json = tmp_path / "scores_int8.json"
    assert score_main([str(int8_dir), "--bootstrap", "0", "--json", str(scores_int8_json)]) == 0
    s_int8 = json.loads(scores_int8_json.read_text(encoding="utf-8"))
    assert "waraqa_fp16_spoof" not in s_int8["row_winners"]["headline_models"]

    # 3b. A diag_meta.json sidecar (written by tools/diag_wrap.py) marks a run diagnostic: it is left out of the
    #     default headline models, and naming it in --headline-models fails.
    fp16_dir, diag_dir = tmp_path / "waraqa_fp16", tmp_path / "waraqa_diag"
    for d in (fp16_dir, diag_dir):
        d.mkdir()
        (d / "kitab_historicalbooks.jsonl").write_text(
            "\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8"
        )
        (d / "run_config.json").write_text(json.dumps(fresh_cfg), encoding="utf-8")
    (diag_dir / "diag_meta.json").write_text(json.dumps({"kind": "gate3_diagnostic"}), encoding="utf-8")
    scores_diag_json = tmp_path / "scores_diag.json"
    assert score_main([str(fp16_dir), str(diag_dir), "--bootstrap", "0", "--json", str(scores_diag_json)]) == 0
    s_diag = json.loads(scores_diag_json.read_text(encoding="utf-8"))
    assert s_diag["row_winners"]["headline_models"] == ["waraqa_fp16"]
    assert s_diag["models"]["waraqa_diag"]["provenance"]["diagnostic_override"] is True
    assert s_diag["models"]["waraqa_diag"]["provenance"]["diag_meta_kind"] == "gate3_diagnostic"
    assert "diag_meta_kind" not in s_diag["models"]["waraqa_fp16"]["provenance"]
    with pytest.raises(ValueError, match=r"diagnostic runs, which never rank: \['waraqa_diag'\]"):
        score_main(
            [str(fp16_dir), str(diag_dir), "--headline-models", "waraqa_fp16", "waraqa_diag", "--bootstrap", "0"]
        )

    # 4. Unflagged slice with contamination_sha256=None MUST fail (no None==None bypass!), and n=0 slice keeps '*'!
    scores_unfl = _make_clean_pub_scores(lock_sha)
    scores_unfl["models"]["waraqa"]["sensitivity"]["kitab_historicalbooks"] = {
        "unflagged_by_available_screens": {"samples": 0, "note": "0 items remaining"}
    }
    with pytest.raises(ValueError, match="contamination audit mismatch/missing"):
        validate_scores_for_publication(scores_unfl, ["waraqa", "nuqta4b"], lock_sha=lock_sha, allow_draft=False)
    scores_unfl["contamination_sha256"] = "b" * 64
    md_hb = render_benchmarks_markdown(
        scores_unfl,
        lock=lock,
        model_order=["waraqa", "nuqta4b"],
        display_names={"waraqa": "Waraqa v1", "nuqta4b": "Nuqta-4B"},
        contamination={"datasets": {"kitab_historicalbooks": {"total_items": 10, "has_unresolved_provenance": True}}},
        contamination_sha="b" * 64,
        lock_sha=lock_sha,
    )
    assert "Unflagged by avail. screens (n=0) *" in md_hb

    # 5. Embedded verdict model & Pareto-only diagnostic model validated BEFORE writing ANY file (atomic prepare)!
    scores = _make_clean_pub_scores(lock_sha)
    scores["models"]["diag_m"] = json.loads(json.dumps(scores["models"]["waraqa"]))
    scores["models"]["diag_m"]["hyp_field"] = "hyp_noheaders"
    scores["models"]["diag_m"]["diagnostic_hyp_field"] = True
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")

    # Missing Pareto model MUST raise before writing Markdown!
    meta_missing_pareto = tmp_path / "meta_missing.json"
    meta_missing_pareto.write_text(
        json.dumps(
            {
                "model_order": ["waraqa"],
                "pareto_models": {"waraqa": {"label": "Waraqa"}, "nonexistent": {"label": "Ghost"}},
            }
        ),
        encoding="utf-8",
    )
    out_md_m = tmp_path / "out_missing.md"
    out_svg_m = tmp_path / "out_missing.svg"
    with pytest.raises(ValueError, match="missing from scores.json"):
        render_main(
            [
                "--scores",
                str(scores_path),
                "--metadata",
                str(meta_missing_pareto),
                "--benchmarks-md",
                str(out_md_m),
                "--pareto-svg",
                str(out_svg_m),
                "--allow-draft",
            ]
        )
    assert not out_md_m.exists() and not out_svg_m.exists()

    # Embedded verdict model (diag_m as nuqta4b_key without --verdict-out) MUST stamp BOTH MD & Pareto SVG!
    meta_embed = tmp_path / "meta_embed.json"
    meta_embed.write_text(
        json.dumps(
            {
                "model_order": ["waraqa"],
                "waraqa_key": "waraqa",
                "nuqta4b_key": "diag_m",
                "pareto_models": {"waraqa": {"label": "Waraqa v1"}},
            }
        ),
        encoding="utf-8",
    )
    out_md = tmp_path / "out.md"
    out_svg = tmp_path / "out.svg"
    with pytest.raises(ValueError, match="refusing publication render"):
        render_main(
            [
                "--scores",
                str(scores_path),
                "--metadata",
                str(meta_embed),
                "--benchmarks-md",
                str(out_md),
                "--pareto-svg",
                str(out_svg),
            ]
        )
    assert not out_md.exists() and not out_svg.exists()
    # The standalone notes name the same models, so they get the same publication checks.
    out_notes = tmp_path / "notes.md"
    with pytest.raises(ValueError, match="refusing publication render"):
        render_main(
            ["--scores", str(scores_path), "--metadata", str(meta_embed), "--verdict-notes-out", str(out_notes)]
        )
    assert not out_notes.exists()
    rc = render_main(
        [
            "--scores",
            str(scores_path),
            "--metadata",
            str(meta_embed),
            "--benchmarks-md",
            str(out_md),
            "--pareto-svg",
            str(out_svg),
            "--allow-draft",
        ]
    )
    assert rc == 0
    assert "DRAFT / UNVERIFIED REPORT" in out_md.read_text(encoding="utf-8")
    assert "DRAFT / UNVERIFIED CHART" in out_svg.read_text(encoding="utf-8")


def test_direct_script_execution_help() -> None:
    """Every eval script MUST work both via ``python -m eval.<name>`` and direct ``python eval/<name>.py``."""
    repo = Path(__file__).resolve().parent.parent
    for script in (
        "eval/run_waraqa.py",
        "eval/score_suite.py",
        "eval/audit_contamination.py",
        "eval/render_report.py",
        "eval/build_hindawi_attribution.py",
        "eval/fetch_acceptance_fixtures.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(repo / script), "--help"]
            if script != "eval/fetch_acceptance_fixtures.py"
            else [sys.executable, "-c", "import eval.fetch_acceptance_fixtures"],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo,
        )
        assert proc.returncode == 0, f"{script} failed direct execution: {proc.stderr}"


# --------------------------------------------------------------------------- Exact Acceptance Tests
_NUQTA_MISRAJ_CACHE = MISRAJ_CACHE_DIR
# Where eval/fetch_acceptance_fixtures.py's snapshot_download puts the files, honouring HF_HOME / HF_HUB_CACHE.
_SALAH_WARAQA_V1_CACHE = (
    Path(HF_HUB_CACHE) / f"datasets--{HF_PRED_REPO.replace('/', '--')}" / "snapshots" / HF_PRED_COMMIT / "waraqa-v1"
)
_REQUIRE_ACCEPTANCE = os.environ.get("WARAQA_REQUIRE_ACCEPTANCE") == "1"


def _require_or_skip(path: Path, msg: str) -> None:
    if not path.is_file():
        if _REQUIRE_ACCEPTANCE:
            pytest.fail(f"WARAQA_REQUIRE_ACCEPTANCE=1: {msg} ({path})")
        pytest.skip(msg)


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
    _require_or_skip(_NUQTA_MISRAJ_CACHE / filename, "Cached Salah Misraj prediction JSONLs not present locally")
    lock = load_lock(DEFAULT_LOCK_PATH)
    rows, errs, refusals = load_prediction_rows(
        _NUQTA_MISRAJ_CACHE / filename,
        dataset_name="misraj_dococr",
        lock=lock,
        strict=True,
    )
    assert errs == 0 and refusals == 0 and len(rows) == 400
    res = score_dataset_rows(
        rows, recipe="misraj", dataset_name="misraj_dococr", teds_jobs=4, with_teds=True, n_errors=errs
    )
    assert round(res["mars"], 2) == expected_mars
    assert not math.isnan(res["teds"])


def test_acceptance_salah_waraqa_v1_exact() -> None:
    _require_or_skip(
        _SALAH_WARAQA_V1_CACHE / "scores_page.misraj.json", "Cached Salah waraqa-v1 HF predictions not present locally"
    )
    lock = load_lock(DEFAULT_LOCK_PATH)
    pub_misraj = next(iter(json.loads((_SALAH_WARAQA_V1_CACHE / "scores_page.misraj.json").read_text()).values()))
    m_rows, m_err, _ = load_prediction_rows(
        _SALAH_WARAQA_V1_CACHE / "page/misraj_dococr.jsonl",
        dataset_name="misraj_dococr",
        lock=lock,
        strict=True,
    )
    m_res = score_dataset_rows(
        m_rows, recipe="misraj", dataset_name="misraj_dococr", teds_jobs=4, with_teds=True, n_errors=m_err
    )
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
                locked_rows, _, _ = load_prediction_rows(p, dataset_name=stem, lock=lock, strict=True)
                assert len(locked_rows) == lock["datasets"][stem]["row_count"]
            elif mode == "page":
                train_only = [r for r in raw_rows if str(r["id"]).startswith("train-")]
                assert len(train_only) == 200
                assert round(100.0 * nuqta_score.score_kitab(train_only)["cer"], 2) == 46.08


# --------------------------------------------------------------------------- Gate 3 follow-ups
def test_gate3_tails_refusal_list_and_qari_slice(tmp_path: Path) -> None:
    from eval.score_suite import REFUSAL_FINISH_REASONS

    # Scorer refusal list must cover every reason the Gemini runner (REFUSAL_REASONS) treats as a refusal.
    for reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "OTHER"):
        assert reason in REFUSAL_FINISH_REASONS

    ref = "النص العربي هنا"
    rows = [
        {"id": "a", "ref": ref, "hyp": ref, "is_error": False, "is_refusal": False, "partial_with_error": False},
        {
            "id": "b",
            "ref": ref,
            "hyp": ref + " تكرار" * 200,  # runaway that hit the cap
            "is_error": False,
            "is_refusal": False,
            "partial_with_error": False,
            "hit_max_tokens": True,
        },
        {"id": "c", "ref": ref, "hyp": "", "is_error": True, "is_refusal": True, "partial_with_error": False},
        {"id": "d", "ref": ref, "hyp": "", "is_error": False, "is_refusal": False, "partial_with_error": False},
    ]
    plain = score_dataset_rows(rows, recipe="kitab", n_errors=1, n_refusals=1)
    assert "tails" not in plain
    s = score_dataset_rows(rows, recipe="kitab", n_errors=1, n_refusals=1, with_tails=True)
    t = s["tails"]
    assert t["hit_max_tokens"] == 1 and t["empty_non_error"] == 1
    assert s["runaways"] == 1 and t["clipped_2x"]["cer"] < s["cer"]  # upstream clip only trims the runaway
    assert t["answered_only"]["samples"] == 3  # the refusal row is dropped
    # No runaways -> clipped block reuses the official numbers exactly.
    s2 = score_dataset_rows(rows[:1], recipe="kitab", with_tails=True)
    assert s2["tails"]["clipped_2x"]["cer"] == s2["cer"] and "answered_only" not in s2["tails"]

    audit = {
        "datasets": {
            "kitab_patsocr": {"waraqa_flagged_ids": ["1"], "nuqta_flagged_ids": ["2"], "qari_flagged_ids": ["3"]},
            "kitab_arabicocr": {"qari_flagged_ids": ["9"]},
        }
    }
    p = tmp_path / "audit.json"
    p.write_text(json.dumps(audit), encoding="utf-8")
    sl = load_contamination_slices(p)
    assert sl["kitab_patsocr"]["unflagged_qari_text"] == {"3"}
    assert sl["kitab_patsocr"]["unflagged_by_available_screens"] == {"1", "2", "3"}
    assert sl["kitab_arabicocr"]["unflagged_by_available_screens"] == {"9"}


def test_gate3_diagnostic_companions_gate_and_gemini_cost(tmp_path: Path) -> None:
    from eval.latency_track import gemini_cost
    from eval.render_report import publication_gate_failures

    lock_sha = sha256_file(DEFAULT_LOCK_PATH)
    scores = _make_clean_pub_scores(lock_sha)
    diag = json.loads(json.dumps(scores["models"]["waraqa"]))
    diag["provenance"]["diagnostic_override"] = True
    scores["models"]["tess_enlarged"] = diag
    # A diagnostic run outside the Holm family is rejected as a headline column...
    fails = publication_gate_failures(scores, ["waraqa", "nuqta4b", "tess_enlarged"], lock_sha=lock_sha)
    assert any("tess_enlarged" in f and "diagnostic_override" in f for f in fails)
    assert any("tess_enlarged" in f and "headline_models" in f for f in fails)
    # ...but accepted as a declared non-ranked companion, which must still have clean provenance.
    ok = publication_gate_failures(
        scores, ["waraqa", "nuqta4b", "tess_enlarged"], lock_sha=lock_sha, diagnostic_models={"tess_enlarged"}
    )
    assert ok == []
    scores["models"]["tess_enlarged"]["provenance"]["git_dirty"] = True
    dirty = publication_gate_failures(
        scores, ["waraqa", "nuqta4b", "tess_enlarged"], lock_sha=lock_sha, diagnostic_models={"tess_enlarged"}
    )
    assert any("dirty" in f for f in dirty)
    # A companion may not also sit in the Holm family.
    scores["models"]["tess_enlarged"]["provenance"]["git_dirty"] = False
    scores["row_winners"]["headline_models"] = ["waraqa", "nuqta4b", "tess_enlarged"]
    both = publication_gate_failures(
        scores, ["waraqa", "nuqta4b", "tess_enlarged"], lock_sha=lock_sha, diagnostic_models={"tess_enlarged"}
    )
    assert any("must not be in row_winners.headline_models" in f for f in both)

    run = tmp_path / "gem"
    run.mkdir()
    recs = [
        {"id": "1", "finish_reason": "STOP", "prompt_tokens": 1000, "candidates_tokens": 100, "thoughts_tokens": 900},
        {"id": "2", "finish_reason": "RECITATION", "prompt_tokens": 1000, "candidates_tokens": 0, "thoughts_tokens": 0},
        {"id": "3", "finish_reason": "SAFETY", "prompt_tokens": 1000, "candidates_tokens": 0, "thoughts_tokens": 0},
    ]
    (run / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    cost = gemini_cost(
        run,
        {
            "unbilled_finish_reasons": ["RECITATION"],
            "rates_usd_per_1m": {"t": {"input": 1.0, "output_incl_thinking": 10.0}},
        },
    )
    # Billed: 2,000 input tokens + 1,000 output/thinking tokens; RECITATION row excluded; per 1k attempted items.
    assert cost["unbilled_rows"] == 1 and cost["unbilled_prompt_tokens"] == 1000
    assert math.isclose(cost["t"]["usd_total"], 0.002 + 0.01)
    assert math.isclose(cost["t"]["usd_per_1k_items"], round((0.002 + 0.01) * 1000 / 3, 4))


def test_gate3_verdict_oos_tie_wording() -> None:
    lock_sha = sha256_file(DEFAULT_LOCK_PATH)
    scores = _make_clean_pub_scores(lock_sha)
    for comp in scores["comparisons"].values():
        oos = comp.get("kitab_macro", {}).get("kitab_oos_8")
        if oos is not None:
            oos.update(winner="tie", ci95=[-0.03, 0.25])
    verdict = render_precommitted_verdict(scores, waraqa_key="waraqa", nuqta4b_key="nuqta4b", lock_sha=lock_sha)
    assert "not statistically significant" in verdict
    assert "lower error" not in verdict.split("out-of-scope")[1]


def test_gate4_cli_rejects_role_overlap_and_stamps_draft_summary(tmp_path: Path) -> None:
    from eval.render_report import main as render_main

    lock_sha = sha256_file(DEFAULT_LOCK_PATH)
    scores = _make_clean_pub_scores(lock_sha)
    sp = tmp_path / "scores.json"
    sp.write_text(json.dumps(scores), encoding="utf-8")
    meta = {"model_order": ["waraqa", "nuqta4b"], "diagnostic_models": ["nuqta4b"]}
    mp = tmp_path / "meta.json"
    mp.write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "summary.md"
    # A model cannot be both a ranked headline column and a non-ranked companion.
    with pytest.raises(ValueError, match="both headline"):
        render_main(["--scores", str(sp), "--metadata", str(mp), "--readme-summary-out", str(out)])
    assert not out.exists()

    # A draft (non-strict) scores file must stamp the README table, and refuse without --allow-draft.
    scores["strict_validated"] = False
    sp.write_text(json.dumps(scores), encoding="utf-8")
    mp.write_text(json.dumps({"model_order": ["waraqa", "nuqta4b"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing publication render"):
        render_main(["--scores", str(sp), "--metadata", str(mp), "--readme-summary-out", str(out)])
    render_main(["--scores", str(sp), "--metadata", str(mp), "--readme-summary-out", str(out), "--allow-draft"])
    assert out.read_text(encoding="utf-8").startswith("> **DRAFT / UNVERIFIED**")


def test_gate4_latency_entry_and_sensitivity_failure_fallback(tmp_path: Path, monkeypatch) -> None:
    import eval.gate3_sensitivity as g3
    from eval.latency_track import local_entry

    # latency_track.local_entry: subset IDs only, identity vs full run, load from the sidecar TSV.
    lat, full = tmp_path / "lat", tmp_path / "full"
    lat.mkdir()
    full.mkdir()
    lat_rows = [
        {"id": "a", "hyp": "x", "elapsed_s": 1.0},
        {"id": "b", "hyp": "y", "elapsed_s": 3.0},
        {"id": "c", "hyp": "z", "elapsed_s": 99.0},
    ]
    (lat / "ds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lat_rows), encoding="utf-8")
    full_rows = [{"id": "a", "hyp": "x"}, {"id": "b", "hyp": "DIFFERENT"}]
    (full / "ds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in full_rows), encoding="utf-8")
    tsv = [{"run": "lat", "load1": "0.2"}, {"run": "lat", "load1": "1.5"}, {"run": "other", "load1": "50"}]
    spec = {"key": "k", "label": "K", "hardware": "cpu", "latency_dir": "lat", "full_dir": "full"}
    e = local_entry(spec, {"ds": ["a", "b"]}, tsv, tmp_path)
    assert e["n"] == 2 and e["median_s"]["all"] == 2.0  # the extra row "c" is ignored
    assert e["identical_outputs"] == "1/2" and e["start_load1"] == 0.2 and e["max_load1"] == 1.5
    with pytest.raises(ValueError, match="lacks"):
        local_entry(spec, {"ds": ["a", "missing"]}, tsv, tmp_path)

    # gate3_sensitivity: a failed re-run page is excluded from the re-run columns and, with
    # keep_headline_on_failure, the full set is still scored with the headline output for it.
    ds = "kitab_arabicocr"
    monkeypatch.setattr(g3, "_REFS", {ds: {"p1": "نص عربي", "p2": "كلمات أخرى", "p3": "سطر ثالث"}})
    head, diag = tmp_path / "head", tmp_path / "diag"
    head.mkdir()
    diag.mkdir()
    h = [{"id": i, "hyp": t} for i, t in (("p1", "نص عربي"), ("p2", "كلمات"), ("p3", "سطر"))]
    d = [{"id": "p2", "hyp": "كلمات أخرى"}, {"id": "p3", "hyp": "<<ERROR: ValueError>>", "error": "ValueError: x"}]
    (head / f"{ds}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in h), encoding="utf-8")
    (diag / f"{ds}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in d), encoding="utf-8")
    (tmp_path / "plan.tsv").write_text(f"{ds}\tp2\n{ds}\tp3\n", encoding="utf-8")
    pair = {"dataset": ds, "headline_dir": "head", "diagnostic_dir": "diag", "planned_ids": "plan.tsv"}
    lock = load_lock(DEFAULT_LOCK_PATH)
    kept = {**pair, "keep_headline_on_failure": True, "failure_note": "why"}
    sec = g3._subset_compare(title="t", intro=[], pairs=[kept], lock=lock, root=tmp_path, teds_jobs=1, notes=[])
    row = sec["rows"][0]
    assert row[1].startswith("1 / 2 (+1 failed: why")
    assert "→" in row[-1] and "incomplete" not in row[-1]
    sec2 = g3._subset_compare(title="t", intro=[], pairs=[pair], lock=lock, root=tmp_path, teds_jobs=1, notes=[])
    assert "incomplete" in sec2["rows"][0][-1]


def test_gate4_sensitivity_refusals_as_outputs_and_macro(tmp_path: Path, monkeypatch) -> None:
    import eval.gate3_sensitivity as g3

    ds = "kitab_arabicocr"
    monkeypatch.setattr(g3, "_REFS", {ds: {"p1": "نص عربي", "p2": "كلمات أخرى"}})
    head, diag = tmp_path / "head", tmp_path / "diag"
    head.mkdir()
    diag.mkdir()
    h = [{"id": "p1", "hyp": "نص عربي"}, {"id": "p2", "hyp": "خطأ طويل جدا جدا جدا"}]
    d = [{"id": "p2", "hyp": "", "error": "refusal:SAFETY", "finish_reason": "SAFETY"}]
    (head / f"{ds}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in h), encoding="utf-8")
    (diag / f"{ds}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in d), encoding="utf-8")
    (tmp_path / "plan.tsv").write_text(f"{ds}\tp2\n", encoding="utf-8")
    pair = {
        "dataset": ds,
        "headline_dir": "head",
        "diagnostic_dir": "diag",
        "planned_ids": "plan.tsv",
        "refusals_are_outputs": True,
    }
    lock = load_lock(DEFAULT_LOCK_PATH)
    sec = g3._subset_compare(
        title="t",
        intro=[],
        pairs=[pair],
        lock=lock,
        root=tmp_path,
        teds_jobs=1,
        notes=[],
        macro_sets=[ds],
        macro_headline_dir="head",
    )
    # The refusal is compared as an empty output (1 / 1, no "failed"), and the macro row matches the full set.
    assert sec["rows"][0][1] == "1 / 1"
    assert sec["rows"][-1][0].startswith("**Macro over 1 sets**")
    assert sec["rows"][-1][-1] == sec["rows"][0][-1]


def test_gate4_sensitivity_macro_refuses_partial_rerun(tmp_path: Path, monkeypatch) -> None:
    import eval.gate3_sensitivity as g3

    a, b, c = "kitab_arabicocr", "kitab_hindawi", "kitab_patsocr"
    refs = {"p1": "نص عربي", "p2": "كلمات أخرى"}
    monkeypatch.setattr(g3, "_REFS", {a: refs, b: refs, c: refs})
    head, diag = tmp_path / "head", tmp_path / "diag"
    head.mkdir()
    diag.mkdir()
    rows = [{"id": "p1", "hyp": "نص عربي"}, {"id": "p2", "hyp": "كلمات"}]
    for ds in (a, b, c):
        (head / f"{ds}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (diag / f"{a}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # Set b is re-run on one of two pages only.
    (diag / f"{b}.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    lock = load_lock(DEFAULT_LOCK_PATH)

    def run(pair_sets: list[str]) -> list[str]:
        sec = g3._subset_compare(
            title="t",
            intro=[],
            pairs=[{"dataset": ds, "headline_dir": "head", "diagnostic_dir": "diag"} for ds in pair_sets],
            lock=lock,
            root=tmp_path,
            teds_jobs=1,
            notes=[],
            macro_sets=[a, b, c],
            macro_headline_dir="head",
        )
        return sec["rows"][-1]

    # A paired set whose re-run is incomplete must not be filled from the headline run.
    assert run([a, b])[-1] == "— (re-run incomplete)"
    # Sets with no pair at all (nothing to re-run) still use the headline run.
    assert "→" in run([a])[-1]


def test_strict_scoring_rejects_rows_from_another_model_or_setting(tmp_path: Path) -> None:
    cfg = {
        "competitor_key": "nuqta-4b",
        "variant": "recommended",
        "hf_commit_sha": "fc8aea83",
        "decoding_sha256": "d586",
        "runner_sha256": "b2b6",
    }
    good = {"id": "a:0", "ref": "نص", "hyp": "نص", **{k: cfg[k] for k in ("competitor_key", "variant")}}
    good |= {"model_commit_sha": "fc8aea83", "decoding_sha256": "d586", "runner_sha256": "b2b6"}
    p = tmp_path / "preds.jsonl"
    p.write_text(json.dumps(good) + "\n", encoding="utf-8")
    rows, _, _ = load_prediction_rows(p, strict=True, run_config=cfg)
    assert rows[0]["hyp"] == "نص"

    # Qari records its adapter revision instead of hf_commit_sha.
    qari_cfg = {k: v for k, v in cfg.items() if k != "hf_commit_sha"} | {"adapter_commit_sha": "fc8aea83"}
    assert load_prediction_rows(p, strict=True, run_config=qari_cfg)[0][0]["hyp"] == "نص"

    for key, other in (
        ("competitor_key", "nuqta-0.8b"),
        ("variant", "as-given"),
        ("model_commit_sha", "a82bd43a"),
        ("decoding_sha256", "0000"),
        ("runner_sha256", "ffff"),
    ):
        p.write_text(json.dumps(good | {key: other}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=f"{key} mismatch"):
            load_prediction_rows(p, strict=True, run_config=cfg)
        # Drafts scored with --allow-partial keep the old behaviour.
        load_prediction_rows(p, strict=False, run_config=cfg)


def test_strict_scoring_requires_each_runners_identity_fields(tmp_path: Path) -> None:
    rows = {
        "nuqta": {
            "competitor_key": "nuqta-4b",
            "variant": "recommended",
            "model_commit_sha": "fc8aea83",
            "decoding_sha256": "d586",
            "runner_sha256": "b2b6",
        },
        "qari": {
            "competitor_key": "qari-0.4.0",
            "variant": "native_cap_2.4mp",
            "model_commit_sha": "aa65b4a4",
            "base_commit_sha": "252d592b",
            "decoding_sha256": "00da",
            "runner_sha256": "8596",
        },
        "gemini": {
            "competitor_key": "gemini",
            "model_id": "gemini-3.8-flash",
            "decoding_sha256": "7c79",
            "runner_sha256": "01ce",
        },
        "tahweel": {
            "competitor_key": "tahweel",
            "tahweel_binary_sha256": "0c4c",
            "cli_config_sha256": "d503",
            "runner_sha256": "4647",
        },
    }
    p = tmp_path / "preds.jsonl"
    base = {"id": "a:0", "ref": "نص", "hyp": "نص", "width": 100, "height": 40, "prep_width": 100, "prep_height": 40}
    for family, ident in rows.items():
        cfg = {"provenance_kind": "fresh_run", "model_family": family, "competitor_key": ident["competitor_key"]}
        if "variant" in ident:
            cfg["variant"] = ident["variant"]
        p.write_text(json.dumps(base | ident) + "\n", encoding="utf-8")
        assert load_prediction_rows(p, strict=True, run_config=cfg)[0][0]["hyp"] == "نص"
        for key in ident:
            # A row written by another runner (e.g. a Tesseract file dropped into a Nuqta folder) lacks these.
            partial = {k: v for k, v in ident.items() if k != key}
            p.write_text(json.dumps(base | partial) + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match=f"lacks '{key}', which every '{family}' run records"):
                load_prediction_rows(p, strict=True, run_config=cfg)
            load_prediction_rows(p, strict=False, run_config=cfg)
            # Archival imports are checked against pinned file digests instead.
            load_prediction_rows(p, strict=True, run_config=cfg | {"provenance_kind": "verified_archival"})
        # The new identity fields must also agree with run_config.json when it records them.
        for key in ("base_commit_sha", "model_id", "tahweel_binary_sha256", "cli_config_sha256"):
            if key in ident:
                p.write_text(json.dumps(base | ident) + "\n", encoding="utf-8")
                with pytest.raises(ValueError, match=f"{key} mismatch"):
                    load_prediction_rows(p, strict=True, run_config=cfg | {key: "other"})


def test_strict_scoring_checks_tesseract_psm_and_image_size(tmp_path: Path) -> None:
    native = {
        "provenance_kind": "fresh_run",
        "model_family": "tesseract",
        "competitor_key": "tesseract-5",
        "force_mode": "psm6",
    }
    enlarged = native | {"enlarge_24mp": True}
    # A 612x792 PDF page render; the 2.4 MP page enlargement makes it 1361x1762.
    row = {"id": "a:0", "ref": "نص", "hyp": "نص", "route": "psm6", "psm": 6, "width": 612, "height": 792}
    p = tmp_path / "preds.jsonl"

    def load(rec: dict, cfg: dict) -> None:
        p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        load_prediction_rows(p, strict=True, run_config=cfg)

    load(row, native)  # rows from before prep_* was recorded
    load(row | {"prep_width": 612, "prep_height": 792}, native)  # later native rows record the original size
    load(row | {"prep_width": 1361, "prep_height": 1762}, enlarged)
    load({"id": "a:0", "ref": "نص", "hyp": "<<ERROR: bad image>>", "route": "error", "psm": None}, enlarged)

    with pytest.raises(ValueError, match="fed a 1361x1762 image from 612x792, but the run's 'native' image policy"):
        load(row | {"prep_width": 1361, "prep_height": 1762}, native)
    # Native outputs (e.g. from the timing run) dropped into the enlarged run's folder.
    with pytest.raises(ValueError, match="'enlarge' image policy gives 1361x1762"):
        load(row | {"prep_width": 612, "prep_height": 792}, enlarged)
    with pytest.raises(ValueError, match="lacks prep_width/prep_height, which every enlarged Tesseract run records"):
        load(row, enlarged)
    with pytest.raises(ValueError, match="psm=7 does not match route='psm6'"):
        load(row | {"psm": 7}, native)
    with pytest.raises(ValueError, match="lacks 'route'"):
        load({k: v for k, v in row.items() if k != "route"}, native)


def test_expected_prep_size_matches_the_runners_image_code() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "competitors"))
    try:
        from nuqta_upstream import preprocess as nuqta_prep
    finally:
        sys.path.pop(0)
    from PIL import Image

    sizes = [(612, 792), (100, 40), (2000, 1100), (449, 800), (1500, 1600), (1600, 1500), (3000, 4000), (5000, 300)]
    sizes += [(4000, 900), (1395, 1723), (1430, 2017), (40, 3000)]
    for w, h in sizes:
        im = Image.new("RGB", (w, h))
        assert expected_prep_size(w, h, "native") == (w, h)
        assert expected_prep_size(w, h, "cap") == nuqta_prep.plain(im).size, (w, h)
        assert expected_prep_size(w, h, "enlarge") == nuqta_prep.prepare(im, enlarge_pages=True).size, (w, h)


def test_strict_scoring_checks_model_family_and_image_policy(tmp_path: Path) -> None:
    qari = {
        "provenance_kind": "fresh_run",
        "model_family": "qari",
        "competitor_key": "qari-0.4.0",
        "variant": "native_cap_2.4mp",
    }
    ident = {
        "competitor_key": "qari-0.4.0",
        "variant": "native_cap_2.4mp",
        "model_commit_sha": "aa65b4a4",
        "base_commit_sha": "252d592b",
        "decoding_sha256": "00da",
        "runner_sha256": "8596",
    }
    row = {"id": "a:0", "ref": "نص", "hyp": "نص", "width": 612, "height": 792, **ident}
    native_row = row | {"prep_width": 612, "prep_height": 792}
    enlarged_row = row | {"prep_width": 1361, "prep_height": 1762}
    run = tmp_path / "run"
    run.mkdir()
    p = run / "preds.jsonl"

    def load(rec: dict, cfg: dict) -> None:
        p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        load_prediction_rows(p, strict=True, run_config=cfg)

    load(native_row, qari)
    # A failed image load feeds nothing.
    load(row | {"width": 0, "height": 0, "prep_width": 0, "prep_height": 0, "hyp": "", "error": "bad image"}, qari)
    # Outputs of the enlarged-page sensitivity run copied into the headline folder.
    with pytest.raises(ValueError, match="fed a 1361x1762 image from 612x792, but the run's 'cap' image policy"):
        load(enlarged_row, qari)
    with pytest.raises(ValueError, match="lacks prep_width/prep_height, which every 'qari' run records"):
        load(row, qari)

    # In the sensitivity run's own folder, its diag_meta.json sidecar records the override.
    (run / "diag_meta.json").write_text(json.dumps({"prep_override": "enlarge"}), encoding="utf-8")
    load(enlarged_row, qari)
    with pytest.raises(ValueError, match="'enlarge' image policy gives 1361x1762"):
        load(native_row, qari)
    (run / "diag_meta.json").write_text(json.dumps({"prep_override": "stretch"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown diag_meta.json prep_override 'stretch'"):
        load(native_row, qari)
    (run / "diag_meta.json").unlink()

    # Nuqta's recommended variant enlarges pages; as-given only caps them.
    nuqta = {"provenance_kind": "fresh_run", "model_family": "nuqta", "competitor_key": "nuqta-4b"}
    n_ident = {"competitor_key": "nuqta-4b", "model_commit_sha": "fc8aea83", "decoding_sha256": "d586"}
    n_row = {"id": "a:0", "ref": "نص", "hyp": "نص", "width": 612, "height": 792, "runner_sha256": "b2b6", **n_ident}
    load(
        n_row | {"variant": "recommended", "prep_width": 1361, "prep_height": 1762}, nuqta | {"variant": "recommended"}
    )
    load(n_row | {"variant": "as-given", "prep_width": 612, "prep_height": 792}, nuqta | {"variant": "as-given"})
    with pytest.raises(ValueError, match="unknown nuqta variant 'beam'"):
        load(n_row | {"variant": "beam", "prep_width": 612, "prep_height": 792}, nuqta | {"variant": "beam"})

    # A fresh run must say which runner made it, consistently with its competitor key.
    with pytest.raises(ValueError, match="a fresh_run must declare model_family"):
        load(native_row, {k: v for k, v in qari.items() if k != "model_family"})
    with pytest.raises(ValueError, match="model_family 'nuqta' does not match competitor_key 'qari-0.4.0'"):
        load(native_row, qari | {"model_family": "nuqta"})
    with pytest.raises(ValueError, match="unknown competitor_key 'qari-9'"):
        load(native_row, qari | {"competitor_key": "qari-9"})
    # Archival imports and drafts are not held to it.
    load(row, qari | {"provenance_kind": "verified_archival"})
    load(row, {k: v for k, v in qari.items() if k != "model_family"} | {"provenance_kind": "verified_archival"})
    p.write_text(json.dumps(enlarged_row) + "\n", encoding="utf-8")
    load_prediction_rows(p, strict=False, run_config=qari)


def _notes_scores() -> dict:
    printed = list(DATASET_GROUPS["kitab_printed"])
    oos = list(DATASET_GROUPS["kitab_oos"])

    def model(p5: dict[str, float], oos_cer: float, loops: dict[str, int] | None = None) -> dict:
        loops = loops or {}
        datasets = {d: {"cer": c, "samples": 100} for d, c in p5.items()}
        for d in oos:
            clip = oos_cer - 0.3 if d in loops else oos_cer
            datasets[d] = {
                "cer": oos_cer,
                "samples": 250,
                "tails": {"hit_max_tokens": loops.get(d, 0), "clipped_2x": {"cer": clip}},
            }
        return {
            "datasets": datasets,
            "kitab_summary": {
                "kitab_printed_5": {"cer_unrounded": sum(p5.values()) / 5, "cer_official_2dp": 0.03},
                "kitab_oos_8": {"cer_unrounded": oos_cer},
            },
        }

    def comp(diff: float, lo: float, hi: float, winner: str) -> dict:
        sig = winner != "tie"
        return {
            "diff_a_minus_b": diff,
            "ci95": [lo, hi],
            "p_value": 0.0001 if sig else 0.2,
            "ci_reliable": True,
            "significant": sig,
            "winner": winner,
        }

    return {
        "models": {
            "w": model(dict.fromkeys(printed, 0.02) | {"kitab_arabicocr": 0.01}, 0.40),
            "n4": model(dict.fromkeys(printed, 0.03), 0.30, {"kitab_historyar": 1, "kitab_khattparagraph": 1}),
            "n08": model(dict.fromkeys(printed, 0.03), 0.18),
        },
        "comparisons": {
            "w__vs__n4": {
                "kitab_macro": {
                    "kitab_printed_5": comp(-0.012, -0.02, -0.001, "A") | {"p_value": 0.0033},
                    "kitab_oos_8": comp(0.10, -0.03, 0.25, "tie"),
                }
            },
            "w__vs__n08": {"kitab_macro": {"kitab_oos_8": comp(0.22, 0.20, 0.24, "B")}},
        },
        "row_winners": {
            "headline_models": ["w", "n08", "n4"],
            "kitab_macro": {
                "kitab_printed_5": {"best": "w", "bold_winner": None, "holm_family_size": 21, "p_holm": 0.056}
            },
        },
    }


def test_verdict_notes_give_the_holm_result_and_who_leads_out_of_scope() -> None:
    names = {"w": "Waraqa v1 (CPU)", "n4": "Nuqta-4B (GPU)", "n08": "Nuqta-0.8B (GPU)"}
    scores = _notes_scores()
    notes = render_verdict_notes(scores, waraqa_key="w", nuqta4b_key="n4", display_names=names)
    printed_txt, oos_txt = notes.split("\n\n")
    assert "lowest KITAB Printed-5 error of all three systems" in printed_txt
    assert "(adjusted p = 0.056), so it is not bolded" in printed_txt
    assert "without ArabicOCR (100 items) the average is 2.00% vs 3.00%" in printed_txt
    assert oos_txt.startswith("Out of scope, Waraqa (40.00%) is clearly behind Nuqta-0.8B (18.00%; Δ = +22.00 pp")
    assert "two of its 2,000 outputs (one on KHATT-Para and one on HistoryAr) repeat until its token limit" in oos_txt
    assert oos_txt.endswith("its out-of-scope average is 22.50%.")

    # The wide interval is only put down to the token-limit outputs when clipping them lowers those sets.
    no_clip = _notes_scores()
    for d in ("kitab_historyar", "kitab_khattparagraph"):
        ds = no_clip["models"]["n4"]["datasets"][d]
        ds["tails"]["clipped_2x"]["cer"] = ds["cer"]
    no_clip_notes = render_verdict_notes(no_clip, waraqa_key="w", nuqta4b_key="n4", display_names=names)
    assert "interval is wide" not in no_clip_notes and "clearly behind Nuqta-0.8B" in no_clip_notes

    # Draft inputs without the comparisons render no notes; a result that no longer fits the text fails loudly.
    draft = {"models": scores["models"]}
    assert render_verdict_notes(draft, waraqa_key="w", nuqta4b_key="n4", display_names=names) == ""
    scores["row_winners"]["kitab_macro"]["kitab_printed_5"]["best"] = "n4"
    with pytest.raises(ValueError, match="lowest Printed-5 CER"):
        render_verdict_notes(scores, waraqa_key="w", nuqta4b_key="n4", display_names=names)


def test_verdict_notes_use_only_the_dev_ids_that_were_scored(tmp_path: Path) -> None:
    from eval.render_report import _load_dev_ids_summary

    dev = tmp_path / "dev_ids.json"
    dev.write_text(json.dumps({"kitab_hindawi": ["a:0"]}), encoding="utf-8")
    assert _load_dev_ids_summary({}, dev) is None
    assert _load_dev_ids_summary({"dev_ids_sha256": sha256_file(dev).upper()}, dev) == {"kitab_hindawi": ["a:0"]}
    with pytest.raises(ValueError, match="does not match the dev_ids_sha256 recorded in scores.json"):
        _load_dev_ids_summary({"dev_ids_sha256": "0" * 64}, dev)


def test_strict_scoring_requires_the_declared_dataset_files(tmp_path: Path) -> None:
    lock = {"datasets": {"kitab_arabicocr": {}, "kitab_hindawi": {}, "misraj_dococr": {}}}
    (tmp_path / "kitab_arabicocr.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "notes.jsonl").write_text("", encoding="utf-8")  # not a locked dataset: ignored

    check_declared_inventory(tmp_path, {"requested_datasets": ["kitab_arabicocr"]}, lock)
    check_declared_inventory(tmp_path, {"per_dataset_stats": {"kitab_arabicocr": {}}}, lock)
    check_declared_inventory(tmp_path, {"competitor_key": "x"}, lock)  # nothing declared: not checked
    check_declared_inventory(tmp_path, None, lock)

    with pytest.raises(ValueError, match=r"missing=\['kitab_hindawi'\]"):
        check_declared_inventory(tmp_path, {"requested_datasets": ["kitab_arabicocr", "kitab_hindawi"]}, lock)
    with pytest.raises(ValueError, match=r"undeclared=\['kitab_arabicocr'\]"):
        check_declared_inventory(tmp_path, {"per_dataset_stats": {"misraj_dococr": {}}}, lock)
