import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("rapidfuzz")

from eval.books import benchmark, samples  # noqa: E402
from eval.books.__main__ import main  # noqa: E402
from eval.books.metrics import measure  # noqa: E402


def _case(directory, name="sample", color=240, **changes):
    image = Image.new("L", (100, 60), color)
    image.save(directory / f"{name}.png")
    case = dict(
        id=name,
        work="work",
        edition="edition",
        split="check",
        quality="aligned",
        size=list(image.size),
        pixels=hashlib.sha256(image.tobytes()).hexdigest(),
        text="قال رجل",
    )
    return {**case, **changes}


def _write(directory, cases):
    (directory / "cases.json").write_text(json.dumps(cases))


def _line(text, box, role="body"):
    return SimpleNamespace(text=text, box=box, role=role)


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    _write(tmp_path, [_case(tmp_path)])
    lines = [_line("قال", (5, 10, 85, 20)), _line("رجل", (5, 35, 85, 45), "footnote")]

    def analyze(models, name, image):
        page = SimpleNamespace(
            name=name, lines=lines, order=range(len(lines)), rotation=0, width=image.width, height=image.height
        )
        return SimpleNamespace(page=page)

    monkeypatch.setattr(benchmark, "models_at", lambda directory: object())
    monkeypatch.setattr(benchmark, "analyze_page", analyze)
    return lines


def test_pair_distinguishes_order_role_and_label_changes(tmp_path, pipeline):
    pipeline.insert(0, _line("صفحة", (10, 5, 30, 10), "header"))
    original = benchmark.evaluate(tmp_path, None)
    assert original["pages"][0]["counts"]["strict_edits"] == 0
    pipeline.reverse()
    report = benchmark.evaluate(tmp_path, None, baseline=original)
    page = report["pages"][0]
    assert page["changed"] and page["delta"]["base_edits"] > 0
    assert page["delta"]["extra_words"] == page["delta"]["missing_words"] == 0
    assert report["groups"][0]["base_edits_worse"] == 1
    pipeline.reverse()
    pipeline[1].role = "heading"
    page = benchmark.evaluate(tmp_path, None, baseline=original)["pages"][0]
    assert page["changed"] and page["prior_roles"]["body"] == page["roles"]["heading"] == 1
    assert page["delta"]["base_edits"] == 0
    pipeline[1].text = "قَال"
    counts = benchmark.evaluate(tmp_path, None)["pages"][0]["counts"]
    assert counts["strict_edits"] == 1 and counts["base_edits"] == 0
    pipeline.clear()
    counts = benchmark.evaluate(tmp_path, None)["pages"][0]["counts"]
    assert counts["missing_words"] == 2 and counts["base_edits"] == counts["base_chars"]


def test_excerpt_counts_fragments_and_duplicate_rows():
    case = dict(quality="excerpt", band=[10, 20, 110, 80], lines=["باب", "قال", "رجل"])
    lines = [
        {"text": t, "center": [x, y], "width": w, "role": "body"}
        for t, x, y, w in [
            ("باب", 10, 20, 60),
            ("باب", 30, 25, 80),
            ("قال", 35, 45, 55),
            ("رجل", 35, 70, 80),
            ("خارج", 110, 35, 70),
            ("خارج", 50, 80, 80),
        ]
    ]
    counts = measure(case, lines, list(range(len(lines))))
    assert counts["extra_words"] == 1 and counts["missing_words"] == 0
    assert counts["base_edits"] == 4 and "strict_edits" not in counts
    assert counts["rows"] == 3
    assert counts["empty"] == counts["multiple"] == counts["single"] == counts["fragments"] == 1


@pytest.mark.parametrize("angle", [0, 90, 270])
def test_excerpts_follow_the_source_through_jitter_and_quarter_turns(tmp_path, pipeline, monkeypatch, angle):
    _write(tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 14, 90, 16], lines=["قال"])])

    def analyze(models, name, image):
        w, h = image.size
        pad = w - 100
        box = {
            0: (5 + pad, 10 + pad, 85 + pad, 20 + pad),
            90: (10 + pad, w - 85 - pad, 20 + pad, w - 5 - pad),
            270: (h - 20 - pad, 5 + pad, h - 10 - pad, 85 + pad),
        }[angle]
        width, height = (h, w) if angle else (w, h)
        page = SimpleNamespace(lines=[_line("قال", box)], order=[0], rotation=angle, width=width, height=height)
        return SimpleNamespace(page=page)

    monkeypatch.setattr(benchmark, "analyze_page", analyze)
    page = benchmark.evaluate(tmp_path, None, jitter=True)["pages"][0]
    assert set(page["jitter"]) == {"pad", "turn"}
    for view in [page, *page["jitter"].values()]:
        assert view["counts"]["base_edits"] == 0 and view["counts"]["single"] == 1
    assert page["lines"][0]["center"] == [45, 15]
    assert page["jitter"]["turn"]["lines"][0]["center"][1] == pytest.approx(14.9913, abs=0.0001)


def test_unscored_pages_are_stability_controls(tmp_path, pipeline):
    _write(tmp_path, [_case(tmp_path), _case(tmp_path, "control", 100, quality="unscored", text=None)])
    report = benchmark.evaluate(tmp_path, None)
    pipeline.clear()
    compared = benchmark.evaluate(tmp_path, None, baseline=report)
    assert len(compared["groups"]) == 2
    assert all(group["changed_pages"] == 1 for group in compared["groups"])
    page = compared["pages"][1]
    assert page["changed"] and page["delta"] == page["counts"] == {}


@pytest.mark.parametrize(
    "changes",
    [
        {"quality": "excerpt", "band": [0, 0, 101, 40], "lines": ["قال"]},
        {"quality": "excerpt", "band": [10, 2, 30, 40], "lines": []},
        {"quality": "unknown"},
        {"quality": "aligned", "exclude_numbers": True},
        {"id": "../sample"},
        {"quality": "excerpt", "band": [0, 0, 40, 50], "lines": ["قال"], "exclude_numbers": "no"},
        {"split": "invalid"},
        {"pixels": "invalid"},
        {"size": [60, 100]},
        {"text": "..."},
    ],
)
def test_invalid_sample_rejected(tmp_path, changes):
    _write(tmp_path, [_case(tmp_path, **changes)])
    with pytest.raises(ValueError):
        list(samples.samples(tmp_path))


def test_require_unique_pages_and_work_separation(tmp_path):
    first = _case(tmp_path)
    for second in [first, _case(tmp_path, "copy"), _case(tmp_path, "dev", 90, split="dev", edition="alternate")]:
        _write(tmp_path, [first, second])
        with pytest.raises(ValueError):
            list(samples.samples(tmp_path))
    (tmp_path / "sample.png").unlink()
    _write(tmp_path, [first])
    with pytest.raises(FileNotFoundError):
        list(samples.samples(tmp_path))


@pytest.mark.parametrize(
    "part",
    [
        "settings",
        "model",
        "extra",
        "duplicate",
        "missing",
        "id",
        "case",
        "environment",
        "lines",
        "jitter",
        "pixels",
    ],
)
def test_reject_mixed_and_partial_baselines(tmp_path, pipeline, part):
    baseline = json.loads(json.dumps(benchmark.evaluate(tmp_path, None, jitter=True)))
    pages = baseline["pages"]
    page = pages[0]
    if part == "settings":
        baseline["settings"]["protocol"] = "old"
    elif part == "model":
        baseline["settings"]["models"]["reader"] = "stale"
    elif part == "extra":
        pages.append({"id": "absent"})
    elif part == "duplicate":
        pages.append(page)
    elif part == "missing":
        pages.clear()
    elif part == "id":
        page["id"] = "other"
    elif part == "case":
        _write(tmp_path, [_case(tmp_path, text="تغير")])
    elif part == "pixels":
        page["jitter"]["pad"]["pixels"] = page["pixels"]
    elif part == "environment":
        del baseline["environment"]
    else:
        page[part] = None
    del baseline["report_sha256"]
    baseline["report_sha256"] = samples.digest(baseline)
    with pytest.raises(ValueError):
        benchmark.evaluate(tmp_path, None, baseline=baseline, jitter=True)


def test_local_prepare_recovers_from_invalid_source(tmp_path, monkeypatch):
    raw = tmp_path / "source.jp2"
    Image.new("RGB", (50, 60), "green").save(raw, format="PNG")
    catalog = tmp_path / "catalog.json"
    spec = dict(
        id="source",
        work="book",
        edition="scan",
        split="check",
        band=[1, 3, 35, 48],
        lines=["قال"],
        url="https://example.org/page",
        sha256="bad",
    )
    catalog.write_text(json.dumps([spec]))
    monkeypatch.setattr(samples, "SOURCES", catalog)
    dest = tmp_path / "eval"
    with pytest.raises(ValueError, match="checksum"):
        samples.prepare(tmp_path, dest)
    assert not dest.exists()
    spec.update(
        transcribed_by="test",
        human_verified=False,
        size=[50, 60],
        pixels=hashlib.sha256(Image.new("RGB", (50, 60), "green").convert("L").tobytes()).hexdigest(),
    )
    spec["sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
    catalog.write_text(json.dumps([spec]))
    samples.prepare(tmp_path, dest)
    [(case, image)] = list(samples.samples(dest))
    assert case["lines"] == ["قال"] and image.mode == "L"
    assert not case["exclude_numbers"]
    with pytest.raises(FileExistsError):
        samples.prepare(tmp_path, dest)


def test_cli_replays_jitter_without_overwriting_an_old_run(tmp_path, pipeline, monkeypatch, capsys):
    path = tmp_path / "one.json"
    args = ["books", "score", str(tmp_path), "--models", str(tmp_path), "--jitter", "--out"]
    monkeypatch.setattr(sys, "argv", [*args, str(path)])
    main()
    with pytest.raises(SystemExit):
        main()
    pipeline.pop()
    out = tmp_path / "two.json"
    monkeypatch.setattr(sys, "argv", [*args, str(out), "--against", str(path)])
    main()
    report = json.loads(out.read_text())
    stdout = capsys.readouterr().out
    assert "Baseline OCR source " + report["baseline_revision"]["source_sha256"] in stdout
    assert "Current OCR source " + report["revision"]["source_sha256"] in stdout
    page = report["pages"][0]
    assert page["delta"]["missing_words"] == page["jitter"]["pad"]["delta"]["missing_words"] == 1


def test_line_options_apply_to_every_view_and_are_recorded_on_both_sides(tmp_path, pipeline, monkeypatch):
    before = benchmark.evaluate(tmp_path, None, jitter=True)
    assert before["line_options"] == [] and before["baseline_line_options"] is None
    prior = tmp_path / "before.json"
    prior.write_text(json.dumps(before))
    out = tmp_path / "after.json"
    analyze = benchmark.analyze_page
    calls = []

    def observe(*args, options):
        calls.append(vars(options))
        return analyze(*args)

    monkeypatch.setattr(benchmark.book, "PageOptions", SimpleNamespace, raising=False)
    monkeypatch.setattr(benchmark, "analyze_page", observe)
    args = ["books", "score", str(tmp_path), "--jitter", "--models", str(tmp_path), "--against", str(prior)]
    monkeypatch.setattr(sys, "argv", [*args, "--recover-lines", "--dense-lines", "--out", str(out)])
    main()
    after = json.loads(out.read_text())
    assert calls == [{"dense_lines": True, "recover_lines": True}] * 3
    assert after["line_options"] == ["dense_lines", "recover_lines"]
    assert after["baseline_line_options"] == []
    assert after["settings"] == before["settings"]
    repeat = benchmark.evaluate(tmp_path, None, jitter=True, line_options=["deskew_lines"], baseline=after)
    assert calls[3:] == [{"deskew_lines": True}] * 3
    assert repeat["baseline_line_options"] == after["line_options"]


def test_old_checkouts_still_run_by_default_and_never_silently_ignore_options(tmp_path, pipeline, monkeypatch):
    monkeypatch.delattr(benchmark.book, "PageOptions", raising=False)
    before = benchmark.evaluate(tmp_path, None)
    before.pop("line_options")
    before.pop("baseline_line_options")
    before.pop("report_sha256")
    before["report_sha256"] = samples.digest(before)
    assert benchmark.evaluate(tmp_path, None, baseline=before)["baseline_line_options"] == []
    monkeypatch.setattr(benchmark, "models_at", lambda *_: pytest.fail("model loading"))
    with pytest.raises(ValueError, match="does not support"):
        benchmark.evaluate(tmp_path, None, line_options=["recover_lines"])
    monkeypatch.setattr(benchmark.book, "PageOptions", lambda dense_lines=False: None, raising=False)
    with pytest.raises(ValueError, match="does not support"):
        benchmark.evaluate(tmp_path, None, line_options=["deskew_lines"])
    with pytest.raises(ValueError, match="Unknown"):
        benchmark.evaluate(tmp_path, None, line_options=["max_image_side"])


def test_preparation_selects_complete_rows_across_parquet_batches(tmp_path, monkeypatch):
    import io

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    file = tmp_path / "source.parquet"
    pixels = []
    spec = []
    for i in range(34):
        image = Image.new("L", (10, 15), i)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        pixels.append(dict(bytes=buf.getvalue()))
        if i in (1, 33):
            spec.append(
                dict(
                    index=i,
                    quality="aligned" if i == 1 else "unscored",
                    pixels=hashlib.sha256(image.tobytes()).hexdigest(),
                    size=list(image.size),
                )
            )
    spec[0]["text_sha256"] = hashlib.sha256("باب الحديث * فصل الشرح".encode()).hexdigest()
    pq.write_table(
        pa.table(
            dict(image=pixels, body=["<p>باب&nbsp;الحديث *</p><p>فصل</p><p>* * *</p>"] * 34, footnotes=["الشرح"] * 34)
        ),
        file,
    )
    item = dict(
        id="source",
        work="work",
        edition="first",
        split="dev",
        url="local",
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        rows=spec,
    )
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([item]))
    monkeypatch.setattr(samples, "SOURCES", catalog)
    samples.prepare(tmp_path, tmp_path / "data")
    [(first, _), (last, _)] = list(samples.samples(tmp_path / "data"))
    assert first["text"] == "باب الحديث * فصل الشرح"
    assert last["id"] == "source-33" and "text" not in last
    correct = spec[0]["text_sha256"]
    spec[0]["text_sha256"] = "0" * 64
    catalog.write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="prepared text"):
        samples.prepare(tmp_path, tmp_path / "bad")
    spec[0]["text_sha256"] = correct
    spec[1]["pixels"] = "0" * 64
    catalog.write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="pixels"):
        samples.prepare(tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_omitted_detections_affect_stability_and_excerpt_metrics(tmp_path, pipeline, monkeypatch):
    def analyze(models, name, image):
        page = SimpleNamespace(name=name, lines=pipeline, order=[0], rotation=0, width=100, height=60)
        return SimpleNamespace(page=page)

    monkeypatch.setattr(benchmark, "analyze_page", analyze)
    pipeline[1].role = "other"
    _write(
        tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 0, 100, 60], lines=["قال", "رجل"], exclude_numbers=True)]
    )
    pipeline[1].text = "رجل (١٢)"
    first = benchmark.evaluate(tmp_path, None)
    page = first["pages"][0]
    assert page["roles"]["other"] == 1
    assert page["counts"]["detection_edits"] == 0
    assert page["counts"]["base_edits"] == 4 and page["counts"]["missing_words"] == 1
    pipeline[1].text = "نص"
    after = benchmark.evaluate(tmp_path, None, baseline=first)["pages"][0]
    assert after["changed"] and after["delta"]["detection_edits"] > 0
    assert after["delta"]["base_edits"] == 0


def test_unknown_oriented_frame_is_rejected(tmp_path, pipeline, monkeypatch):
    def analyze(models, name, image):
        return SimpleNamespace(page=SimpleNamespace(name=name, rotation=90, width=100, height=60))

    monkeypatch.setattr(benchmark, "analyze_page", analyze)
    with pytest.raises(ValueError, match="frame"):
        benchmark.evaluate(tmp_path, None)


def test_view_instability_and_changes_of_runtime_are_visible(tmp_path, pipeline, monkeypatch):
    first = benchmark.evaluate(tmp_path, None, jitter=True)
    monkeypatch.setattr(benchmark.onnxruntime, "__version__", "different")
    original = benchmark.analyze_page

    def noisy(models, name, image):
        result = original(models, name, image)
        if image.width > 100:
            result.page.order = [0]
        return result

    monkeypatch.setattr(benchmark, "analyze_page", noisy)
    with pytest.warns(UserWarning, match="runtime"):
        paired = benchmark.evaluate(tmp_path, None, jitter=True, baseline=first)
    assert paired["baseline_environment"] == first["environment"] != paired["environment"]
    summary = paired["groups"][0]
    assert summary["base_edits_delta"] == 0
    assert summary["base_edits_spread"] == summary["jitter"]["pad"]["base_edits_delta"] == 4
    assert not summary["base_edits_consistent"]


def test_analyzer_mutations_cannot_change_the_source_or_later_views(tmp_path, pipeline, monkeypatch):
    original = benchmark.analyze_page
    baseline = benchmark.evaluate(tmp_path, None, jitter=True)

    def destructive(models, name, image):
        image.paste(0, (0, 0, image.width, image.height))
        return original(models, name, image)

    monkeypatch.setattr(benchmark, "analyze_page", destructive)
    repeat = benchmark.evaluate(tmp_path, None, jitter=True, baseline=baseline)
    before, after = baseline["pages"][0], repeat["pages"][0]
    assert before["pixels"] == after["pixels"]
    assert [v["pixels"] for v in before["jitter"].values()] == [v["pixels"] for v in after["jitter"].values()]
    benchmark.evaluate(tmp_path, None, jitter=True, baseline=repeat)


def test_opposite_jitter_effects_remain_visible(tmp_path, pipeline, monkeypatch):
    _write(tmp_path, [_case(tmp_path), _case(tmp_path, "second", 129)])
    original = benchmark.analyze_page

    def noisy(models, name, image):
        result = original(models, name, image)
        if (name == "second") == (image.width > 100):
            result.page.order = [0]
        return result

    monkeypatch.setattr(benchmark, "analyze_page", noisy)
    (group,) = benchmark.evaluate(tmp_path, None, jitter=True)["groups"]
    assert group["base_edits_spread"] == 0
    assert group["base_edits_page_spread_sum"] == 8


def test_different_reader_overrides_cannot_be_paired(tmp_path, pipeline, monkeypatch):
    monkeypatch.delenv("WARAQA_FAINT", raising=False)
    baseline = benchmark.evaluate(tmp_path, None)
    monkeypatch.setenv("WARAQA_FAINT", str(benchmark.ocr.FAINT))
    with pytest.raises(ValueError, match="settings"):
        benchmark.evaluate(tmp_path, None, baseline=baseline)


def test_omitting_a_final_body_line_hurts_reading_but_not_detection(tmp_path, pipeline):
    _write(tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 0, 100, 60], lines=["قال", "رجل"])])
    before = benchmark.evaluate(tmp_path, None)
    pipeline[-1].role = "other"
    pair = benchmark.evaluate(tmp_path, None, baseline=before)
    delta = pair["pages"][0]["delta"]
    assert delta["base_edits"] == 4 and delta["detection_edits"] == 0
    assert pair["baseline_revision"] == before["revision"]


def test_isolated_marks_do_not_leave_whitespace_in_unvocalized_scores(tmp_path, pipeline):
    pipeline.insert(1, _line("َ", (5, 22, 15, 27)))
    counts = benchmark.evaluate(tmp_path, None)["pages"][0]["counts"]
    assert counts["strict_edits"] > 0 and counts["unvocalized_edits"] == 0


def test_new_normalization_rescores_the_prior_reading(tmp_path, pipeline, monkeypatch):
    from eval.books import metrics

    pipeline[1].text = "الرجل"
    baseline = benchmark.evaluate(tmp_path, None)
    old_counts = baseline["pages"][0]["counts"]
    assert old_counts["unvocalized_edits"] == old_counts["base_edits"] == 2
    fold = metrics.base_text
    monkeypatch.setattr(metrics, "base_text", lambda s: fold(s).replace("ال", ""))
    repeat = benchmark.evaluate(tmp_path, None, baseline=baseline)
    page = repeat["pages"][0]
    assert repeat["baseline_rescored"] and not page["changed"]
    assert page["counts"]["base_edits"] == page["delta"]["base_edits"] == 0
    assert baseline["pages"][0]["counts"]["base_edits"] == 2


def test_missing_output_parent_fails_before_inference(tmp_path, monkeypatch):
    import eval.books.__main__ as command

    monkeypatch.setattr(command, "evaluate", lambda *a, **kw: pytest.fail("ran inference"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["books", "score", str(tmp_path), "--models", str(tmp_path), "--out", str(tmp_path / "missing" / "out.json")],
    )
    with pytest.raises(SystemExit):
        main()


def test_public_catalog_has_unique_inputs_and_separate_work_splits():
    items = json.loads(samples.SOURCES.read_text(encoding="utf-8"))
    seen = set()
    splits = {}
    for item in items:
        assert splits.setdefault(item["work"], item["split"]) == item["split"]
        for spec in item.get("rows", [item]):
            assert spec["pixels"] not in seen
            seen.add(spec["pixels"])
        if "band" in item:
            samples._check_label(dict(item, quality="excerpt"))
    assert splits["al_ghayah"] == "check"


def test_rescore_reprojects_raw_boxes_across_excerpt_boundary(tmp_path, pipeline, monkeypatch):
    _write(tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 15, 95, 30], lines=["قال"])])
    original = benchmark._project

    def shifted(*args):
        for line in original(*args):
            line["center"][1] -= 0.5
            yield line

    with monkeypatch.context() as old:
        old.setattr(benchmark, "_project", shifted)
        before = benchmark.evaluate(tmp_path, None, jitter=True)
    assert before["pages"][0]["counts"]["base_edits"] == 3
    paired = benchmark.evaluate(tmp_path, None, baseline=before, jitter=True)
    page = paired["pages"][0]
    assert page["counts"]["base_edits"] == 0
    for view in (page, *page["jitter"].values()):
        assert not view["changed"] and not any(view["delta"].values())
    assert paired["groups"][0]["base_edits_consistent"]


def test_splicing_valid_pages_from_another_revision_fails_before_inference(tmp_path, pipeline, monkeypatch):
    _write(tmp_path, [_case(tmp_path), _case(tmp_path, "other", 10)])
    before = benchmark.evaluate(tmp_path, None)
    revision = dict(before["revision"], source_sha256="a" * 64)
    monkeypatch.setattr(benchmark, "_revision", lambda: revision)
    pipeline.clear()
    after = benchmark.evaluate(tmp_path, None)
    before["pages"][0] = after["pages"][0]
    monkeypatch.setattr(benchmark, "models_at", lambda *args: pytest.fail("loaded models"))
    with pytest.raises(ValueError, match="checksum"):
        benchmark.evaluate(tmp_path, None, baseline=before)


def test_reader_settings_include_effective_values_and_detect_stale_requests(tmp_path, pipeline, monkeypatch):
    value = benchmark.ocr.FAINT
    original = benchmark.evaluate(tmp_path, None)
    assert original["environment"]["reader"]["FAINT"] == value
    monkeypatch.setenv("WARAQA_FAINT", str(value + 0.1))
    with pytest.raises(ValueError, match="changed after import"):
        benchmark.evaluate(tmp_path, None)


def test_default_excerpt_counts_numbers_and_respects_order_in_both_scores(tmp_path, pipeline, monkeypatch):
    pipeline[1].text = "رجل ١"
    _write(tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 0, 100, 60], lines=["رجل ٢", "قال"])])
    forward = benchmark.evaluate(tmp_path, None)
    original = benchmark.analyze_page

    def reversed_order(*args):
        result = original(*args)
        result.page.order = [1, 0]
        return result

    monkeypatch.setattr(benchmark, "analyze_page", reversed_order)
    reversed_page = benchmark.evaluate(tmp_path, None, baseline=forward)["pages"][0]
    for key in ("base_edits", "detection_edits"):
        assert reversed_page["counts"][key] == 1 and reversed_page["delta"][key] < 0


@pytest.mark.parametrize("during_inference", [False, True])
def test_changed_jitter_pixels_stop_replay_before_reading_the_view(tmp_path, pipeline, monkeypatch, during_inference):
    first = benchmark.evaluate(tmp_path, None, jitter=True)
    views = benchmark._views
    analyze = benchmark.analyze_page
    calls = []

    def record(models, name, image):
        calls.append(image.size)
        return analyze(models, name, image)

    def different_turn(*args):
        for key, view, undo in views(*args):
            if key == "turn" and (calls or not during_inference):
                view.putpixel((0, 0), 0)
            yield key, view, undo

    monkeypatch.setattr(benchmark, "_views", different_turn)
    monkeypatch.setattr(benchmark, "analyze_page", record)
    if not during_inference:
        monkeypatch.setattr(benchmark, "models_at", lambda *args: pytest.fail("loaded models"))
    with pytest.raises(ValueError, match=r"pixels differ.*turn"):
        benchmark.evaluate(tmp_path, None, jitter=True, baseline=first)
    assert len(calls) == (2 if during_inference else 0)


@pytest.mark.parametrize("missing", ["reader", "lines", "couplets", "english", "layout", "tables"])
def test_scoring_requires_every_pinned_model(tmp_path, monkeypatch, missing):
    from eval.tables import resources

    def load(paths, threads):
        assert paths.reader == str(tmp_path / "models" / "v1.onnx")
        assert paths.english == str(tmp_path / "book" / "english.onnx")
        return SimpleNamespace(**{key: object() for key in resources.DIGESTS if key != missing})

    monkeypatch.setattr(resources, "load_models_from_paths", load)
    monkeypatch.setattr(resources, "checked", lambda path, digest: str(path))
    with pytest.raises(RuntimeError, match=missing):
        resources.models_at(tmp_path)


def test_grayscale_input_check_is_independent_of_the_candidate(monkeypatch, tmp_path):
    from waraqa import ocr

    case = _case(tmp_path)
    _write(tmp_path, [case])
    monkeypatch.setattr(ocr, "to_luma_image", lambda image: pytest.fail("ran candidate preprocessing"))
    (sample,) = samples.samples(tmp_path)
    assert sample[1].getpixel((0, 0)) == 240
    sample[1].convert("RGB").save(tmp_path / "sample.png")
    with pytest.raises(ValueError, match="grayscale"):
        list(samples.samples(tmp_path))


def test_reader_refactor_and_unused_crop_setting_do_not_prevent_pairing(tmp_path, pipeline, monkeypatch):
    before = benchmark.evaluate(tmp_path, None)
    monkeypatch.delattr(benchmark.ocr, "THIN", raising=False)
    monkeypatch.setenv("WARAQA_GROW", "0.30")
    repeat = benchmark.evaluate(tmp_path, None, baseline=before)
    assert repeat["environment"] == before["environment"]
    monkeypatch.delattr(benchmark.ocr, "FLATTEN")
    with pytest.warns(UserWarning, match="reader settings"):
        changed = benchmark.evaluate(tmp_path, None, baseline=before)
    assert changed["environment"]["reader"]["FLATTEN"] is None


def test_candidate_folding_cannot_conceal_a_changed_arabic_letter(tmp_path, pipeline, monkeypatch):
    from waraqa import alphabet

    _write(tmp_path, [_case(tmp_path, quality="excerpt", band=[0, 0, 100, 60], lines=["حدثنا", "رجل"])])
    pipeline[0].text = "حدثنا"
    before = benchmark.evaluate(tmp_path, None)
    pipeline[0].text = "حدتنا"
    monkeypatch.setitem(alphabet.BASE_FOLD, ord("ث"), "ت")
    page = benchmark.evaluate(tmp_path, None, baseline=before)["pages"][0]
    assert page["delta"]["base_edits"] == page["delta"]["detection_edits"] == 1


def test_fixed_base_conventions():
    from eval.books.metrics import base_text

    assert base_text("وَٱلْـكِتَاب، يیئکةۀأإآٱؤ ۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩") == "والكتاب ىىىكههااااو 01234567890123456789"


def test_equal_grayscale_bytes_produce_identical_ocr_inputs_despite_png_transparency(tmp_path, pipeline, monkeypatch):
    from waraqa.ocr import flatten_alpha

    analyze = benchmark.analyze_page
    inputs = []

    def record(models, name, image):
        inputs.append(flatten_alpha(image))
        return analyze(models, name, image)

    monkeypatch.setattr(benchmark, "analyze_page", record)
    baseline = benchmark.evaluate(tmp_path, None, jitter=True)
    Image.new("L", (100, 60), 240).save(tmp_path / "sample.png", transparency=240)
    benchmark.evaluate(tmp_path, None, jitter=True, baseline=baseline)
    assert inputs[0].getextrema() == (240, 240)
    assert inputs[:3] == inputs[3:]
