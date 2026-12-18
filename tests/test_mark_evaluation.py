"""Small offline controls for shaped ink and detection scoring."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from eval.marks.metrics import annotation_coverage, coverage, ink_stats, mostly_marks, reading_type

pytest.importorskip("uharfbuzz")
pytest.importorskip("freetype")
pytest.importorskip("rapidfuzz")

from eval.marks import __main__ as cli  # noqa: E402
from eval.marks import benchmark, render  # noqa: E402
from waraqa.book.analyze import Models  # noqa: E402
from waraqa.book.text_lines import DBSettings  # noqa: E402
from waraqa.ocr import Recognition  # noqa: E402


@pytest.fixture
def font():
    for name in ("Amiri-Regular.ttf", "Amiri-Regular.otf", "NotoNaskhArabic-Regular.ttf"):
        path = next(Path("/usr/share/fonts").rglob(name), None)
        if path:
            return path
    pytest.skip("Rendering checks require Amiri or Noto Naskh Arabic")


@pytest.mark.parametrize("px,pitch", benchmark.SIZES["annotated"])
def test_twins_keep_identical_annotation_ink_and_independent_row_references(font, px, pitch):
    full, twin = render.render(font, "annotated", px, pitch)
    assert len(full.rows) == len(twin.rows) == len(full.signs) == 14
    assert {s.text for s in full.signs} == set(render.SIGNS)
    assert np.array_equal(full.notes, twin.notes) and full.notes.any()
    for layer in (full.base, full.marks, twin.base):
        assert not layer[full.notes != 0].any()
    for sign in full.signs:
        assert sign.pixels.any()
    assert np.array_equal(twin.image(), 255 - np.maximum(twin.base, twin.notes))
    assert full.marks.any() and not twin.marks.any()
    assert not np.array_equal(full.image(), twin.image())
    for row, plain in zip(full.rows, twin.rows, strict=True):
        assert plain.text == "".join(c for c in row.text if c not in render.MARKS)
        assert row.pixels.any() and plain.pixels.any()


def test_same_shaping_pass_keeps_dots_and_hamza_with_the_letters(font):
    face = render.Face(font, 56)

    def draw(text):
        base = np.zeros((200, 560), np.uint8)
        marks = np.zeros_like(base)
        face.paint(text, 500, 120, base, marks)
        return base, marks

    base, marks = draw("أنت بئر تحت شيء")
    assert base.any() and not marks.any()
    full, marks = draw("أَنْتَ بِئْرٌ تَحْتَ شَيْءٍ")
    assert full.any() and marks.any()
    assert np.count_nonzero(full) > np.count_nonzero(marks)
    with pytest.raises(ValueError, match="render"):
        draw(chr(0x10FFFF))
    with pytest.raises(ValueError, match="Clipped"):
        face.paint("ب", 2, 2, base, marks)


@pytest.mark.parametrize("text,advance", [("َ", 64), ("ا", 0), ("َا", 0)])
def test_a_glyph_must_have_zero_advance_and_a_mark_only_cluster(font, monkeypatch, text, advance):
    face = render.Face(font, 48)
    glyph = SimpleNamespace(codepoint=1, cluster=0)
    pos = SimpleNamespace(x_offset=0, y_offset=0, x_advance=advance)
    monkeypatch.setattr(face, "shape", lambda text: [(glyph, pos)])
    monkeypatch.setattr(face, "glyph", lambda gid: (0, 1, np.array([[255]], np.uint8)))
    base = np.zeros((4, 4), np.uint8)
    marks = np.zeros_like(base)
    face.paint(text, 3, 2, base, marks)
    assert base.any() and not marks.any()


def test_vowels_affect_row_clearance_but_do_not_count_toward_body_coverage():
    def paint(text, right, baseline, base, marks):
        base[baseline, 2:6] = 255
        marks[baseline - 3, 3] = marks[baseline + 2, 5] = 255

    face = SimpleNamespace(paint=paint)
    base = np.zeros((40, 40), np.uint8)
    marks = np.zeros_like(base)
    rows = [render._row(face, "عَ", 16, y, 4, base, marks) for y in (10, 20)]
    models, _ = _models([], [], [])
    result = benchmark.evaluate(models, render.Print(base, marks, np.zeros_like(base), rows, []))
    assert result["row_gaps"] == [4]
    assert [row["ink"] for row in result["rows"]["rows"]] == [4, 4]


def test_book_pages_vary_pitch_and_size_independently(font):
    sizes, pitches = map(set, zip(*benchmark.SIZES["book"], strict=True))
    assert len(sizes) > 1 and len(pitches) > 1
    assert set(benchmark.SIZES["book"]) == {(px, pitch) for px in sizes for pitch in pitches}
    gaps = []
    for pitch in sorted(pitches):
        full, _ = render.render(font, "book", min(sizes), pitch)
        models, _ = _models([], [], [])
        result = benchmark.evaluate(models, full)
        assert len(result["row_gaps"]) == len(full.rows) - 1
        gaps.append(min(result["row_gaps"]))
    assert gaps[0] < gaps[-1]


@pytest.mark.parametrize(("overlap", "merged"), [(1, 0), (2, 2)])
def test_incidental_ink_below_ten_percent_does_not_merge_rows(overlap, merged):
    rows = [render.Mask("سطر", y, np.ones((20, 5), bool)) for y in (0, 20)]
    assert coverage(rows, [(0, 0, 5, 20 + overlap)])["counts"]["merged"] == merged


def test_merged_rows_are_not_intact_even_when_completely_covered():
    masks = [render.Mask(str(i), i * 10, np.ones((5, 20), bool)) for i in range(2)]
    result = coverage(masks, [(0, 0, 20, 16)])
    assert result["counts"]["merged"] == 2
    assert result["counts"]["intact"] == 0
    assert [r["best"] for r in result["rows"]] == [100, 100]


@pytest.mark.parametrize(
    "spans,status,union,best",
    [
        ([], "missed", 0, 0),
        ([(0, 1)], "missed", 1, 1),
        ([(0, 3)], "partial", 3, 3),
        ([(1, 13), (8, 17)], "partial", 16, 12),
        ([(1, 12), (8, 19)], "split", 18, 11),
        ([(0, 18)], "single", 18, 18),
        ([(0, 20), (1, 19)], "duplicate", 20, 20),
    ],
)
def test_row_uses_the_union_of_ink_and_the_best_single_box(spans, status, union, best):
    mask = np.zeros((3, 25), bool)
    mask[1, :20] = True
    boxes = [(x, 7, r, 9) for x, r in spans] + [(0, 6, 20, 8), (20, 8, 25, 9)]
    result = coverage([render.Mask("سطر", 7, mask)], boxes)
    row = result["rows"][0]
    assert (row["status"], row["covered"], row["best"]) == (status, union, best)
    assert result["counts"]["intact"] == int(status == "single")


@pytest.mark.parametrize(
    "text,kind",
    [
        ("", "empty"),
        ("  ٣ أ", "digit"),
        ("٢َ", "digit"),
        ("حَ", "letter"),
        ("َ  ّ", "mark"),
        ("؛ !", "punctuation"),
        ("۞", "other"),
        ("ـ", "other"),
    ],
)
def test_confusion_categories_preserve_marks_and_mixed_digits(text, kind):
    assert reading_type(text) == kind


@pytest.mark.parametrize(
    "base,mark,note,kind",
    [
        (0, 0, 0, "empty"),
        (0, 10, 0, "faint"),
        (1, 245, 0, "base"),
        (0, 245, 1, "mixed"),
        (0, 1, 245, "mixed"),
        (0, 0, 245, "annotation"),
        (0, 128, 0, "mark"),
    ],
)
def test_even_faint_residual_ink_disqualifies_a_mark(base, mark, note, kind):
    layers = [np.array([[value]], np.uint8) for value in (base, mark, note)]
    actual, counts = ink_stats(render.Print(*layers, [], []), (0, 0, 1, 1))
    assert actual == kind
    assert counts == {"base": int(base >= 128), "marks": int(mark >= 128), "notes": int(note >= 128)}


def _sample():
    base = np.zeros((200, 240), np.uint8)
    marks = np.zeros_like(base)
    base[83:94, 40:200] = 255
    marks[64:66, 80:86] = 255
    sample = render.Print(base, marks, np.zeros_like(base), [render.Mask("كلمة", 80, base[80:100] > 0)], [])
    return sample


def _models(boxes, first, second):
    calls = []

    def recognize(images, *, crop, split):
        assert not crop and not split
        calls.append(images)
        return [Recognition(t, t[::-1], 0.9) for t in (first if len(calls) == 1 else second)]

    models = Models(
        reader=SimpleNamespace(recognize=recognize, alphabet="ح١"),
        lines=SimpleNamespace(settings=DBSettings(), detect=lambda im: boxes),
        layout=SimpleNamespace(detect=lambda im: []),
        couplets=SimpleNamespace(pairs=lambda *a: []),
    )
    return models, calls


def test_crop_with_a_letter_near_a_mark_box_is_never_omitted():
    sample = _sample()
    sample.base[65, 78] = 1
    models, calls = _models([(80, 60, 90, 70)], ["١"], [])
    result = benchmark.evaluate(models, sample)
    assert result["box_ink"] == {"mark": 1} and result["source_ink"] == {"base": 1}
    assert not result["confirmed"] and not result["oracle"]
    assert len(calls) == 1


def test_mark_dominated_detection_with_base_ink_is_available_for_inspection(tmp_path):
    sample = _sample()
    sample.base[67, 80:83] = 255
    models, calls = _models([(80, 60, 90, 70)], ["س"], [])
    result = benchmark.evaluate(models, sample, tmp_path)
    (detection,) = result["detections"]
    assert detection["box_pixels"] == detection["source_pixels"] == {"base": 3, "marks": 12, "notes": 0}
    assert result["mostly_marks"] == result["mostly_marks_in_crop"] == 1
    assert result["confirmed"] == 0 and len(calls) == 1
    assert (tmp_path / "0-base-base.png").exists()
    assert mostly_marks({"base": 3, "marks": 7, "notes": 0})
    assert not mostly_marks({"base": 3, "marks": 7, "notes": 1})
    assert not mostly_marks({"base": 0, "marks": 0, "notes": 0})


def test_sign_outside_both_reader_alphabets_still_counts_for_detection():
    sample = _sample()
    boxes = []
    for i, sign in enumerate(["ح", "ۖ"]):
        x = 100 + i * 60
        sample.notes[60:65, x : x + 5] = 255
        mask = np.zeros_like(sample.notes[60:65], dtype=bool)
        mask[:, x : x + 5] = True
        sample.signs.append(render.Mask(sign, 60, mask))
        boxes.append((x, 60, x + 5, 65))
    models, _ = _models(boxes, ["ح", "ح"], [])
    result = benchmark.evaluate(models, sample)
    assert [s["in_alphabet"] for s in result["annotations"]["rows"]] == [True, False]
    record = dict(
        font="test.ttf",
        kind="annotated",
        settings={"box_threshold": 0.6},
        pitch=2.8,
        vocalized=result,
        plain=result,
        unmarked=result,
    )
    counts = benchmark.totals([record])[0]["vocalized"]
    assert counts["separate_annotations"] == counts["annotations"] == 2
    assert counts["separate_in_alphabet"] == counts["annotations_in_alphabet"] == 1
    assert counts["recognized_annotations"] == 1


def test_out_of_flow_sign_cannot_score_as_a_preserved_reading(monkeypatch):
    from waraqa.book import Line, Page, Role

    sample = _sample()
    sample.notes[62:66, 160:165] = 255
    sample.signs.append(render.Mask("ح", 60, sample.notes[60:70] > 0))
    box = (160, 60, 170, 70)
    models, _ = _models([box], ["ح"], [])
    page = Page("p", 240, 200, [Line(box, "ح", "ح", Role.TABLE)], [0], [], [])
    monkeypatch.setattr(benchmark, "build_page", lambda *a, **kw: SimpleNamespace(page=page))
    result = benchmark.evaluate(models, sample)
    assert result["annotations"]["counts"]["separate"] == 1
    assert result["ordered"]["text"] == ""
    assert result["ordered"]["recognized_annotations"] == []


def test_raised_digit_is_a_control_even_when_a_mark_has_the_same_reading():
    sample = _sample()
    sample.notes[62:66, 160:165] = 255
    sample.signs.append(render.Mask("١", 60, sample.notes[60:70] > 0))
    models, _ = _models([(80, 60, 90, 70), (160, 60, 170, 70)], ["١", "١"], ["١"])
    result = benchmark.evaluate(models, sample)
    assert result["annotations"]["counts"]["intact"] == 1
    assert result["box_ink"] == {"mark": 1, "annotation": 1}
    assert result["confusion"] == {"digit": 1}
    assert result["oracle"]["kept"] == [1]
    assert result["oracle"]["omitted"] == [0]
    assert result["ordered"]["recognized_annotations"] == result["oracle"]["recognized_annotations"] == [0]


@pytest.mark.parametrize("body_pixels,separate", [(9, 1), (10, 0)])
def test_separate_sign_support_stops_at_ten_percent_body_coverage(body_pixels, separate):
    body = render.Mask("سطر", 4, np.ones((1, 100), bool))
    sign = render.Mask("ح", 0, np.ones((1, 6), bool))
    boxes = [(0, 0, body_pixels, 5)]
    result = annotation_coverage([sign], boxes, coverage([body], boxes))
    assert result["counts"]["separate"] == separate


def test_a_body_box_covering_a_raised_letter_cannot_replace_its_own_reading():
    sample = _sample()
    sample.notes[72:76, 160:165] = 255
    sample.signs.append(render.Mask("ح", 70, sample.notes[70:80] > 0))
    body, sign = (30, 70, 210, 110), (150, 70, 170, 79)
    boxes = [body, sign]
    models, calls = _models(boxes, ["كلمة", "ح"], ["كلمة"])

    def suppress(found):
        found.pop()
        return found

    result = benchmark.compare_suppression(models, sample, suppress)
    assert boxes == [body, sign] and list(map(len, calls)) == [2, 1]
    assert result["lost_separate"] == result["lost_recognized"] == [0]
    both, lost = result["before"], result["after"]
    assert both["annotations"]["counts"]["intact"] == 0
    assert lost["annotations"]["counts"]["intact"] == 1
    assert lost["ordered"]["base_edits"] < both["ordered"]["base_edits"]
    assert both["annotations"]["rows"][0]["separate_boxes"] == [1]
    assert both["annotations"]["counts"]["separate"] == 1
    assert lost["annotations"]["counts"]["separate"] == 0
    assert both["ordered"]["recognized_annotations"] == [0]
    assert lost["ordered"]["recognized_annotations"] == []


def test_suppression_compares_actual_readings_without_an_oracle_pass():
    sample = _sample()
    sample.notes[62:66, 160:165] = 255
    sample.signs.append(render.Mask("١", 60, sample.notes[60:70] > 0))
    boxes = [(80, 60, 90, 70), (160, 60, 170, 70), (30, 80, 210, 100)]
    models, calls = _models(boxes, ["ه", "١", "كلمة"], ["ب", "كلمة"])
    result = benchmark.compare_suppression(models, sample, lambda found: found[1:])
    assert list(map(len, calls)) == [3, 2]
    assert result["before"]["confirmed"] == 1 and result["after"]["confirmed"] == 0
    assert result["lost_separate"] == [] and result["lost_recognized"] == [0]


def test_identity_rule_reuses_one_detector_pass_and_one_read():
    models, calls = _models([(30, 80, 210, 100)], ["كلمة"], [])
    passes = iter([[(30, 80, 210, 100)]])
    models.lines.detect = lambda image: next(passes)
    result = benchmark.compare_suppression(models, _sample(), lambda found: found)
    assert len(calls) == 1 and result["before"] == result["after"]
    assert result["lost_separate"] == result["lost_recognized"] == []


def test_removing_every_box_reports_missing_body_rows():
    models, _ = _models([(30, 80, 210, 100)], ["كلمة"], [])
    result = benchmark.compare_suppression(models, _sample(), lambda found: [])
    assert result["after"]["rows"]["counts"]["missed"] == 1
    assert result["after"]["ordered"]["text"] == ""


@pytest.mark.parametrize("rule", [lambda b: b[::-1], lambda b: b + b[:1], lambda b: [(0, 0, 1, 1)]])
def test_suppression_cannot_reorder_duplicate_or_invent_boxes(rule):
    models, calls = _models([(80, 60, 90, 70), (160, 60, 170, 70)], [], [])
    with pytest.raises(ValueError, match="ordered subset"):
        benchmark.compare_suppression(models, _sample(), rule)
    assert not calls


@pytest.mark.parametrize("first,after,direction", [(["س", "نص"], ["كلمة"], -1), (["", "كلمة"], ["نص"], 1)])
def test_oracle_reruns_the_remaining_crops_and_reports_both_directions(tmp_path, first, after, direction):
    models, calls = _models([(80, 60, 90, 70), (30, 72, 210, 110)], first, after)
    result = benchmark.evaluate(models, _sample(), tmp_path)
    assert list(map(len, calls)) == [2, 1]
    assert result["confirmed"] == 1 and result["oracle"]["omitted"] == [0]
    assert result["oracle"]["changed_crops"] == result["oracle"]["changed_readings"] == [1]
    assert result["oracle"]["primary"] == after
    assert result["oracle"]["kept"] == [1]
    assert direction * result["oracle"]["delta"] > 0
    assert after[0] in result["oracle"]["text"]
    with Image.open(tmp_path / "0-mark-mark.png") as image:
        assert np.array_equal(image, calls[0][0])
    json.dumps(result)


def test_vowel_only_change_is_visible_in_full_text_edits():
    sample = _sample()
    sample.rows[0].text = "كَلِمة"
    models, _ = _models([(80, 60, 90, 70), (30, 72, 210, 110)], ["", "كُلِمة"], ["كَلِمة"])
    result = benchmark.evaluate(models, sample)
    assert result["ordered"]["strict_edits"] == 1
    assert result["oracle"]["delta"] == 0
    assert result["oracle"]["strict_delta"] == -1


def test_missing_row_can_reward_stray_text_so_the_oracle_withholds_the_delta():
    models, _ = _models([(80, 60, 90, 70)], ["كلمة"], [])
    result = benchmark.evaluate(models, _sample())
    assert result["rows"]["counts"]["missed"] == 1
    assert result["ordered"]["base_edits"] < result["oracle"]["base_edits"]
    assert result["oracle"]["delta"] is result["oracle"]["strict_delta"] is None
    record = dict(
        font="test.ttf",
        kind="short",
        settings={"box_threshold": 0.6},
        pitch=2.8,
        vocalized=result,
        plain=result,
        unmarked=result,
    )
    group = benchmark.totals([record])[0]["vocalized"]
    assert group["unscored_oracles"] == 1
    assert "oracle_delta" not in group and "worse" not in group


def test_detector_sweep_separates_pitch_and_keeps_a_fixed_glyph_control(monkeypatch, tmp_path):
    models, _ = _models([], [], [])
    original = models.lines.settings
    full, twin = _sample(), _sample()
    for sample in (full, twin):
        sample.notes[30:35, 40:45] = 255
        sample.signs.append(render.Mask("٣", 30, sample.notes[30:35] > 0))
    twin.base[90, 60] = 0
    twin.marks.fill(0)
    seen = []

    def detect(image):
        seen.append(image)
        # Only the fixed-glyph view has the original letter and no vowel.
        return [(40, 30, 45, 35)] if image[90, 60] == 0 and image[64, 80] == 255 else []

    models.lines.detect = detect
    monkeypatch.setattr(benchmark, "render", lambda *args: (full, twin))
    monkeypatch.setattr(benchmark, "SIZES", {"book": ((42, 1.6), (42, 2.15))})
    fonts = [tmp_path / name for name in ("a.ttf", "b.ttf")]
    records = list(benchmark.cases(models, fonts, [0.6, 0.7]))
    assert [r["settings"]["box_threshold"] for r in records] == [0.6, 0.7] * 4
    assert models.lines.settings is original
    expected = 255 - np.maximum(full.base, full.notes)
    for image, record in zip(seen[2::3], records, strict=True):
        assert np.array_equal(image, expected)
        assert record["unmarked"]["pixels"] == sha256(expected.tobytes()).hexdigest()
        assert record["unmarked"]["annotations"]["rows"][0]["separate_boxes"] == [0]
    groups = benchmark.totals(records)
    assert len(groups) == 8
    assert {g["font"] for g in groups} == {"a.ttf", "b.ttf"}
    for group in groups:
        assert group["vocalized"]["missed"] == group["plain"]["missed"] == group["unmarked"]["missed"] == 1
        assert group["vocalized"]["missed_annotations"] == group["plain"]["missed_annotations"] == 1
        assert group["unmarked"]["separate_annotations"] == 1
        assert "recognized_annotations" not in group["unmarked"]
        assert group["plain"]["confirmed"] == 0


@pytest.mark.parametrize("values", [["0"], ["1.1"], ["nan"], ["0.6", "0.6"]])
def test_reject_invalid_detector_settings_before_loading_models(monkeypatch, tmp_path, values):
    monkeypatch.setattr(
        sys, "argv", ["marks", "score", str(tmp_path), "--out", str(tmp_path / "out.json"), "--thresholds", *values]
    )
    with pytest.raises(SystemExit):
        cli.main()


def test_score_checks_font_and_model_bytes_before_inference(monkeypatch, tmp_path):
    font = "Amiri-Regular.ttf"
    (tmp_path / font).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Amiri-Regular"):
        cli.run(tmp_path, [0.6], None, [font])
    monkeypatch.setitem(cli.FONTS, font, ("unused", sha256(b"modified").hexdigest()))
    reader = tmp_path / cli.resources.FILES["reader"]
    reader.parent.mkdir()
    reader.write_bytes(b"modified")
    with pytest.raises(ValueError, match="v1.onnx"):
        cli.run(tmp_path, [0.6], None, [font])
