"""Compare synthetic printed rows and the effects of removing known mark-only detections."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance

from waraqa.alphabet import base_text, normalize_label
from waraqa.book.analyze import build_page, detect
from waraqa.book.line_crop import crop_bounds, line_crop
from waraqa.book.roles import OUT_OF_FLOW
from waraqa.book.text_lines import preprocess

from .metrics import annotation_coverage, coverage, ink_stats, mostly_marks, reading_type
from .render import render

SHORT_SIZES = ((42, 2.6), (56, 2.3))
SIZES = {
    "book": tuple((px, pitch) for px in (26, 34, 38, 44) for pitch in (1.6, 2.15)),
    "short": SHORT_SIZES,
    "annotated": SHORT_SIZES,
}


def _read(models, gray, boxes, truth, signs, original_indices):
    image = Image.fromarray(gray)
    detected = detect(models, image, boxes=boxes)
    page = build_page("synthetic", image, detected, models.couplets, tables=models.tables).page
    order = page.order or list(range(len(page.lines)))
    included = {i: page.lines[i].text for i in order if page.lines[i].role not in OUT_OF_FLOW}
    text = " ".join(included[i] for i in order if i in included)
    # Sign boxes refer to the original detector list even when we rerun a subset.
    readings = {idx: included[i].strip() for i, idx in enumerate(original_indices) if i in included}
    recognized = [
        i
        for i, sign in enumerate(signs["rows"])
        if any(readings.get(j) == sign["text"] for j in sign["separate_boxes"])
    ]
    base = base_text(truth)
    output = dict(
        text=text,
        order=order,
        base_edits=distance(base, base_text(text)),
        base_chars=len(base),
        strict_edits=distance(truth, normalize_label(text)),
        strict_chars=len(truth),
        recognized_annotations=recognized,
    )
    return detected.primary, page.lines, output


def _coverage(models, sample, boxes):
    rows = coverage(sample.rows, boxes)
    signs = annotation_coverage(sample.signs, boxes, rows)
    for sign in signs["rows"]:
        # Pause signs can be genuine detections even when neither reader
        # can emit them. All raised controls here are single characters.
        sign["in_alphabet"] = sign["text"] in models.reader.alphabet or (
            models.english is not None and sign["text"] in models.english.characters
        )
    return rows, signs


def evaluate(models, sample, crops=None):
    gray = sample.image()
    boxes = [tuple(map(int, box)) for box in models.lines.detect(gray)]
    return _evaluate(models, sample, gray, boxes, crops, run_oracle=True)


def compare_suppression(models, sample, suppress):
    """Test a box deletion rule on a single detector pass, including downstream OCR."""
    gray = sample.image()
    boxes = [tuple(map(int, box)) for box in models.lines.detect(gray)]
    # A change to box order can affect recognition batches and layout on its own.
    remaining = iter(boxes)
    kept = []
    for requested in suppress(boxes.copy()):
        target = tuple(requested)
        match = next((box for box in remaining if box == target), None)
        if match is None:
            raise ValueError("Suppression must return an ordered subset of the detections")
        kept.append(match)
    before = _evaluate(models, sample, gray, boxes, None, run_oracle=False)
    after = before if kept == boxes else _evaluate(models, sample, gray, kept, None, run_oracle=False)
    signs = zip(before["annotations"]["rows"], after["annotations"]["rows"], strict=True)
    lost = [i for i, (a, b) in enumerate(signs) if a["separate_boxes"] and not b["separate_boxes"]]
    recognized = set(before["ordered"]["recognized_annotations"])
    return dict(
        before=before,
        after=after,
        lost_separate=lost,
        lost_recognized=sorted(recognized.difference(after["ordered"]["recognized_annotations"])),
    )


def _evaluate(models, sample, gray, boxes, crops, *, run_oracle):
    rows, signs = _coverage(models, sample, boxes)
    truth = normalize_label(" ".join(r.text for r in sample.rows))
    reads, lines, before = _read(models, gray, boxes, truth, signs, range(len(boxes)))
    details = []
    omit = set()
    confusion = Counter()
    for i, (box, read) in enumerate(zip(boxes, reads, strict=True)):
        source = crop_bounds(gray.shape, box, boxes)
        box_type, box_pixels = ink_stats(sample, box)
        source_type, source_pixels = ink_stats(sample, source)
        category = reading_type(read.text)
        if box_type == source_type == "mark":
            omit.add(i)
            confusion[category] += 1
        if crops is not None and (
            box_type in ("mark", "mixed", "annotation") or mostly_marks(box_pixels) or mostly_marks(source_pixels)
        ):
            crops.mkdir(parents=True, exist_ok=True)
            Image.fromarray(line_crop(gray, box, boxes)).save(crops / f"{i}-{box_type}-{source_type}.png")
        details.append(
            dict(
                box=box,
                source=source,
                box_ink=box_type,
                source_ink=source_type,
                box_pixels=box_pixels,
                source_pixels=source_pixels,
                primary=read.text,
                category=category,
                role=str(lines[i].role),
                text=lines[i].text,
            )
        )
    if omit and run_oracle:
        # With different neighbors the original crops, readings and even roles can change.
        kept = [i for i in range(len(boxes)) if i not in omit]
        remaining = [boxes[i] for i in kept]
        new_reads, new_lines, after = _read(models, gray, remaining, truth, signs, kept)
        changed = [i for i, r in zip(kept, new_reads, strict=True) if r.text != reads[i].text]
        moved = [i for i in kept if crop_bounds(gray.shape, boxes[i], remaining) != details[i]["source"]]
        # With missing or merged rows, stray characters can accidentally match
        # the missing reference. Keep the raw readings but withhold that delta.
        intact = rows["counts"]["intact"] == rows["total"]
        oracle = dict(
            omitted=sorted(omit),
            kept=kept,
            primary=[read.text for read in new_reads],
            readings=[dict(text=line.text, role=str(line.role)) for line in new_lines],
            changed_crops=moved,
            changed_readings=changed,
            delta=after["base_edits"] - before["base_edits"] if intact else None,
            strict_delta=after["strict_edits"] - before["strict_edits"] if intact else None,
            **after,
        )
    else:
        oracle = None
    gaps = [b.top - a.top - len(a.pixels) for a, b in zip(sample.rows, sample.rows[1:])]
    return dict(
        row_gaps=gaps,
        rows=rows,
        annotations=signs,
        boxes=len(boxes),
        box_ink=dict(Counter(d["box_ink"] for d in details)),
        source_ink=dict(Counter(d["source_ink"] for d in details)),
        confirmed=len(omit),
        mostly_marks=sum(mostly_marks(d["box_pixels"]) for d in details),
        mostly_marks_in_crop=sum(mostly_marks(d["source_pixels"]) for d in details),
        confusion=dict(confusion),
        detections=details,
        ordered=before,
        oracle=oracle,
    )


def cases(models, fonts, thresholds, crops=None):
    original = models.lines.settings
    try:
        for font in fonts:
            for kind, sizes in SIZES.items():
                for px, pitch in sizes:
                    full, twin = render(font, kind, px, pitch)
                    gray = full.image()
                    # Removing vowels after shaping keeps the base glyphs and
                    # positions identical. The plain twin can change both.
                    stripped = 255 - np.maximum(full.base, full.notes)
                    height, width = gray.shape
                    h, w = preprocess(gray, original.long_side).shape[-2:]
                    name = f"{font.stem}-{kind}-{px}-{pitch}"
                    for threshold in thresholds:
                        models.lines.settings = replace(original, box_threshold=threshold)
                        record = dict(
                            case=name,
                            kind=kind,
                            font=font.name,
                            px=px,
                            pitch=pitch,
                            size=[width, height],
                            detector_size=[w, h],
                            detector_px=px * h / height,
                            settings=asdict(models.lines.settings),
                        )
                        for key, sample in [("vocalized", full), ("plain", twin)]:
                            dest = crops / f"{name}-{threshold}-{key}" if crops is not None else None
                            result = evaluate(models, sample, dest)
                            result["pixels"] = sha256(sample.image().tobytes()).hexdigest()
                            record[key] = result
                        boxes = [tuple(map(int, b)) for b in models.lines.detect(stripped)]
                        rows, signs = _coverage(models, full, boxes)
                        record["unmarked"] = dict(
                            pixels=sha256(stripped.tobytes()).hexdigest(), boxes=boxes, rows=rows, annotations=signs
                        )
                        yield record
    finally:
        models.lines.settings = original


def totals(records):
    groups = {}
    for record in records:
        fields = {k: record[k] for k in ("font", "kind", "pitch")}
        fields["threshold"] = record["settings"]["box_threshold"]
        group = groups.setdefault(
            tuple(fields.values()), dict(**fields, vocalized=Counter(), plain=Counter(), unmarked=Counter())
        )
        for view in ("vocalized", "plain", "unmarked"):
            data = record[view]
            c = group[view]
            representable = [s for s in data["annotations"]["rows"] if s["in_alphabet"]]
            c.update(data["rows"]["counts"])
            c.update(
                pages=1,
                rows=data["rows"]["total"],
                annotations=data["annotations"]["total"],
                missed_annotations=data["annotations"]["counts"]["missed"],
                separate_annotations=data["annotations"]["counts"]["separate"],
                annotations_in_alphabet=len(representable),
                separate_in_alphabet=sum(bool(s["separate_boxes"]) for s in representable),
            )
            if view == "unmarked":
                continue
            c.update(
                boxes=data["boxes"],
                confirmed=data["confirmed"],
                mostly_marks=data["mostly_marks"],
                mostly_marks_in_crop=data["mostly_marks_in_crop"],
                close_pairs=sum(gap <= 1 for gap in data["row_gaps"]),
                mark_boxes=data["box_ink"].get("mark", 0),
                annotation_boxes=data["box_ink"].get("annotation", 0),
                mixed_boxes=data["box_ink"].get("mixed", 0),
                recognized_annotations=len(data["ordered"]["recognized_annotations"]),
                base_edits=data["ordered"]["base_edits"],
                base_chars=data["ordered"]["base_chars"],
                strict_edits=data["ordered"]["strict_edits"],
                strict_chars=data["ordered"]["strict_chars"],
            )
            c.update({f"read_as_{kind}": count for kind, count in data["confusion"].items()})
            if data["oracle"]:
                delta = data["oracle"]["delta"]
                if delta is None:
                    c["unscored_oracles"] += 1
                else:
                    c.update(
                        scored_oracles=1,
                        oracle_delta=delta,
                        oracle_strict_delta=data["oracle"]["strict_delta"],
                        improved=int(delta < 0),
                        worse=int(delta > 0),
                    )
    return list(groups.values())
