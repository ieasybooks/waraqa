"""Measure how much of each printed row survives, separately from detached ink."""

from __future__ import annotations

import unicodedata
from collections import Counter

import numpy as np


def coverage(masks, boxes):
    counts = Counter(dict.fromkeys(("missed", "partial", "split", "duplicate", "single"), 0))
    details = []
    owners = [[] for _ in boxes]
    for index, mask in enumerate(masks):
        pixels = mask.pixels
        size = int(pixels.sum())
        covered = np.zeros_like(pixels)
        hits = {}
        for j, (left, top, right, bottom) in enumerate(boxes):
            first = max(0, top - mask.top)
            last = min(pixels.shape[0], bottom - mask.top)
            if first >= last:
                continue
            area = np.s_[first:last, left:right]
            ink = int(pixels[area].sum())
            if ink:
                hits[j] = ink
                covered[area] = True
                if 10 * ink >= size:
                    owners[j].append(index)
        union = int((covered & pixels).sum())
        best = max(hits.values(), default=0)
        if 10 * union < size:
            status = "missed"
        elif 10 * union < 9 * size:
            status = "partial"
        elif 10 * best < 9 * size:
            status = "split"
        elif sum(10 * n >= size for n in hits.values()) > 1:
            status = "duplicate"
        else:
            status = "single"
        details.append(dict(text=mask.text, ink=size, covered=union, best=best, hits=hits, status=status))
        counts[status] += 1
    merged = {i for group in owners if len(group) > 1 for i in group}
    counts["merged"] = len(merged)
    counts["intact"] = 0
    for i, row in enumerate(details):
        row["merged"] = i in merged
        counts["intact"] += int(row["status"] == "single" and not row["merged"])
    return dict(total=len(masks), counts=dict(counts), rows=details)


def annotation_coverage(masks, boxes, rows):
    # Losing a sign's own detection can improve the duplicate count when a
    # neighboring prose box also spans the sign. Track separate support as well.
    body = {i for row in rows["rows"] for i, ink in row["hits"].items() if 10 * ink >= row["ink"]}
    signs = coverage(masks, boxes)
    for sign in signs["rows"]:
        sign["separate_boxes"] = [i for i, ink in sign["hits"].items() if i not in body and 10 * ink >= 9 * sign["ink"]]
    signs["counts"]["separate"] = sum(bool(s["separate_boxes"]) for s in signs["rows"])
    return signs


def ink_stats(sample, box):
    x, y, r, b = box
    layers = {key: getattr(sample, key)[y:b, x:r] for key in ("base", "marks", "notes")}
    counts = {key: int(np.count_nonzero(a >= 128)) for key, a in layers.items()}
    present = {key for key, a in layers.items() if a.any()}
    if not any(counts.values()):
        kind = "faint" if present else "empty"
    elif "base" in present:
        kind = "base"
    elif "notes" in present:
        kind = "mixed" if "marks" in present else "annotation"
    else:
        kind = "mark"
    return kind, counts


def mostly_marks(counts):
    """A wider inspection set. Even one faint non-mark pixel still vetoes omission."""
    return counts["marks"] > 0 and 10 * counts["marks"] >= 7 * sum(counts.values())


def reading_type(text):
    chars = "".join(text.split())
    if not chars:
        return "empty"
    if any(c.isdigit() for c in chars):
        return "digit"
    if any(c.isalpha() and c != "ـ" for c in chars):
        return "letter"
    if all(unicodedata.category(c).startswith("M") for c in chars):
        return "mark"
    if all(unicodedata.category(c).startswith("P") for c in chars):
        return "punctuation"
    return "other"
