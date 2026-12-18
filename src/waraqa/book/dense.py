"""A second look at closely spaced rows of Arabic prose."""

from __future__ import annotations

import numpy as np

from ..alphabet import ARABIC_LETTER_RE
from ..ocr import Recognition, Waraqa
from .book_rules import edge_rows
from .geometry import Box, center, intersection_area
from .page import Page
from .prose import PROSE_ROLES, is_prose, preserves_numbers


def _width(box: Box) -> float:
    return box[2] - box[0]


def _height(box: Box) -> float:
    return box[3] - box[1]


def _overlap(a: Box, b: Box) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def _neighbors(index: int, boxes: list[Box]) -> tuple[Box, Box] | None:
    box = boxes[index]
    height, width = _height(box), _width(box)
    if height <= 0 or width < 4 * height:
        return None
    _, y = center(box)
    # Expanded detector boxes overlap on dense pages. Compare row centers relative to
    # the local height so the spacing and competition tests scale with resolution.
    above, below = [], []
    for j, other in enumerate(boxes):
        if index == j:
            continue
        gap = center(other)[1] - y
        if abs(gap) > 1.6 * height:
            continue
        overlap = _overlap(box, other)
        if overlap <= 0:
            continue
        h, w = _height(other), _width(other)
        if abs(gap) < 0.38 * min(height, h) and overlap >= 0.5 * min(width, w):
            return None
        if overlap >= 0.55 * max(width, w) and 0.43 * height <= h <= 2.3 * height and w >= 3 * h:
            (above if gap < 0 else below).append((abs(gap), other))
    if not above or not below:
        return None
    # An isolated block edge or a short gap to a second column is not a row pitch.
    (up, top), (down, bottom) = min(above), min(below)
    if min(up, down) < 0.38 * height or max(up, down) > 1.6 * min(up, down) or up + down > 2.35 * height:
        return None
    if _overlap(top, bottom) < 0.45 * max(_width(top), _width(bottom)):
        return None
    for side, distance in ((above, up), (below, down)):
        if sum(d < distance + 0.38 * height for d, _ in side) > 1:
            return None
    return top, bottom


def _midpoint_crop(gray: np.ndarray, index: int, boxes: list[Box], excluded: list[Box]) -> np.ndarray | None:
    box = boxes[index]
    neighbors = _neighbors(index, boxes)
    if not neighbors:
        return None
    y = center(box)[1]
    top, bottom = (round((y + center(other)[1]) / 2) for other in neighbors)
    left, right = round(box[0]), round(box[2])
    if any(intersection_area((left, top, right, bottom), region) for region in excluded):
        return None
    crop = gray[top:bottom, left:right]
    return crop if crop.size else None


def _better(old: Recognition, new: Recognition) -> bool:
    # A confident but truncated strip can lose a word from an otherwise readable line.
    return (
        new.confidence >= max(0.70, old.confidence + 0.10)
        and len(ARABIC_LETTER_RE.findall(new.text)) >= max(5, len(ARABIC_LETTER_RE.findall(old.text)))
        and is_prose(new.text)
        and preserves_numbers(old, new)
    )


def retry_dense_lines(
    page: Page,
    reader: Waraqa,
    gray: np.ndarray,
    boxes: list[Box],
    primary: list[Recognition],
    excluded: list[Box],
) -> None:
    """Change only the paired logical and visual readings, after English fallback and layout."""
    top, bottom, _ = edge_rows(page)
    edges = top | bottom
    protected = {i for pair in page.entries for i in pair}
    attempts = {}
    # Table marks can extend the detections beyond the original reader batch.
    for i, (line, box) in enumerate(zip(page.lines, boxes, strict=True)):
        if i >= len(primary):
            break
        original = primary[i]
        if (
            original.confidence >= 0.65
            or line.reader != "waraqa"
            or line.box != tuple(map(round, box))
            or line.text != original.text
            or line.visual != original.visual
            or line.role not in PROSE_ROLES
            or id(line) in edges
            or i in protected
            or len(ARABIC_LETTER_RE.findall(original.text)) < 3
            or not is_prose(original.text)
            or any(intersection_area(box, region) for region in excluded)
        ):
            continue
        crop = _midpoint_crop(gray, i, boxes, excluded)
        if crop is not None:
            attempts[i] = crop
    if attempts:
        candidates = reader.recognize(list(attempts.values()), crop=False, split=False)
        for i, candidate in zip(attempts, candidates, strict=True):
            if _better(primary[i], candidate):
                page.lines[i].text, page.lines[i].visual = candidate.text, candidate.visual
