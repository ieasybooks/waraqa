"""Read weak detections and single missing rows between reliable prose lines."""

from __future__ import annotations

import re
from statistics import median

import numpy as np

from ..alphabet import ARABIC_LETTER_RE
from ..ocr import Waraqa
from .geometry import Box, box_height, box_width, center, contains_center, horizontal_overlap, intersection_area
from .line_crop import midpoint_strip
from .page import Line, Page
from .prose import PROSE_ROLES, is_prose
from .roles import Role, preferred_hint, resolve_commentary

# Distances in line heights. Dense detections can overlap vertically.
MIN_SEPARATION = 0.38
MAX_STEP = 1.7


def _y(box: Box) -> float:
    return center(box)[1]


def _aligned(a: Box, b: Box) -> bool:
    return (
        horizontal_overlap(a, b) >= 0.55 * max(box_width(a), box_width(b))
        and max(box_height(a), box_height(b)) <= 2.3 * min(box_height(a), box_height(b))
        and box_width(a) >= 3 * box_height(a) > 0
        and box_width(b) >= 3 * box_height(b) > 0
    )


def _nearest(index: int, sign: int, boxes: list[Box]) -> int | None:
    box = boxes[index]
    row = _y(box)
    height = box_height(box)
    # Look beyond an admissible step just far enough to see a competing row.
    limit = (MAX_STEP + MIN_SEPARATION) * height
    candidates = sorted(
        (gap, i) for i, b in enumerate(boxes) if 0 < (gap := sign * (_y(b) - row)) <= limit and _aligned(box, b)
    )
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < MIN_SEPARATION * height):
        return None
    return candidates[0][1]


def _run(top: int, bottom: int, boxes: list[Box], reliable: int) -> list[int]:
    # Stop at the next reliable row. Weak rows cannot anchor further insertions.
    chain = [top]
    for _ in range(3):
        i = _nearest(chain[-1], 1, boxes)
        if i is None or _nearest(i, -1, boxes) != chain[-1]:
            break
        chain.append(i)
        if i < reliable:
            return chain if i == bottom and len(chain) > 2 else []
    return []


def _contrast(gray: np.ndarray, box: Box) -> float:
    y, half = _y(box), 0.22 * box_height(box)
    core = gray[round(y - half) : round(y + half), round(box[0]) : round(box[2])]
    if not core.size:
        return 0.0
    dark, paper = np.percentile(core, [5, 90])
    return float(paper - dark)


def _row_ink(strip: np.ndarray) -> bool:
    """Require print across the center of an inferred row, not just ink at its edges."""
    margin = len(strip) // 4
    if not margin or strip.shape[1] < 4:
        return False
    middle = strip[margin:-margin]
    dark, paper = np.percentile(middle, [5, 90])
    ink = strip < (dark + paper) / 2
    core = ink[margin:-margin]
    if core.any(axis=1).mean() < 0.5 or core.mean() <= max(ink[:margin].mean(), ink[-margin:].mean()):
        return False
    return all(part.mean() >= 0.05 for part in np.array_split(core, 4, axis=1))


def _strips(
    chain: list[int],
    boxes: list[Box],
    gray: np.ndarray,
    excluded: list[Box],
    pitch: float,
    column: list[Box],
    *,
    inferred: bool = False,
) -> list[np.ndarray]:
    rows = [boxes[i] for i in chain]
    # Both neighbors can stop short or extend into a margin. Use independent
    # rows to check their span and to include any missing end of the line.
    col_left = median(b[0] for b in column)
    col_right = median(b[2] for b in column)
    left = min(rows[0][0], rows[-1][0], col_left)
    right = max(rows[0][2], rows[-1][2], col_right)

    def fits(box: Box) -> bool:
        extent = max(right, box[2]) - min(left, box[0])
        return min(box_width(box), col_right - col_left) >= 0.9 * extent

    # A median between two different widths can match neither. Require
    # actual supporting rows and avoid inserting after a paragraph end.
    if not fits(rows[0]) or (inferred and not fits(rows[-1])) or sum(map(fits, column)) < 2:
        return []
    gaps = [_y(b) - _y(a) for a, b in zip(rows, rows[1:])]
    if (
        min(gaps) < max(0.75 * pitch, MIN_SEPARATION * max(map(box_height, rows)))
        or max(gaps) > min(1.3 * pitch, MAX_STEP * min(map(box_height, rows)), 1.6 * min(gaps))
        or any(box_width(b) < 4 * box_height(b) or not fits(b) for b in rows[1:-1])
        or any(intersection_area(b, r) for r in excluded for b in rows)
    ):
        return []
    ink = [_contrast(gray, b) for b in rows]
    if min(ink) < max(42, 0.7 * max(ink[0], ink[-1])):
        return []
    strips = []
    for up, box, down in zip(rows, rows[1:], rows[2:]):
        # A weak contour can stop short of the last word. Include the entire column
        # and reject competing fragments anywhere in the strip we would read.
        span = (min(left, box[0]), box[1], max(right, box[2]), box[3])
        strip = midpoint_strip(gray, span, up, down, excluded)
        if strip is None:
            return []
        crop, top, bottom = strip
        if inferred and not _row_ink(crop):
            return []
        if any(
            horizontal_overlap(span, b) > 0
            and (top <= _y(b) < bottom or abs(_y(b) - _y(box)) < MIN_SEPARATION * box_height(box))
            for k, b in enumerate(boxes)
            if k not in chain
        ):
            return []
        strips.append(crop)
    return strips


def _conflicts(top: Box, bottom: Box, role: Role, labels: list[tuple[Box, Role]], has_matn: bool) -> list[Box]:
    # The detector can give the very same rectangle several prose labels.
    # Resolve that tie as in layout only when both neighbors share it.
    shared: dict[Box, list[tuple[Box, Role]]] = {}
    local = []
    for region, hint in labels:
        if hint in PROSE_ROLES and contains_center(region, top) and contains_center(region, bottom):
            shared.setdefault(region, []).append((region, hint))
        else:
            local.append((region, hint))
    local.extend((region, preferred_hint(hits)) for region, hits in shared.items())
    return [region for region, hint in local if resolve_commentary(hint, has_matn=has_matn) != role]


def recover_lines(
    page: Page,
    reader: Waraqa,
    gray: np.ndarray,
    reliable: list[Box],
    weak: list[Box],
    excluded: list[Box],
    labels: list[tuple[Box, Role]],
) -> list[Box]:
    """Append accepted rows and splice only their indices into the original reading order."""
    protected = {i for pair in page.entries + page.pairs for i in pair}
    eligible = {
        i
        for i, (line, box) in enumerate(zip(page.lines, reliable, strict=True))
        if i not in protected
        and line.reader == "waraqa"
        and line.role in PROSE_ROLES
        and len(ARABIC_LETTER_RE.findall(line.text)) >= 3
        and line.box == tuple(map(round, box))
    }
    gaps = [
        (pos, i, j)
        for pos, (i, j) in enumerate(zip(page.order, page.order[1:]), 1)
        if i in eligible
        and j in eligible
        and page.lines[i].role == page.lines[j].role
        and _aligned(reliable[i], reliable[j])
    ]
    boxes = reliable + weak
    additions = []
    has_matn = any(line.role == Role.MATN for line in page.lines)
    for pos, i, j in reversed(gaps):
        chain = _run(i, j, boxes, len(reliable)) if weak else []
        inferred = not chain
        span = _y(boxes[j]) - _y(boxes[i])
        if inferred and (page.lines[j].start or span <= 0):
            continue
        role = page.lines[i].role
        # A second column or a smaller commentary must not supply this column's pitch.
        intervals = [
            (a, b, gap)
            for _, a, b in gaps
            if a != i
            and page.lines[a].role == role
            and (gap := _y(boxes[b]) - _y(boxes[a])) > 0
            and _aligned(boxes[i], boxes[a])
            and _aligned(boxes[j], boxes[b])
        ]
        step = span / (2 if inferred else len(chain) - 1)
        support = [(a, b) for a, b, d in intervals if 0.75 * d <= step <= 1.3 * d]
        if len(support) < 2:
            continue
        supporting_rows = {k for pair in support for k in pair} - {i, j}
        pitch = median(d for _, _, d in intervals)
        column = [boxes[k] for k in supporting_rows]
        candidates = boxes
        if inferred:
            # A blank paragraph gap can also be two pitches tall. Require a
            # regular run reaching at least one anchor and a full row of ink.
            if not (
                1.85 * pitch <= span <= 2.2 * pitch and len(support) >= 4 and any(b == i or a == j for a, b in support)
            ):
                continue
            left = min(boxes[i][0], boxes[j][0], median(b[0] for b in column))
            right = max(boxes[i][2], boxes[j][2], median(b[2] for b in column))
            y = _y(boxes[i]) + step
            # Keep the proposal local. An inferred row cannot anchor another gap.
            candidates = boxes + [(left, y - step / 2, right, y + step / 2)]
            chain = [i, len(boxes), j]
        conflicts = _conflicts(boxes[i], boxes[j], role, labels, has_matn)
        crops = _strips(chain, candidates, gray, excluded + conflicts, pitch, column, inferred=inferred)
        if not crops:
            continue
        # Dark show-through can still get a high OCR confidence. It usually reads better mirrored.
        reads = reader.recognize(crops + [c[:, ::-1] for c in crops], crop=False, split=False)
        n = len(crops)
        if len(reads) != 2 * n:
            raise ValueError("Expected one recognition per crop and mirrored crop")
        if not all(
            r.confidence >= max(0.70, flip.confidence + 0.1)
            and len(ARABIC_LETTER_RE.findall(r.text)) >= (8 if inferred else 5)
            and is_prose(r.text)
            for r, flip in zip(reads[:n], reads[n:], strict=True)
        ):
            continue
        start = len(page.lines)
        for k, reading in zip(chain[1:-1], reads[:n], strict=True):
            box = candidates[k]
            additions.append(box)
            numbered = bool(re.match(r"^\s*\d+\s*[-–—]", reading.text))
            page.lines.append(Line(tuple(map(round, box)), reading.text, reading.visual, role, start=numbered))
        page.order[pos:pos] = range(start, start + n)
    return additions
