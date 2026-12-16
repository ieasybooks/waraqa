"""Use printed separators only when they agree with the predicted grid on that axis."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

PAD = 8
# Ignore near-uniform paper noise before applying Otsu to an 8-bit crop.
MIN_CONTRAST = 16


def table_crop(gray: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, int, int]:
    height, width = gray.shape[:2]
    x0, y0 = max(0, int(box[0]) - PAD), max(0, int(box[1]) - PAD)
    x1, y1 = min(width, int(box[2]) + PAD), min(height, int(box[3]) + PAD)
    return gray[y0 : max(y0, y1), x0 : max(x0, x1)], x0, y0


@dataclass
class Rules:
    first: int
    starts: list[int]
    ends: list[int]

    def slot(self, center: float) -> int | None:
        # A center on any part of the stroke is ambiguous.
        i = bisect_left(self.starts, center)
        if 0 < i < len(self.starts) and self.ends[i - 1] < center < self.starts[i]:
            return self.first + i - 1
        return None


def _axis_rules(
    ink: np.ndarray,
    origin: int,
    limits: tuple[float, float],
    length: float,
    slots: Sequence[tuple[int, int, float]],
    lines: Sequence[Sequence[float]],
    axis: int,
    cross_origin: int,
) -> Rules | None:
    first = min(start for start, _, _ in slots)
    count = max(end for _, end, _ in slots) - first
    if count < 2 or count + 1 > ink.shape[0] or length > ink.shape[1]:
        return None

    # Long continuous runs exclude lettering and dotted leaders. A partial
    # separator can still be useful beside a merged cell.
    kernel = np.ones((1, math.ceil(0.6 * length)), np.uint8)
    strokes = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    transitions = np.flatnonzero(np.diff(strokes.any(axis=1), prepend=False, append=False))
    if len(transitions) != 2 * (count + 1):
        return None
    starts = transitions[::2] + origin
    ends = transitions[1::2] + origin
    centers = (starts + ends) / 2
    if abs(centers[0] - limits[0]) > PAD or abs(centers[-1] - limits[1]) > PAD:
        return None
    if 4 * max(ends - starts) > min(np.diff(centers)):
        return None
    if any(not ends[start - first] < center < starts[end - first] for start, end, center in slots):
        return None

    # A spurious stroke can take the place of a missing border and still
    # pass the count check. Test only where the stroke actually runs.
    for box in lines:
        lo, hi = box[axis], box[axis + 2]
        left, right = box[1 - axis], box[3 - axis]
        if lo >= hi or left >= right:
            continue
        inset = (hi - lo) / 4
        y0, y1 = max(0, int(lo + inset) - origin), math.ceil(hi - inset) - origin
        x0, x1 = max(0, int(left) - cross_origin), math.ceil(right) - cross_origin
        if y0 < y1 and x0 < x1 and strokes[y0:y1, x0:x1].any():
            return None
    return Rules(first, starts.tolist(), ends.tolist())


def detect_rules(
    gray: np.ndarray,
    box: Sequence[float],
    lines: Sequence[Sequence[float]],
    rows: Sequence[tuple[int, int, float]],
    columns: Sequence[tuple[int, int, float]],
) -> tuple[Rules | None, Rules | None]:
    """Each slot gives a logical start, exclusive end and predicted center in page pixels."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or len(box) != 4 or not all(map(math.isfinite, box)):
        return None, None
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        return None, None
    crop, x, y = table_crop(gray, box)
    if not crop.size or np.ptp(crop) < MIN_CONTRAST:
        return None, None
    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    horizontal = _axis_rules(ink, y, (top, bottom), right - left, rows, lines, 1, x)
    vertical = _axis_rules(ink.T, x, (left, right), bottom - top, columns, lines, 0, y)
    return horizontal, vertical
