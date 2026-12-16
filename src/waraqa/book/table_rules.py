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
        i = bisect_left(self.starts, center)
        if 0 < i < len(self.starts) and self.ends[i - 1] < center < self.starts[i]:
            return self.first + i - 1
        return None


def _axis_rules(
    ink: np.ndarray,
    offset: tuple[int, int],
    box: Sequence[float],
    slots: Sequence[tuple[int, int, float]],
    lines: Sequence[Sequence[float]],
    axis: int,
) -> Rules | None:
    if axis == 0:
        ink = ink.T
    origin, cross_origin = offset[axis], offset[1 - axis]
    length = box[3 - axis] - box[1 - axis]
    first = min(start for start, _, _ in slots)
    count = max(end for _, end, _ in slots) - first
    if count < 2 or count + 1 > ink.shape[0] or length > ink.shape[1]:
        return None

    # Long continuous runs exclude lettering and dotted leaders. A partial
    # separator can still be useful beside a merged cell.
    run = math.ceil(0.6 * length)
    kernel = np.ones((1, run), np.uint8)
    # Opposite anchors preserve the ends of partial rules even for an even kernel.
    runs = cv2.erode(ink, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    strokes = cv2.dilate(runs, kernel, anchor=(run - 1, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    bands = strokes.any(axis=1)
    transitions = np.flatnonzero(np.diff(bands, prepend=False, append=False))
    if len(transitions) != 2 * (count + 1):
        return None
    starts = transitions[::2] + origin
    ends = transitions[1::2] + origin
    centers = (starts + ends) / 2
    if abs(centers[0] - box[axis]) > PAD or abs(centers[-1] - box[axis + 2]) > PAD:
        return None
    if 4 * max(ends - starts) > min(np.diff(centers)):
        return None
    if any(not ends[start - first] < center < starts[end - first] for start, end, center in slots):
        return None

    # A spurious stroke can take the place of a missing border and still
    # pass the count check. Check the middle of each text box in both
    # directions so a border touching the edge of a merged title is harmless.
    for line in lines:
        lo, hi = line[axis], line[axis + 2]
        left, right = line[1 - axis], line[3 - axis]
        if not all(map(math.isfinite, line)) or lo >= hi or left >= right:
            continue
        inset, cross_inset = (hi - lo) / 4, (right - left) / 4
        y0, y1 = max(0, int(lo + inset) - origin), math.ceil(hi - inset) - origin
        x0 = max(0, int(left + cross_inset) - cross_origin)
        x1 = min(ink.shape[1], math.ceil(right - cross_inset) - cross_origin)
        if y0 >= y1 or x0 >= x1 or not bands[y0:y1].any():
            continue
        # A break can leave a shorter segment across the text itself, even
        # though only the long segment on the other side survived erosion.
        across = ink[y0:y1, x0:x1].all(axis=1)
        if strokes[y0:y1, x0:x1].any() or (across & bands[y0:y1]).any():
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
    horizontal = _axis_rules(ink, (x, y), box, rows, lines, axis=1)
    vertical = _axis_rules(ink, (x, y), box, columns, lines, axis=0)
    return horizontal, vertical
