"""Use printed separators only when they agree with the predicted grid on that axis."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box, center

Point = tuple[float, float]
Slot = tuple[int, int, Point]

PAD = 8
# Ignore near-uniform paper noise before applying Otsu to an 8-bit crop.
MIN_CONTRAST = 16
# A long run excludes most lettering and can still stop beside a merged cell.
MIN_COVERAGE = 0.6


def table_crop(gray: np.ndarray, box: Sequence[float], pad: int = PAD) -> tuple[np.ndarray, int, int]:
    height, width = gray.shape[:2]
    x0, y0 = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    x1, y1 = min(width, int(box[2]) + pad), min(height, int(box[3]) + pad)
    return gray[y0 : max(y0, y1), x0 : max(x0, x1)], x0, y0


@dataclass
class _Rotation:
    origin: Point
    target: Point
    cos: float
    sin: float

    def point(self, xy: Point) -> Point:
        x, y = xy[0] - self.origin[0], xy[1] - self.origin[1]
        return self.target[0] + x * self.cos + y * self.sin, self.target[1] - x * self.sin + y * self.cos

    def text_box(self, box: Sequence[float]) -> Box | None:
        # The detector reports an axis-aligned envelope. Its extra height
        # can make wide lines overlap a separator or a neighboring line.
        if not all(map(math.isfinite, box)):
            return None
        x, y = self.point(center(box))
        w, h = box[2] - box[0], box[3] - box[1]
        c, s = self.cos, abs(self.sin)
        if c <= s:
            return None
        half = 0.5 / (c * c - s * s)
        dx, dy = (w * c - h * s) * half, (h * c - w * s) * half
        bounds = x - dx, y - dy, x + dx, y + dy
        if dx <= 0 or dy <= 0 or not all(map(math.isfinite, bounds)):
            return None
        return bounds

    def text_boxes(self, lines: Sequence[Sequence[float]]) -> list[Box] | None:
        # A partial projection would compare page coordinates with frame coordinates.
        projected = []
        for line in lines:
            moved = self.text_box(line)
            if moved is None:
                return None
            projected.append(moved)
        return projected


@dataclass
class Rules:
    first: int
    starts: list[int]
    ends: list[int]
    axis: int
    rotation: _Rotation | None

    def _coordinate(self, point: Point) -> float:
        return (self.rotation.point(point) if self.rotation else point)[self.axis]

    def slot(self, point: Point) -> int | None:
        value = self._coordinate(point)
        i = bisect_left(self.starts, value)
        if 0 < i < len(self.starts) and self.ends[i - 1] < value < self.starts[i]:
            return self.first + i - 1
        return None

    def agrees(self, slots: Sequence[Slot]) -> bool:
        # Some predicted centers drift at the extreme ends of a skewed
        # table. Every interval still needs a strict majority inside it.
        votes: dict[tuple[int, int], int] = {}
        for start, end, point in slots:
            v = self._coordinate(point)
            lo, hi = self.ends[start - self.first], self.starts[end - self.first]
            inside = lo < v < hi
            if not inside:
                if not self.rotation:
                    return False
                cross = 1 - self.axis
                displacement = abs(self.rotation.sin * (point[cross] - self.rotation.origin[cross]))
                slack = min(displacement, (hi - lo) / 8)
                if not lo - slack < v < hi + slack:
                    return False
            key = start, end
            votes[key] = votes.get(key, 0) + (1 if inside else -1)
        return all(n > 0 for n in votes.values())


def _ink(crop: np.ndarray) -> np.ndarray:
    return cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def _runs(ink: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.erode(ink, kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _strokes(ink: np.ndarray, length: float) -> np.ndarray:
    run = math.ceil(MIN_COVERAGE * length)
    kernel = np.ones((1, run), np.uint8)
    runs = _runs(ink, kernel)
    budget = min(4, run // 50)
    if budget:
        # Do not extend a partial rule that already qualifies beside a span.
        candidates = (~runs.any(axis=1)) & (
            cv2.reduce(ink, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel() >= 255 * (run - budget)
        )
        if candidates.any():
            rows = ink[candidates]
            # Detached specks cannot support a repair. Limit missing ink in
            # the entire window, even when there are several small breaks.
            flank = np.ones((1, 5), np.uint8)
            solid = cv2.morphologyEx(rows, cv2.MORPH_OPEN, flank, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            # Limit each break before scoring windows that may end inside it.
            # Pad with paper so closing cannot extend into an image edge.
            gap = np.ones((1, budget + 1), np.uint8)
            padded = cv2.copyMakeBorder(solid, 0, 0, budget, budget, cv2.BORDER_CONSTANT, value=0)
            grown = cv2.dilate(padded, gap, anchor=(0, 0))
            joined = cv2.erode(grown, gap, anchor=(budget, 0))[:, budget:-budget]
            repaired = _runs(joined, kernel)
            density = cv2.boxFilter(
                rows, cv2.CV_32F, (run, 1), anchor=(0, 0), normalize=False, borderType=cv2.BORDER_CONSTANT
            )
            repaired[density < 255 * (run - budget)] = 0
            runs[candidates] = repaired
    # Opposite anchors preserve the endpoints even for an even kernel.
    return cv2.dilate(runs, kernel, anchor=(run - 1, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _axis_rules(
    ink: np.ndarray,
    offset: tuple[int, int],
    box: Sequence[float],
    slots: Sequence[Slot],
    lines: Sequence[Sequence[float]],
    axis: int,
    rotation: _Rotation | None = None,
) -> Rules | None:
    if axis == 0:
        ink = ink.T
    origin, cross_origin = offset[axis], offset[1 - axis]
    length = box[3 - axis] - box[1 - axis]
    first = min(start for start, _, _ in slots)
    count = max(end for _, end, _ in slots) - first
    if count < 2 or count + 1 > ink.shape[0] or length > ink.shape[1]:
        return None

    strokes = _strokes(ink, length)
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
    rules = Rules(first, starts.tolist(), ends.tolist(), axis, rotation)
    if not rules.agrees(slots):
        return None

    if _crosses_text(ink, strokes, bands, origin, cross_origin, lines, axis):
        return None
    return rules


def _crosses_text(
    ink: np.ndarray,
    strokes: np.ndarray,
    bands: np.ndarray,
    origin: int,
    cross_origin: int,
    lines: Sequence[Sequence[float]],
    axis: int,
) -> bool:
    # A spurious stroke can take the place of a missing border and still
    # pass the count check. Check the middle of each text box in both
    # directions so a border touching the edge of a merged title is harmless.
    for line in lines:
        lo, hi = line[axis], line[axis + 2]
        left, right = line[1 - axis], line[3 - axis]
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
            return True
    return False


def _aligned(gray: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, Box, _Rotation] | None:
    side = max(box[2] - box[0], box[3] - box[1])
    pad = max(2 * PAD, min(96, math.ceil(0.05 * side)))
    crop, x, y = table_crop(gray, box, pad)
    ink = _ink(crop)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outer = max(contours, key=cv2.contourArea)
    left, top, width, height = cv2.boundingRect(outer)
    if left == 0 or top == 0 or left + width == crop.shape[1] or top + height == crop.shape[0]:
        return None
    bounds = (x + left, y + top, x + left + width, y + top + height)
    if max(abs(a - b) for a, b in zip(box, bounds)) > max(2 * PAD, 0.02 * side):
        return None
    (cx, cy), (w, h), angle = cv2.minAreaRect(outer)
    # OpenCV can report the tilt relative to either side of the rectangle.
    if abs(angle) > 45:
        w, h = h, w
        angle -= math.copysign(90, angle)
    if not 0.2 <= abs(angle) <= 5 or min(w, h) < 2 or cv2.contourArea(cv2.convexHull(outer)) < 0.97 * w * h:
        return None
    target = (PAD + w / 2, PAD + h / 2)
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    matrix[:, 2] += target[0] - cx, target[1] - cy
    rotation = _Rotation((x + cx, y + cy), target, matrix[0, 0], matrix[0, 1])
    size = math.ceil(w) + 2 * PAD, math.ceil(h) + 2 * PAD
    canvas = cv2.warpAffine(crop, matrix, size, borderValue=int(np.percentile(crop, 90)))
    if np.ptp(canvas) < MIN_CONTRAST:
        return None
    mask = _ink(canvas)
    # A near-rectangular hull alone could be a paragraph or a clipped scan.
    for field, length in [(mask, w), (mask.T, h)]:
        borders = _strokes(np.vstack((field[: 2 * PAD], field[-2 * PAD :])), length)
        if not borders[: 2 * PAD].any() or not borders[2 * PAD :].any():
            return None
    return mask, (PAD, PAD, PAD + w, PAD + h), rotation


def detect_rules(
    gray: np.ndarray,
    box: Sequence[float],
    lines: Sequence[Sequence[float]],
    rows: Sequence[Slot],
    columns: Sequence[Slot],
) -> tuple[Rules | None, Rules | None]:
    """Each slot gives a logical start, exclusive end and predicted (x, y) center in page pixels."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or len(box) != 4 or not all(map(math.isfinite, box)):
        return None, None
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        return None, None
    crop, x, y = table_crop(gray, box)
    if not crop.size or np.ptp(crop) < MIN_CONTRAST:
        return None, None
    ink = _ink(crop)
    lines = [b for b in lines if all(map(math.isfinite, b)) and b[0] < b[2] and b[1] < b[3]]
    horizontal = _axis_rules(ink, (x, y), box, rows, lines, axis=1)
    vertical = _axis_rules(ink, (x, y), box, columns, lines, axis=0)
    if horizontal and vertical:
        return horizontal, vertical
    aligned = _aligned(gray, box)
    if aligned is None:
        return horizontal, vertical
    mask, frame, rotation = aligned
    projected = rotation.text_boxes(lines)
    if projected is None:
        return horizontal, vertical
    return (
        horizontal or _axis_rules(mask, (0, 0), frame, rows, projected, 1, rotation),
        vertical or _axis_rules(mask, (0, 0), frame, columns, projected, 0, rotation),
    )
