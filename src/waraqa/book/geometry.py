"""Small box helpers shared by the page modules. A box is ``(x0, y0, x1, y1)`` in page pixels, y downwards."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Box = tuple[float, float, float, float]


def center(b: Sequence[float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def box_width(box: Box) -> float:
    return box[2] - box[0]


def box_height(box: Box) -> float:
    return box[3] - box[1]


def horizontal_overlap(a: Box, b: Box) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def contains_center(outer: Sequence[float], inner: Sequence[float]) -> bool:
    cx, cy = center(inner)
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    h = min(a[3], b[3]) - max(a[1], b[1])
    if h <= 0:
        return 0.0
    return h * max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = intersection_area(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def line_height(boxes: Sequence[Sequence[float]]) -> float:
    """Typical text height: median height of line-shaped boxes (at least 3x wider than tall), else all boxes."""
    if not boxes:
        return 0.0
    long = [b[3] - b[1] for b in boxes if b[2] - b[0] > 3 * (b[3] - b[1])]
    return float(np.median(long or [b[3] - b[1] for b in boxes]))
