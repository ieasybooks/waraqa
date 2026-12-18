"""Standard crop for detected lines with training-matched margins."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Box, center, intersection_area


def crop_bounds(shape: tuple[int, int], b: Box, neighbors: list[Box] | None = None) -> tuple[int, int, int, int]:
    """Pixels sampled from the page, excluding synthetic paper margins."""
    height, width = shape
    x0, y0, x1, y1 = b
    h = max(4.0, y1 - y0)

    top_limit, bot_limit = 0.0, float(height)
    if neighbors:
        cy_b = 0.5 * (y0 + y1)
        for nb in neighbors:
            if nb == b or min(x1, nb[2]) - max(x0, nb[0]) <= 0:
                continue
            cy_n = 0.5 * (nb[1] + nb[3])
            if cy_n < cy_b:
                top_limit = max(top_limit, min(0.5 * (nb[3] + y0), y0 + 0.12 * h))
            elif cy_n > cy_b:
                bot_limit = min(bot_limit, max(0.5 * (y1 + nb[1]), y1 - 0.12 * h))

    sx0, sx1 = max(0, round(x0 - 0.25 * h)), min(width, round(x1 + 0.25 * h))
    sy0, sy1 = max(0, round(max(top_limit, y0 - 0.14 * h))), min(height, round(min(bot_limit, y1 + 0.14 * h)))
    if sy1 <= sy0:
        sy0, sy1 = max(0, round(y0)), min(height, round(y1))
    if sx1 <= sx0:
        sx0, sx1 = max(0, round(x0)), min(width, round(x1))
    return sx0, sy0, sx1, sy1


def line_crop(gray: np.ndarray, b: Box, neighbors: list[Box] | None = None) -> np.ndarray:
    """Line crop with training-matched margins, clamped vertically against overlapping neighbor lines."""
    return padded_crop(gray, b, crop_bounds(gray.shape, b, neighbors))


def padded_crop(gray: np.ndarray, b: Box, bounds: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = b
    h = max(4.0, y1 - y0)
    sx0, sy0, sx1, sy1 = bounds
    crop = gray[sy0:sy1, sx0:sx1]
    if not crop.size:
        return crop

    pad_t = max(0, sy0 - round(y0 - 0.18 * h))
    pad_b = max(0, round(y1 + 0.18 * h) - sy1)
    pad_l = max(0, sx0 - round(x0 - 0.35 * h))
    pad_r = max(0, round(x1 + 0.35 * h) - sx1)
    if pad_t or pad_b or pad_l or pad_r:
        paper = int(np.percentile(crop, 90))
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=paper)
    return crop


def midpoint_strip(
    gray: np.ndarray, box: Box, above: Box, below: Box, excluded: list[Box]
) -> tuple[np.ndarray, int, int] | None:
    """An unpadded row and its vertical extent for checking competing detections."""
    y = center(box)[1]
    top, bottom = (round((y + center(other)[1]) / 2) for other in (above, below))
    left, right = round(box[0]), round(box[2])
    if any(intersection_area((left, top, right, bottom), region) for region in excluded):
        return None
    crop = gray[top:bottom, left:right]
    return (crop, top, bottom) if crop.size else None
