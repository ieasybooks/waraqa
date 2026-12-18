"""Reread printed Arabic lines in a leveled copy of the page."""

from __future__ import annotations

import math
from statistics import median

import cv2
import numpy as np

from ..alphabet import ARABIC_LETTER_RE
from ..ocr import Recognition, Waraqa
from .geometry import Box, box_height, box_width, intersection_area
from .line_crop import crop_bounds, padded_crop
from .page import Page
from .prose import DIGITS, PROSE_ROLES, is_prose, preserves_numbers
from .roles import Role
from .text_lines import PageLines, axis_box

MIN_GAIN = 0.035
ROLES = PROSE_ROLES | {Role.FOOTNOTE}
PUNCTUATION = frozenset("،؛؟,;:!?.…-–—'“”«»()[]\"")


def _angle(quad: np.ndarray) -> float:
    a, b, c, d = quad.astype(float)
    dx, dy = (b - a) + (c - d)
    return math.degrees(math.atan2(dy, dx))


def page_skew(rows: PageLines, width: int) -> float:
    """Require consistent slope across broad page lines before trying a second reading."""
    if not rows.quads:
        return 0.0
    angles = [
        _angle(quad)
        for box, quad in zip(rows.boxes, rows.quads, strict=True)
        if box_width(box) > max(0.3 * width, 3 * box_height(box))
    ]
    if len(angles) < 5:
        return 0.0
    slope = median(angles)
    agreeing = sum(abs(a - slope) < 0.65 for a in angles)
    if agreeing < max(5, 0.8 * len(angles)) or not 0.8 <= abs(slope) <= 9:
        return 0.0
    return slope


def _letters(text: str) -> int:
    if not is_prose(text):
        return 0
    n = 0
    for ch in text:
        if ARABIC_LETTER_RE.fullmatch(ch):
            n += 1
        elif not (ch.isspace() or ch in PUNCTUATION or ch in DIGITS or ch in "ـٰ" or "\u064b" <= ch <= "\u065f"):
            return 0
    return n


def _level(gray: np.ndarray, slope: float, quads: list[np.ndarray], excluded: list[Box]):
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), slope, 1)
    size = np.abs(matrix[:, :2]) @ [width, height]
    matrix[:, 2] += (size - [width, height]) / 2
    leveled = cv2.warpAffine(gray, matrix, tuple(map(math.ceil, size)), borderValue=255)

    def transform(points):
        return axis_box(np.asarray(points) @ matrix[:, :2].T + matrix[:, 2])

    boxes = [transform(quad) for quad in quads]
    blocked = [transform([(x, y), (x, b), (r, y), (r, b)]) for x, y, r, b in excluded]
    return leveled, boxes, blocked


def retry_deskewed_lines(
    page: Page,
    reader: Waraqa,
    gray: np.ndarray,
    rows: PageLines,
    primary: list[Recognition],
    excluded: list[Box],
    slope: float,
) -> None:
    """Keep the visual page frame, reading order and roles from the initial analysis."""
    protected = {i for pair in page.pairs + page.entries for i in pair}
    eligible = {}
    for i, (box, quad, original) in enumerate(zip(rows.boxes, rows.quads, primary, strict=True)):
        line = page.lines[i]
        if (
            i in protected
            or original.confidence + MIN_GAIN > 1.0
            or line.role not in ROLES
            # A numbered footer can also be classified as a footnote.
            or (line.role == Role.FOOTNOTE and not DIGITS.isdisjoint(original.text))
            or line.reader != "waraqa"
            or line.box != tuple(map(round, box))
            or line.text != original.text
            or line.visual != original.visual
            or box_width(box) <= 3 * box_height(box)
            or abs(_angle(quad) - slope) >= 0.8
            or (letters := _letters(original.text)) < 3
            or any(intersection_area(box, region) for region in excluded)
        ):
            continue
        if excluded:
            source = crop_bounds(gray.shape, box, rows.boxes)
            if any(intersection_area(source, region) for region in excluded):
                continue
        eligible[i] = max(4, letters)
    if not eligible:
        return

    leveled, boxes, blocked = _level(gray, slope, rows.quads, excluded)
    attempts = {}
    for i in eligible:
        bounds = crop_bounds(leveled.shape, boxes[i], boxes)
        x, y, right, bottom = bounds
        # Interpolation and rounding can bring protected ink just outside the source rectangle into the crop.
        if any(intersection_area((x - 2, y - 2, right + 2, bottom + 2), region) for region in blocked):
            continue
        crop = padded_crop(leveled, boxes[i], bounds)
        if crop.size:
            attempts[i] = crop
    if attempts:
        reads = reader.recognize(list(attempts.values()), crop=False, split=False)
        for i, reading in zip(attempts, reads, strict=True):
            if (
                reading.confidence >= max(0.60, primary[i].confidence + MIN_GAIN)
                and _letters(reading.text) >= eligible[i]
                and preserves_numbers(primary[i], reading)
            ):
                page.lines[i].text, page.lines[i].visual = reading.text, reading.visual
