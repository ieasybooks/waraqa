"""Check a predicted table against closed, upright cells on the page."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median_low
from typing import NamedTuple

import cv2
import numpy as np

from .geometry import Box, area, center, contains_center
from .table_rules import MIN_CONTRAST, PAD, table_crop
from .tables import Cell

Interior = tuple[int, int, int, int]

# Treat even faint traces on 8-bit paper as possible dividers.
PAPER_TOLERANCE = 6
DOTTED_COVERAGE = 0.2
BROKEN_COVERAGE = 0.25
SOLID_COVERAGE = 0.6
# Fractional spacing and antialiasing can shift either edge of a printed dot.
PITCH_TOLERANCE = 1.5


@dataclass(frozen=True)
class Opening:
    box: Interior
    row: int
    col: int
    colspan: int


@dataclass
class PrintedGrid:
    rows: list[list[Opening]]
    columns: list[tuple[int, int]]
    threshold: float


def _openings(paper: np.ndarray, ox: int, oy: int) -> list[Interior]:
    height, width = paper.shape
    found = []
    for x, y, w, h, pixels in cv2.connectedComponentsWithStats(paper)[2][1:]:
        left, top, right, bottom = int(x), int(y), int(x + w), int(y + h)
        if left == 0 or top == 0 or right == width or bottom == height:
            continue
        if min(w, h) < 25 or pixels < 0.65 * w * h:
            continue
        # Openings in glyphs and paper connected around a broken corner
        # must not supply any of the four sides of a cell.
        if paper[top - 1 : bottom + 1, [left - 1, right]].any() or paper[[top - 1, bottom], left:right].any():
            return []
        found.append((left + ox, top + oy, right + ox, bottom + oy))
    return found


def _spaced(bands: list[tuple[int, int]]) -> bool:
    return all(
        0 < following - end <= min(end - start, stop - following) / 4
        for (start, end), (following, stop) in zip(bands, bands[1:])
    )


def printed_grid(gray: np.ndarray, box: Sequence[float]) -> PrintedGrid | None:
    """Require a full tiling with a reference row showing every column boundary."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or len(box) != 4 or not all(map(math.isfinite, box)) or not area(box):
        return None
    crop, x, y = table_crop(gray, box)
    if not crop.size or np.ptp(crop) < MIN_CONTRAST:
        return None
    threshold, paper = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    grouped = defaultdict(list)
    for left, top, right, bottom in _openings(paper, x, y):
        grouped[top, bottom].append((left, right))
    bands = sorted(grouped)
    if len(bands) < 2 or not _spaced(bands):
        return None
    columns = sorted(max(grouped.values(), key=len))
    if len(columns) < 2 or not _spaced(columns):
        return None
    bounds = (columns[0][0], bands[0][0], columns[-1][1], bands[-1][1])
    if any(abs(a - b) > PAD for a, b in zip(box, bounds)):
        return None
    rows = []
    for r, (top, bottom) in enumerate(bands):
        row = []
        col = 0
        for left, right in sorted(grouped[top, bottom]):
            if col >= len(columns) or columns[col][0] != left:
                return None
            width = 1 if columns[col][1] == right else 2
            if col + width > len(columns) or columns[col + width - 1][1] != right:
                return None
            row.append(Opening((left, top, right, bottom), r, col, width))
            col += width
        if col != len(columns):
            return None
        rows.append(row)
    return PrintedGrid(rows, columns, threshold)


def _crossing_label(ink: np.ndarray, start: int, stop: int, trace: np.ndarray) -> bool:
    # Allow the antialiased fringe of a glyph, but no separate faint stroke.
    nearby = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    if np.any(trace & (nearby[:, start:stop] == 0)):
        return False

    # A curved stroke may cross the divider without filling a single scanline.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    crossing = False
    for label in np.unique(labels[:, start:stop]):
        if label == 0:
            continue
        x, _, w, h, _ = stats[label]
        if x < start and x + w > stop:
            crossing = True
        elif h > max(w, stop - start):
            return False
    if not crossing:
        return False

    # A divider stub touching the label is part of the same component.
    strip = ink[:, start:stop].astype(bool)
    isolated = strip[:, 1:-1].any(axis=1) & ~strip[:, 0] & ~strip[:, -1]
    ends = np.flatnonzero(np.r_[True, ~isolated, True])
    longest_run = np.diff(ends).max() - 1
    divider_width = stop - start - 4  # two pixels of paper on each side
    return bool(longest_run <= max(4, divider_width + 1))


def _clear_join(gray: np.ndarray, grid: PrintedGrid, cell: Opening, lines: Sequence[Box]) -> bool:
    x0, y0, x1, y1 = cell.box
    left, right = grid.columns[cell.col][1], grid.columns[cell.col + 1][0]
    mid = (left + right) / 2
    for r in (cell.row - 1, cell.row + 1):
        if 0 <= r < len(grid.rows) and not any(c.col == cell.col + 1 for c in grid.rows[r]):
            return False
    content = [b for b in lines if contains_center(cell.box, b)]
    if not content or len({center(b)[0] < mid for b in content}) > 1:
        return False
    # A faint or interrupted divider can disappear at the Otsu threshold.
    # Compare its path with local paper, including both T junctions.
    interior = gray[y0:y1, x0:x1]
    start, stop = left - x0 - 2, right - x0 + 2
    strip = interior[:, start:stop]
    paper = np.percentile(interior, 90, axis=1)
    trace = (strip < paper[:, None] - PAPER_TOLERANCE) | (strip <= grid.threshold)
    if not trace.any():
        return True
    if len(content) != 1:
        return False
    b = content[0]
    if not b[0] < left - 2 < right + 2 < b[2]:
        return False
    # A centered label may cross the absent divider. Require clear paper
    # between that ink and each junction, and reject vertical remnants.
    ys = np.flatnonzero(trace.any(axis=1))
    margin = max(2 * (right - left), 0.1 * len(trace))
    if ys[0] < margin or len(trace) - 1 - ys[-1] < margin or ys[-1] - ys[0] > 0.5 * len(trace):
        return False
    if not b[1] <= ys[0] + y0 <= ys[-1] + y0 <= b[3]:
        return False
    return _crossing_label((interior <= grid.threshold).astype(np.uint8), start, stop, trace)


class _Dot(NamedTuple):
    center: float
    width: int
    top: int
    height: int
    label: int
    contrast: float

    @property
    def mid(self) -> int:
        return self.top + (self.height - 1) // 2

    def clipped(self, width: int) -> bool:
        return min(self.center, width - self.center) == self.width / 2


@dataclass
class _Dots:
    left: int
    labels: np.ndarray
    bands: dict[int, list[_Dot]]
    lines: dict[tuple[int, float], list[_Dot]]


def _measure_dots(dots: list[_Dot], width: int) -> tuple[list[float], int]:
    centers = [d.center for d in dots]
    if not (dots[0].clipped(width) or dots[-1].clipped(width)):
        return centers, median_low([d.width for d in dots])

    # Clipping affects width only. Use the interior dots as a reference,
    # but never move a measured center beyond the spacing tolerance.
    typical = median_low([d.width for d in dots[1:-1]])
    height = median_low([d.height for d in dots[1:-1]])
    for i, sign in ((0, -1), (-1, 1)):
        dot = dots[i]
        shift = (typical - dot.width) / 2
        if dot.clipped(width) and 0 < shift <= PITCH_TOLERANCE and dot.height == height:
            centers[i] += sign * shift
    return centers, typical


def _dotted_lines(dark: np.ndarray, contrast: np.ndarray, left: int) -> _Dots:
    """Keep isolated dots and verified (scanline, pitch) pairs for one opening."""
    height, width = dark.shape
    # Short runs across a scanline can be the stems of an entire line of text.
    # Measure isolated dots before the text detector's padding hides them.
    bands = defaultdict(list)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if h > max(4, height // 18) or w > max(6, height // 12) or h > max(3, 2 * w):
            continue
        peak = float(contrast[y : y + h, x : x + w].max())
        dot = _Dot(float(x + w / 2), int(w), int(y), int(h), label, peak)
        for row in range(dot.mid - 1, dot.mid + 2):
            bands[row].append(dot)
    found = {}
    for band, group in bands.items():
        if len(group) < 3:
            continue
        dots = sorted(group)
        centers, dot_width = _measure_dots(dots, width)
        span = centers[-1] - centers[0]
        if span < width / 2:
            continue
        steps = np.diff(centers)
        pitch = median_low(steps)
        if pitch > max(16, height / 3) or 2 * dot_width >= pitch:
            continue
        row = median_low([d.mid for d in dots])
        # Dots by the divider can touch the top or bottom of a label.
        # A stem before a run of Arabic-Indic zeros extends both ways.
        margin = 1.5 * pitch + PITCH_TOLERANCE
        if max(centers[0], width - centers[-1]) > margin:
            top = stats[labels[row], cv2.CC_STAT_TOP]
            bottom = top + stats[labels[row], cv2.CC_STAT_HEIGHT] - 1
            ends = np.flatnonzero(dark[row] & ((top >= row - 1) | (bottom <= row + 1)))
            if not ends.size or max(ends[0], width - 1 - ends[-1]) > margin:
                continue
        # A touching label can absorb several dots into one component.
        # Verify the pitch on isolated dots and the gaps on the ink itself.
        direct = np.abs(steps - pitch) <= PITCH_TOLERANCE
        if np.count_nonzero(direct) * 2 <= len(steps) or 2 * len(steps) * pitch < span:
            continue
        limit = 3 * pitch + PITCH_TOLERANCE
        gaps = steps[steps > limit]
        if gaps.size:
            # Use the fractional spacing across a label. Repeating the
            # rounded pitch compounds its error over several missing dots.
            spacing = steps[direct].mean()
            if np.any(np.abs(gaps - np.rint(gaps / spacing) * spacing) > PITCH_TOLERANCE):
                continue
            # Retain both ends of each gap even when dots straddle scanlines.
            ink = np.flatnonzero(dark[row]) + 0.5
            support = np.union1d(centers, ink.clip(centers[0], centers[-1]))
            if np.diff(support).max() > limit:
                continue
        # Overlapping bands can verify the same rule. Prefer its own band
        # when fitting the pattern, so nearby letter dots cannot shift it.
        if band == row or (row, pitch) not in found:
            found[row, pitch] = dots
    return _Dots(left, labels, bands, found)


def _narrow_support(train: _Dots, neighbor: _Dots) -> bool:
    """A short pattern needs an independently verified rule in the next opening."""
    return any(_continues(train, neighbor, row, pitch) for row, pitch in train.lines)


def _continues(train: _Dots, neighbor: _Dots, row: int, pitch: float) -> bool:
    # Use the entire band. Picking a subset can turn label ink into a rule.
    short = neighbor.bands.get(row, [])
    if len(short) not in (1, 2):
        return False

    # Require two intervals between whole dots. A clipped edge speck
    # cannot turn one pair into evidence for a second pair.
    dots = train.lines[row, pitch]
    span = train.labels.shape[1]
    whole = [d for d in dots if not d.clipped(span)]
    if len(whole) < 3:
        return False
    centers = np.array([d.center for d in whole])
    steps = np.diff(centers)
    direct = np.abs(steps - pitch) <= PITCH_TOLERANCE
    if not direct.any():
        return False
    # A gap between runs cannot determine the spacing of a pair.
    spacing = steps[direct].mean()
    width = neighbor.labels.shape[1]
    if width >= (len(short) + 1) * spacing:
        return False
    on_left = neighbor.left < train.left
    reach = dots[0].center if on_left else span - dots[-1].center
    if reach > spacing + PITCH_TOLERANCE:
        return False

    # Reject a neighboring numeral or stroke crossing the dots, such as ١٠.
    top = min(row, *(d.top for d in short))
    bottom = max(row + 1, *(d.top + d.height for d in short))
    ink = neighbor.labels[top:bottom]
    if not np.isin(ink, [0, *(d.label for d in short)]).all():
        return False
    # Clipping can make a dot fainter. A much darker mark such as a
    # printed ٠ provides no support for a faint leader in the next cell.
    if max(d.contrast for d in short) > 2 * median_low([d.contrast for d in whole]):
        return False
    dw = median_low([d.width for d in whole])
    dh = median_low([d.height for d in whole])
    if len(short) == 2:
        for d in short:
            if abs(d.height - dh) > 1 or d.width > dw + 1 or (d.width < dw - 1 and not d.clipped(width)):
                return False
        # A divider can restart the pattern. Require consecutive dots and
        # account for any part of an edge dot lost to the trimmed fringe.
        first, last = sorted(short)
        shift = sum(max(0, dw - d.width) / 2 for d in short if d.clipped(width))
        gap = last.center - first.center
        return bool(
            abs(gap + shift - spacing) <= PITCH_TOLERANCE
            and max(first.center, width - last.center) <= spacing + PITCH_TOLERANCE
        )

    dot = short[0]
    # Allow a pixel of raster uncertainty in total. A small ٠ can be a
    # pixel larger in both dimensions and align exactly with the rule.
    if dot.clipped(width) or abs(dot.width - dw) + abs(dot.height - dh) > 1:
        return False
    if direct.sum() < max(4, 0.75 * len(steps)):
        return False
    # Fit the regular run, counting positions lost to text.
    # Its continuation must predict only this one visible position.
    slots = np.r_[0, np.cumsum(np.maximum(1, np.rint(steps / spacing)))]
    spacing, origin = np.polyfit(slots, centers, 1)
    if np.max(np.abs(centers - (origin + slots * spacing))) > 1:
        return False
    offset = train.left + origin - neighbor.left
    slot = round((dot.center - offset) / spacing)
    predicted = offset + slot * spacing
    return bool(
        abs(predicted - dot.center) <= 1
        and max(predicted, width - predicted) < spacing + 1
        and (slot >= -2 if on_left else slot <= slots[-1] + 2)
    )


def _has_separator(gray: np.ndarray, row: list[Opening], lines: list[Box]) -> bool:
    # Printed openings in this row share a top and run from left to right.
    previous = None
    for cell, line in zip(row, lines):
        x, y, right, bottom = cell.box
        # Ignore a one-pixel fringe of antialiased rule ink on all four sides.
        pixels = gray[y + 1 : bottom - 1, x + 1 : right - 1]
        contrast = np.percentile(pixels, 90) - pixels
        dark = contrast > PAPER_TOLERANCE
        if _divider_ink(dark, cell, line):
            return True
        dotted = _dotted_lines(dark, contrast, x + 1)
        if previous is not None:
            if any(
                abs(a - b) <= 1 and abs(pa - pb) <= PITCH_TOLERANCE
                for a, pa in previous.lines
                for b, pb in dotted.lines
            ):
                return True
            if _narrow_support(previous, dotted) or _narrow_support(dotted, previous):
                return True
        previous = dotted
    return False


def _divider_ink(dark: np.ndarray, cell: Opening, line: Box) -> bool:
    x, y, right, _ = cell.box
    height, width = dark.shape

    # A wide text box can hide a dotted rule. Allow a dash gap at each
    # junction, scaled by row height so wide labels keep their padding.
    edge = min(width // 5, 1 + math.ceil(height / 8))
    spans = dark[:, :edge].any(axis=1) & dark[:, -edge:].any(axis=1)
    # Measure the stroke against the full opening, without counting fringe ink.
    ink = dark.sum(axis=1)
    coverage = ink / (right - x)
    if np.any(spans & (coverage >= DOTTED_COVERAGE)) or np.any(coverage > SOLID_COVERAGE):
        return True

    # Count partially obscured strokes against the exposed paper, with
    # a minimum sample so that a single speck in a sliver cannot qualify.
    x, y = x + 1, y + 1
    left = max(0, math.floor(line[0]) - x)
    end = min(width, math.ceil(line[2]) - x)
    band = slice(max(0, math.floor(line[1]) - y), math.ceil(line[3]) - y)
    ink[band] -= dark[band, left:end].sum(axis=1)
    exposed = np.full(len(dark), width)
    exposed[band] = max(width // 5, width - (end - left))
    return bool(np.any(ink >= BROKEN_COVERAGE * exposed))


def _one_band_per_row(gray: np.ndarray, grid: PrintedGrid, lines: Sequence[Box]) -> bool:
    heights = [row[0].box[3] - row[0].box[1] for row in grid.rows]
    # Averaging the middle pair would hide a doubled interval on a two-row grid.
    if max(heights) > 1.6 * median_low(heights) or len(lines) != len(grid.rows) * len(grid.columns):
        return False
    by_y = sorted(lines, key=lambda b: center(b)[1])
    for i, row in enumerate(grid.rows):
        n = len(grid.columns)
        if len(row) != n:
            return False
        occupied = sorted(by_y[i * n : (i + 1) * n], key=lambda b: center(b)[0])
        if not all(area(b) and contains_center(c.box, b) for c, b in zip(row, occupied)):
            return False
        overlap = min(b[3] for b in occupied) - max(b[1] for b in occupied)
        if overlap < 0.25 * min(b[3] - b[1] for b in occupied):
            return False
        if _has_separator(gray, row, occupied):
            return False
    return True


def reconcile_cells(cells: list[Cell], gray: np.ndarray, box: Sequence[float], lines: Sequence[Box]) -> list[Cell]:
    """Repair only a missing pairwise colspan or one extra predicted row."""
    if not cells or any(
        c.rowspan != 1 or c.colspan != 1 or not area(c.box) or not all(map(math.isfinite, c.box)) for c in cells
    ):
        return cells
    rows = max(c.row for c in cells) + 1
    cols = max(c.col for c in cells) + 1
    if rows < 2 or cols < 2 or len(cells) != rows * cols or len({(c.row, c.col) for c in cells}) != len(cells):
        return cells
    grid = printed_grid(gray, box)
    if not grid or cols != len(grid.columns) or rows - len(grid.rows) not in (0, 1):
        return cells
    for c in cells:
        if c.col < 0 or c.row < 0:
            return cells
        x, y = center(c.box)
        if not grid.columns[c.col][0] < x < grid.columns[c.col][1]:
            return cells
        # With one surplus prediction the matching row can be one earlier.
        first = max(0, c.row - (rows - len(grid.rows)))
        last = min(c.row, len(grid.rows) - 1)
        if not grid.rows[first][0].box[1] < y < grid.rows[last][0].box[3]:
            return cells
    if rows > len(grid.rows):
        if not _one_band_per_row(gray, grid, lines):
            return cells
    else:
        joins = [c for row in grid.rows for c in row if c.colspan > 1]
        if not joins or not all(_clear_join(gray, grid, c, lines) for c in joins):
            return cells
    return [Cell(c.box, c.row, c.col, colspan=c.colspan) for row in grid.rows for c in row]
