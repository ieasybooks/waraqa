"""Find isolated horizontal marks missed by the text detector in ruled tables."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from statistics import median

import cv2
import numpy as np

from ..ocr import Recognition, Waraqa
from .geometry import Box, center, contains_center, intersection_area
from .line_crop import line_crop
from .table_rules import MIN_CONTRAST
from .table_structure import Opening, printed_grid
from .tables import TableMark

DASHES = ("-", "–", "—")


def _peer_band(gray: np.ndarray, cell: Opening, threshold: float, text: str) -> tuple[float, float, bool] | None:
    x, y, right, bottom = cell.box
    ink = (gray[y:bottom, x:right] <= threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = stats[:, cv2.CC_STAT_AREA] > 3
    # A step in the border can dominate a word's horizontal projection.
    keep[labels[[0, -1], :]] = False
    keep[labels[:, [0, -1]]] = False
    keep[0] = False
    profile = keep[labels].sum(axis=1)
    rows = np.flatnonzero(profile)
    if not len(rows):
        return None
    # A low separator can look like an extra numeral. A numeric reference
    # needs one component per digit, each contributing one baseline vote.
    text = text.strip()
    digits = text.isdecimal()
    if digits:
        if keep.sum() != len(text):
            return None
        base = y + median(int(t + h - 1) for _, t, _, h, _ in stats[keep])
    else:
        base = y + int(profile.argmax())
    top = y + int(rows[0])
    inset = 0.2 * (base - top)
    return top + inset, base - inset, digits


def _candidate(
    gray: np.ndarray, cell: Opening, threshold: float, typical: float, baseline: float
) -> tuple[Box, int, int] | None:
    left, top, right, bottom = cell.box
    pixels = gray[top:bottom, left:right]
    if np.ptp(pixels) < MIN_CONTRAST:
        return None
    stats = cv2.connectedComponentsWithStats((pixels <= threshold).astype(np.uint8))[2]
    parts = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 3]
    if len(parts) != 1:
        return None
    x, y, w, h, area = map(int, parts[0])
    width = right - left
    height = bottom - top
    if w < max(6, 4 * h) or area < 0.75 * w * h or w > width / 3:
        return None
    if min(x, width - x - w) < max(4, 0.04 * width) or min(y, height - y - h) < 0.15 * height:
        return None
    cy = top + y + h / 2
    if w > 0.65 * typical or abs(cy - baseline) > 0.25 * typical:
        return None
    half = max(0.8 * w, 0.35 * typical) / 2
    box = left + x, max(top, cy - half), left + x + w, min(bottom, cy + half)
    return box, top + y, top + y + h - 1


def dash_candidates(
    gray: np.ndarray, tables: Sequence[Box], boxes: list[Box], texts: list[str]
) -> Iterator[tuple[TableMark, np.ndarray]]:
    for table in tables:
        grid = printed_grid(gray, table)
        if not grid:
            continue
        dividers = [(left[1] + right[0]) / 2 for left, right in zip(grid.columns, grid.columns[1:])]
        for row in grid.rows:
            if len(row) < 3:
                continue
            top, bottom = row[0].box[1], row[0].box[3]
            nearby = [i for i, box in enumerate(boxes) if top <= center(box)[1] <= bottom]
            peers = []
            empty = []
            for cell in row:
                hits = [i for i in nearby if contains_center(cell.box, boxes[i])]
                if not hits:
                    empty.append(cell)
                elif len(hits) == 1:
                    # A detected dash occupies its cell but has no text baseline.
                    text = texts[hits[0]].strip()
                    if text and text not in DASHES:
                        peers.append((cell, hits[0]))
            if len(peers) < 2:
                continue
            typical = median(boxes[i][3] - boxes[i][1] for _, i in peers)
            baseline = median(center(boxes[i])[1] for _, i in peers)
            bands = None
            for cell in empty:
                candidate = _candidate(gray, cell, grid.threshold, typical, baseline)
                if not candidate:
                    continue
                b, first, last = candidate
                if not contains_center(table, b) or sum(contains_center(t, b) for t in tables) != 1:
                    continue
                # Asset assignment uses the raw box, page roles use the rounded one.
                if not contains_center(table, tuple(map(round, b))) or any(
                    intersection_area(b, other) for other in boxes
                ):
                    continue
                if bands is None:
                    bands = {i: band for peer, i in peers if (band := _peer_band(gray, peer, grid.threshold, texts[i]))}
                    # Descending curves can outweigh the joining strokes in
                    # short Arabic words. Require an independent numeric reference.
                    if len(bands) < 2 or not any(digits for _, _, digits in bands.values()):
                        break
                # A clipped crop can lift a low mark. The entire stroke must
                # fit the band of every usable peer on its row.
                if not all(lo < first and last < hi for lo, hi, _ in bands.values()):
                    continue
                x, y, right, end = cell.box
                local = b[0] - x, b[1] - y, b[2] - x, b[3] - y
                bordering = tuple(
                    dividers[i] for i in (cell.col - 1, cell.col + cell.colspan - 1) if 0 <= i < len(dividers)
                )
                yield TableMark(b, tuple(bands), bordering, (y, end)), line_crop(gray[y:end, x:right], local)


def read_dashes(
    reader: Waraqa, gray: np.ndarray, tables: Sequence[Box], boxes: list[Box], texts: list[str]
) -> list[tuple[TableMark, Recognition]]:
    candidates = list(dash_candidates(gray, tables, boxes, texts))
    if not candidates:
        return []
    readings = reader.recognize([crop for _, crop in candidates], crop=False, split=False)
    return [
        (mark, r) for (mark, _), r in zip(candidates, readings, strict=True) if r.text in DASHES and r.confidence >= 0.4
    ]


def local_marks(marks: dict[int, TableMark], inside: list[int]) -> dict[int, TableMark]:
    """Convert page line IDs to the table-local IDs used for geometric fallback."""
    local = {i: j for j, i in enumerate(inside)}
    return {
        local[i]: replace(mark, peers=tuple(local[p] for p in mark.peers if p in local))
        for i, mark in marks.items()
        if i in local
    }
