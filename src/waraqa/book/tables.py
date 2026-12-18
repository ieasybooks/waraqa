"""Table -> rows of cells (right to left).

Uses PaddleOCR's SLANet+ ONNX table structure model (Apache-2.0) to predict the visual cell grid,
then populates each cell with Waraqa's recognized Arabic text lines.
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .._onnx import Device, session
from .geometry import Box, area, center, intersection_area
from .table_rules import Rules, detect_rules, table_crop

log = logging.getLogger(__name__)

SIZE = 488
# Bound output for malformed spans without allocating up to a model-provided row ID.
MAX_IMPLICIT_ROWS = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TD = {"<td>", "<td", "<td></td>"}


@dataclass
class Cell:
    box: tuple[float, float, float, float]
    row: int
    col: int  # left to right, as given by SLANet+
    rowspan: int = 1
    colspan: int = 1

    @property
    def row_end(self) -> int:
        return self.row + max(1, self.rowspan)

    @property
    def col_end(self) -> int:
        return self.col + max(1, self.colspan)


@dataclass
class Table:
    rows: list[list[str]]  # right to left
    spans: list[list[tuple[int, int]]]


class TableModel:
    def __init__(self, model_path: str | Path, threads: int | None = None, *, device: Device = "cpu") -> None:
        self.session = session(model_path, threads, device=device)
        chars = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        if "<td></td>" not in chars:
            chars.append("<td></td>")
        if "<td>" in chars:
            chars.remove("<td>")
        self.tokens = ["sos", *chars, "eos"]
        self.input = self.session.get_inputs()[0].name

    def cells(self, gray: np.ndarray, box: Sequence[float]) -> list[Cell]:
        crop, x0, y0 = table_crop(gray, box)
        if crop.size == 0:
            return []
        h, w = crop.shape[:2]
        ratio = SIZE / max(h, w)
        small = cv2.resize(crop, (max(1, int(w * ratio)), max(1, int(h * ratio))))
        rgb = np.repeat(small[:, :, None], 3, axis=2) if small.ndim == 2 else small
        x = np.zeros((SIZE, SIZE, 3), np.float32)
        x[: rgb.shape[0], : rgb.shape[1]] = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        outputs = self.session.run(None, {self.input: x.transpose(2, 0, 1)[None]})
        probs = next(o for o in outputs if o.shape[-1] == len(self.tokens))
        boxes = next(o for o in outputs if o is not probs)
        return _decode(self.tokens, probs[0], boxes[0], max(h, w), x0, y0)


def _decode(tokens: list[str], probs: np.ndarray, boxes: np.ndarray, side: float, x0: float, y0: float) -> list[Cell]:
    seq: list[tuple[str, np.ndarray]] = []
    for k, t in enumerate(probs.argmax(axis=1)):
        token = tokens[int(t)]
        if token == "eos" and k > 0:
            break
        if token not in ("sos", "eos"):
            seq.append((token, boxes[k]))
    cells: list[Cell] = []
    taken: set[tuple[int, int]] = set()
    row, col, i = 0, 0, 0
    while i < len(seq):
        token, b = seq[i]
        if token == "<tr>":
            col = 0
        elif token == "</tr>":
            row += 1
        elif token in TD:
            rowspan = colspan = 1
            if token == "<td":
                while i + 1 < len(seq) and not seq[i + 1][0].startswith(">"):
                    i += 1
                    attr = seq[i][0]
                    if "colspan=" in attr:
                        colspan = _int(attr)
                    elif "rowspan=" in attr:
                        rowspan = _int(attr)
            while (row, col) in taken:
                col += 1
            q = np.asarray(b, np.float32).reshape(-1, 2) * side
            if np.any(q):
                cells.append(
                    Cell(
                        (
                            float(q[:, 0].min() + x0),
                            float(q[:, 1].min() + y0),
                            float(q[:, 0].max() + x0),
                            float(q[:, 1].max() + y0),
                        ),
                        row,
                        col,
                        rowspan,
                        colspan,
                    )
                )
            taken |= {(r, c) for r in range(row, row + rowspan) for c in range(col, col + colspan)}
            col += colspan
        i += 1
    return cells


def _int(attr: str) -> int:
    digits = "".join(ch for ch in attr if ch.isdigit())
    return max(1, int(digits)) if digits else 1


def _axis_fit(start: float, end: float, lo: float, hi: float) -> tuple[float, float]:
    """Signed overlap ranks disjoint intervals by their nearest edges."""
    return min(end, hi) - max(start, lo), -abs(start + end - lo - hi)


class _Grid:
    """Cell starts determine output order. Cells covering a row determine eligibility."""

    def __init__(
        self,
        cells: Sequence[Cell],
        lines: Sequence[Sequence[float]],
        gray: np.ndarray | None,
        table_box: Sequence[float] | None,
    ) -> None:
        self.cells = cells
        self.horizontal: Rules | None = None
        self.vertical: Rules | None = None
        self.starts: dict[int, list[int]] = {}
        for k, cell in enumerate(cells):
            self.starts.setdefault(cell.row, []).append(k)
        for indices in self.starts.values():
            indices.sort(key=lambda k: -cells[k].col)
        self.rows = sorted(self.starts)
        self.covering: dict[int, list[int]] = {r: [] for r in self.rows}
        for k, cell in enumerate(cells):
            first = bisect_left(self.rows, cell.row)
            last = bisect_left(self.rows, cell.row_end)
            for r in self.rows[first:last]:
                self.covering[r].append(k)

        self.bounds = {}
        for r, indices in self.starts.items():
            single = [k for k in indices if cells[k].rowspan <= 1]
            boxes = [cells[k].box for k in single or indices]
            self.bounds[r] = min(b[1] for b in boxes), max(b[3] for b in boxes)

        self.output_rows: Sequence[int] = self.rows
        bottom = max(c.row_end for c in cells)
        missing = bottom - self.rows[0] - len(self.rows)
        if not self._complete(bottom):
            return
        # A completely spanned row needs an empty <tr> to keep exporters aligned.
        if 0 < missing <= MAX_IMPLICIT_ROWS:
            self.output_rows = range(self.rows[0], bottom)
        if (
            gray is None
            or table_box is None
            or any(not all(map(math.isfinite, c.box)) or not area(c.box) for c in cells)
        ):
            return
        self.horizontal, self.vertical = detect_rules(
            gray,
            table_box,
            lines,
            [(c.row, c.row_end, center(c.box)) for c in cells],
            [(c.col, c.col_end, center(c.box)) for c in cells],
        )

    def _complete(self, bottom: int) -> bool:
        """Verify a rectangular tiling without expanding arbitrary IDs or spans."""
        left = min(c.col for c in self.cells)
        right = max(c.col_end for c in self.cells)
        if self.rows[0] < 0 or left < 0 or any(c.rowspan < 1 or c.colspan < 1 for c in self.cells):
            return False
        for row, stop in zip(self.rows, [*self.rows[1:], bottom]):
            col = left
            for k in sorted(self.covering[row], key=lambda k: self.cells[k].col):
                c = self.cells[k]
                if c.col != col or c.row_end < stop:
                    return False
                col = c.col_end
            if col != right:
                return False
        return True

    def assign(self, line: Sequence[float]) -> int:
        x0, y0, x1, y1 = line
        point = center(line)
        row = self.horizontal.slot(point) if self.horizontal else None
        col = self.vertical.slot(point) if self.vertical else None
        # A vertical rule constrains the column only. Even a reliable column
        # can have much shorter predictions than the rest of the row.
        if row is None:
            row = max(self.rows, key=lambda r: _axis_fit(y0, y1, *self.bounds[r]))
            in_row = self.covering[row]
            candidates: Sequence[int] = range(len(self.cells))
        else:
            # A row with no starts in a complete grid is covered by the same
            # cells as the preceding row.
            in_row = self.covering[self.rows[bisect_right(self.rows, row) - 1]]
            candidates = in_row
        if col is not None:
            column = [k for k in candidates if self.cells[k].col <= col < self.cells[k].col_end]
            for k in column:
                if self.cells[k].row <= row < self.cells[k].row_end:
                    return self._check_coverage(line, k, column)
        best = max(
            in_row, key=lambda k: (_axis_fit(x0, x1, self.cells[k].box[0], self.cells[k].box[2]), -self.cells[k].col)
        )
        return self._check_coverage(line, best, candidates)

    def _check_coverage(self, line: Sequence[float], best: int, candidates: Sequence[int]) -> int:
        if len(candidates) == 1:
            return best
        size = area(line)
        covered = intersection_area(line, self.cells[best].box)
        if covered >= size:
            return best
        x0, y0, x1, y1 = line
        full = []
        dominant = []
        for k in candidates:
            cell = self.cells[k]
            left, top, right, bottom = cell.box
            if top >= y1 or bottom <= y0 or left >= x1 or right <= x0:
                continue
            if top <= y0 and bottom >= y1 and left <= x0 and right >= x1:
                full.append(k)
            if covered < size / 2 and intersection_area(line, cell.box) > size / 2:
                dominant.append(k)
        if len(full) == 1:
            return full[0]
        # The row envelope deliberately excludes tall spanning cells. Their
        # own extent can be decisive even when a spill exceeds a small graze.
        if len(dominant) == 1:
            k = dominant[0]
            if covered < size / 10 or self.cells[k].rowspan > 1:
                return k
        return best


def grid_table(
    cells: Sequence[Cell],
    boxes: Sequence[Sequence[float]],
    texts: Sequence[str],
    *,
    gray: np.ndarray | None = None,
    table_box: Sequence[float] | None = None,
    table_id: str = "Table",
) -> Table | None:
    if len(boxes) != len(texts):
        raise ValueError("Expected one text per table line box")
    if len(cells) < 2:
        return None
    indices = [i for i, s in enumerate(texts) if s.strip()]
    if not indices:
        return None
    grid = _Grid(cells, [boxes[i] for i in indices], gray, table_box)
    got: dict[int, list[int]] = {}
    misses = 0
    for i in indices:
        k = grid.assign(boxes[i])
        got.setdefault(k, []).append(i)
        if not intersection_area(boxes[i], cells[k].box):
            misses += 1
            example = boxes[i], cells[k].row, cells[k].col
    if misses:
        log.warning(
            "%s: %d line(s) placed without overlap with their predicted cell (example %s, row %d, column %d)",
            table_id,
            misses,
            *example,
        )
    rows: list[list[str]] = []
    spans: list[list[tuple[int, int]]] = []
    for r in grid.output_rows:
        ks = grid.starts.get(r, [])
        rows.append([_join(got.get(k, []), boxes, texts, grid.horizontal) for k in ks])
        spans.append([(cells[k].rowspan, cells[k].colspan) for k in ks])
    if all(s == (1, 1) for row in spans for s in row):
        spans = []
    return Table(rows, spans)


def _same_column(a: Sequence[float], b: Sequence[float]) -> bool:
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap > 0 and 2 * overlap >= min(a[2] - a[0], b[2] - b[0])


def _alignment(a: Sequence[float], b: Sequence[float]) -> float:
    """How well two side-by-side fragments line up, allowing short marks beside tall words."""
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    if overlap <= 0 or _same_column(a, b):
        return 0.0
    ha, hb = a[3] - a[1], b[3] - b[1]
    short = min(ha, hb)
    if abs(a[1] + a[3] - b[1] - b[3]) >= short and overlap < 0.8 * short:
        return 0.0
    return overlap / max(ha, hb)


def _join(ids: list[int], boxes: Sequence[Sequence[float]], texts: Sequence[str], horizontal: Rules | None) -> str:
    if len(ids) < 2:
        return texts[ids[0]].strip() if ids else ""

    if horizontal and horizontal.rotation:
        projected = horizontal.rotation.text_boxes([boxes[i] for i in ids])
        if projected is not None:
            boxes = projected
            texts = [texts[i] for i in ids]
            ids = list(range(len(ids)))

    def cy(i: int) -> float:
        return (boxes[i][1] + boxes[i][3]) / 2

    def rtl(i: int) -> tuple[float, ...]:
        x0, y0, x1, y1 = boxes[i]
        return -x1, -x0, cy(i), y0, y1

    # Repeated horizontal positions distinguish stacked lines. Establish those
    # groups first, before attaching a fragment that could fit either line.
    def priority(i: int):
        stacked = sum(_same_column(boxes[i], boxes[j]) for j in ids)
        return -stacked, cy(i), rtl(i)

    groups: list[list[int]] = []
    for i in sorted(ids, key=priority):
        best, score = None, 0.0
        for group in groups:
            alignment = min(_alignment(boxes[i], boxes[j]) for j in group)
            if alignment > score:
                best, score = group, alignment
        if best is None:
            groups.append([i])
        else:
            best.append(i)

    def reading_order(group: list[int]):
        return sum(map(cy, group)) / len(group), min(boxes[i][1] for i in group), -max(boxes[i][2] for i in group)

    return " ".join(texts[i] for group in sorted(groups, key=reading_order) for i in sorted(group, key=rtl)).strip()


@dataclass(frozen=True)
class TableMark:
    """A recovered line with its verified peers, bordering dividers and printed row."""

    box: Box
    peers: tuple[int, ...]
    dividers: tuple[float, ...]
    band: tuple[float, float] | None = None  # Printed opening in page coordinates.


def table_cells(
    boxes: Sequence[Sequence[float]], texts: Sequence[str], *, marks: dict[int, TableMark] | None = None
) -> list[list[str]]:
    if not boxes:
        return []
    # A retry's box is sized for the reader. It cannot establish line height,
    # a column gap or the first line of a new row.
    marks = marks or {}
    original = [i for i in range(len(boxes)) if i not in marks]
    if not original and any(mark.band is None for mark in marks.values()):
        return table_cells(boxes, texts)
    hm = float(np.median([boxes[i][3] - boxes[i][1] for i in original])) if original else 0.0
    cuts = _column_cuts([boxes[i] for i in original], hm) if original else []
    xs, ys = zip(*(center(box) for box in boxes))
    columns = [bisect_left(cuts, x) for x in xs]
    rows: list[list[int]] = []
    for i in sorted(original, key=ys.__getitem__):
        if rows and ys[i] - ys[rows[-1][0]] < 0.7 * hm and all(columns[j] != columns[i] for j in rows[-1]):
            rows[-1].append(i)
        else:
            rows.append([i])

    if marks:
        columns = _marked_columns(xs, cuts, marks)
        rows = _attach_marks(marks, rows, columns, ys)

    n_cols = max(columns) + 1
    out = []
    for row in rows:
        cells = [""] * n_cols
        for i in sorted(row, key=lambda i: boxes[i][1]):
            c = columns[i]
            cells[c] = f"{cells[c]} {texts[i]}".strip()
        out.append(cells[::-1])
    return out


def _marked_columns(xs: Sequence[float], cuts: list[float], marks: dict[int, TableMark]) -> list[int]:
    # Detector padding can overlap a rule. Replace a whitespace cut whenever
    # a printed divider separates the very same original line centers.
    original = sorted(x for i, x in enumerate(xs) if i not in marks)
    dividers = {x for mark in marks.values() for x in mark.dividers}
    partitions = {bisect_right(original, x) for x in dividers}
    cuts = sorted(dividers | {x for x in cuts if bisect_right(original, x) not in partitions})
    slots = [bisect_left(cuts, x) for x in xs]
    occupied = {slot: col for col, slot in enumerate(sorted(set(slots)))}
    return [occupied[slot] for slot in slots]


def _attach_marks(
    marks: dict[int, TableMark], rows: list[list[int]], columns: list[int], ys: Sequence[float]
) -> list[list[int]]:
    # Only original detections can support a row. Earlier attachments
    # occupy a column but cannot move the row center for the next mark.
    placed = [row.copy() for row in rows]
    separate: dict[tuple[float, float], list[int]] = {}
    for i, mark in marks.items():
        candidates = []
        for r, row in enumerate(rows):
            if mark.peers:
                centers = [ys[j] for j in row if j in mark.peers]
            elif mark.band is not None:
                # An inset asset can exclude every peer in the printed row.
                top, bottom = mark.band
                centers = [ys[j] for j in row if top <= ys[j] <= bottom]
            else:
                continue
            if centers:
                taken = any(columns[j] == columns[i] for j in placed[r])
                support = len(centers) if mark.peers else 0
                candidates.append((taken, -support, abs(ys[i] - median(centers)), r))
        if candidates:
            placed[min(candidates)[-1]].append(i)
        elif mark.band is not None:
            separate.setdefault(mark.band, []).append(i)
        else:
            # Older callers can supply marks without a printed interval.
            min(placed, key=lambda row: abs(ys[i] - ys[row[0]])).append(i)

    if not separate:
        return placed
    # Interleave mark-only bands without reordering original row groups.
    ordered = [(median(ys[j] for j in row), placed[r]) for r, row in enumerate(rows)]
    ordered.extend(((top + bottom) / 2, row) for (top, bottom), row in separate.items())
    return [row for _, row in sorted(ordered, key=lambda pair: pair[0])]


def _column_cuts(boxes, hm: float) -> list[float]:
    x0 = min(b[0] for b in boxes)
    x1 = max(b[2] for b in boxes)
    cover = np.zeros(int(x1 - x0) + 2, int)
    for b in boxes:
        cover[int(b[0] - x0) : int(b[2] - x0) + 1] += 1
    cuts, run = [], 0
    for x, c in enumerate(cover):
        if c == 0:
            run += 1
            continue
        if run > 0.6 * hm:
            cuts.append(x0 + x - run / 2)
        run = 0
    return cuts
