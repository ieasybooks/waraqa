"""Table -> rows of cells (right to left).

Uses PaddleOCR's SLANet+ ONNX table structure model (Apache-2.0) to predict the visual cell grid,
then populates each cell with Waraqa's recognized Arabic text lines.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .._onnx import session

SIZE = 488
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TD = {"<td>", "<td", "<td></td>"}
PAD = 8


@dataclass
class Cell:
    box: tuple[float, float, float, float]
    row: int
    col: int  # left to right, as given by SLANet+
    rowspan: int = 1
    colspan: int = 1


@dataclass
class Table:
    rows: list[list[str]]  # right to left
    spans: list[list[tuple[int, int]]]


class TableModel:
    def __init__(self, model_path: str | Path, threads: int | None = None) -> None:
        self.session = session(model_path, threads)
        chars = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        if "<td></td>" not in chars:
            chars.append("<td></td>")
        if "<td>" in chars:
            chars.remove("<td>")
        self.tokens = ["sos", *chars, "eos"]
        self.input = self.session.get_inputs()[0].name

    def cells(self, gray: np.ndarray, box: Sequence[float]) -> list[Cell]:
        height, width = gray.shape[:2]
        x0, y0 = max(0, int(box[0]) - PAD), max(0, int(box[1]) - PAD)
        x1, y1 = min(width, int(box[2]) + PAD), min(height, int(box[3]) + PAD)
        crop = gray[y0:y1, x0:x1]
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


def grid_table(cells: Sequence[Cell], boxes: Sequence[Sequence[float]], texts: Sequence[str]) -> Table | None:
    if len(cells) < 2:
        return None
    got: dict[int, list[int]] = {}
    for i, b in enumerate(boxes):
        if not texts[i].strip():
            continue
        k = _assign(cells, b)
        got.setdefault(k, []).append(i)
    rows: list[list[str]] = []
    spans: list[list[tuple[int, int]]] = []
    for r in sorted({c.row for c in cells}):
        ks = sorted((k for k, c in enumerate(cells) if c.row == r), key=lambda k: -cells[k].col)
        rows.append([_join(got.get(k, []), boxes, texts) for k in ks])
        spans.append([(cells[k].rowspan, cells[k].colspan) for k in ks])
    if not any(cell.strip() for row in rows for cell in row):
        return None
    if all(s == (1, 1) for row in spans for s in row):
        spans = []
    return Table(rows, spans)


def _assign(cells: Sequence[Cell], line: Sequence[float]) -> int:
    """Pick the cell for a recognized line, matching row first, then column.

    Raw intersection area lets a line whose box spills past a row rule (or whose
    predicted cell box stops short of the glyphs) land in the row below when
    that cell happens to overlap it by a few more pixels, and a line with no
    overlap at all falls through to nearest-centre, which can also jump a row.
    The predicted grid already knows the rows, so choose the row by vertical
    overlap (centre distance breaks ties) and only then the column inside it.
    """
    cy = (line[1] + line[3]) / 2
    row_ranges: dict[int, tuple[float, float]] = {}
    for r in sorted({c.row for c in cells}):
        single = [c.box for c in cells if c.row == r and c.rowspan == 1]
        boxes = single or [c.box for c in cells if c.row == r]
        row_ranges[r] = (min(b[1] for b in boxes), max(b[3] for b in boxes))
    row = max(
        row_ranges,
        key=lambda r: (
            max(0.0, min(line[3], row_ranges[r][1]) - max(line[1], row_ranges[r][0])),
            -abs(cy - (row_ranges[r][0] + row_ranges[r][1]) / 2),
        ),
    )
    candidates = [k for k, c in enumerate(cells) if c.row <= row < c.row + c.rowspan]
    if not candidates:
        return max(range(len(cells)), key=lambda k: _fit(line, cells[k].box))
    cx = (line[0] + line[2]) / 2
    return max(
        candidates,
        key=lambda k: (
            max(0.0, min(line[2], cells[k].box[2]) - max(line[0], cells[k].box[0])),
            -abs(cx - (cells[k].box[0] + cells[k].box[2]) / 2),
        ),
    )


def _fit(line: Sequence[float], cell: Sequence[float]) -> tuple[float, float]:
    overlap = max(0.0, min(line[2], cell[2]) - max(line[0], cell[0])) * max(
        0.0, min(line[3], cell[3]) - max(line[1], cell[1])
    )
    distance = abs(line[0] + line[2] - cell[0] - cell[2]) + abs(line[1] + line[3] - cell[1] - cell[3])
    return overlap, -distance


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


def _join(ids: list[int], boxes: Sequence[Sequence[float]], texts: Sequence[str]) -> str:
    if len(ids) < 2:
        return texts[ids[0]].strip() if ids else ""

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


def table_cells(boxes: Sequence[Sequence[float]], texts: Sequence[str]) -> list[list[str]]:
    if not boxes:
        return []
    hm = float(np.median([b[3] - b[1] for b in boxes]))
    edges = _column_edges(boxes, hm)
    n_cols = len(edges) - 1
    rows: list[dict] = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        cy = (boxes[i][1] + boxes[i][3]) / 2
        col = _column(boxes[i], edges)
        if rows and cy - rows[-1]["cy"] < 0.7 * hm and all(_column(boxes[j], edges) != col for j in rows[-1]["ids"]):
            rows[-1]["ids"].append(i)
        else:
            rows.append({"cy": cy, "ids": [i]})
    out = []
    for row in rows:
        cells = [""] * n_cols
        for i in sorted(row["ids"], key=lambda i: boxes[i][1]):
            c = _column(boxes[i], edges)
            cells[c] = f"{cells[c]} {texts[i]}".strip()
        out.append(cells[::-1])
    return out


def _column_edges(boxes, hm: float) -> list[float]:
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
    return [x0 - 1, *cuts, x1 + 1]


def _column(box, edges: list[float]) -> int:
    cx = (box[0] + box[2]) / 2
    k = next((k for k in range(len(edges) - 1) if edges[k] <= cx <= edges[k + 1]), 0)
    return max(0, min(len(edges) - 2, k))
