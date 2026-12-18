"""Match detections by printed geometry, then evaluate OCR, placement and order independently."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from eval.benchmark import edit_distance
from waraqa.book.geometry import area, center, contains_center, intersection_area

from .grids import Grid


def reference(case):
    truth = {}
    lines = {}
    for cell in case["cells"]:
        row, col = cell["row"], cell["col"]
        start = (row, col, *cell["span"])
        if start in truth:
            raise ValueError("Duplicate reference cell")
        truth[start] = " ".join(line["text"] for line in cell["lines"])
        for line in cell["lines"]:
            if line["id"] in lines:
                raise ValueError("Duplicate reference ID")
            lines[line["id"]] = (row, col, line["text"], line["box"])
    return truth, lines


def _drawing_box(case, box):
    """Map the detected center back to top-down points before comparing to printed ink."""
    width, height = case["page"]
    x, y = center(box)
    scale = case["scale"]
    a = math.radians(case["angle"])
    dx, dy = x / scale - width / 2, y / scale - height / 2
    cx = width / 2 + math.cos(a) * dx - math.sin(a) * dy
    cy = height / 2 + math.sin(a) * dx + math.cos(a) * dy
    w, h = (box[2] - box[0]) / scale, (box[3] - box[1]) / scale
    c, s = abs(math.cos(a)), abs(math.sin(a))
    det = c * c - s * s
    if abs(det) > 0.01:
        dw, dh = (c * w - s * h) / det, (c * h - s * w) / det
        if min(dw, dh) > 0:
            w, h = dw, dh
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def match(case, lines, boxes):
    """Return unambiguous reference IDs and their detection indices in reading order."""
    mapped = [_drawing_box(case, b) for b in boxes]
    hits = defaultdict(list)
    issues = []
    conflicts = set()
    for i, b in enumerate(mapped):
        # A wide detection can include two lines even when their midpoints fall in one cell.
        keys = [k for k, (_, _, _, ink) in lines.items() if contains_center(b, ink)]
        if not keys:
            keys = [k for k, (_, _, _, ink) in lines.items() if intersection_area(b, ink) >= 0.25 * area(ink)]
        for k in keys:
            hits[k].append(i)
        if len(keys) > 1:
            conflicts.update(keys)
            issues.append(dict(kind="merged", boxes=[i], ids=keys))
        elif not keys:
            issues.append(dict(kind="unmatched", boxes=[i], ids=[]))
        else:
            cell = [e for e in case["cells"] if contains_center(e["box"], b)]
            if (
                len(cell) != 1
                or (cell[0]["row"], cell[0]["col"]) != lines[keys[0]][:2]
                or any(
                    abs(p - edge) < 0.25
                    for p, lo, hi in zip(center(b), cell[0]["box"][:2], cell[0]["box"][2:])
                    for edge in (lo, hi)
                )
            ):
                conflicts.update(keys)
                issues.append(dict(kind="ambiguous", boxes=[i], ids=keys))
    for k in sorted(lines.keys() - hits.keys()):
        issues.append(dict(kind="missing", boxes=[], ids=[k]))
    matched = {}
    for k, indices in hits.items():
        if len(indices) > 1:
            indices.sort(key=lambda i: -mapped[i][2])
            split = k not in conflicts and all(mapped[i][0] >= mapped[j][2] for i, j in zip(indices, indices[1:]))
            issues.append(dict(kind="split" if split else "duplicate", boxes=indices, ids=[k]))
            if not split:
                continue
        if k not in conflicts:
            matched[k] = indices
    return matched, issues


def recognition(lines, matched, texts):
    stats = Counter()
    failures = []
    for k, (_, _, text, _) in lines.items():
        category = (
            "symbol"
            if text in {"-", "–", "—", "−", "_", "ـ"}
            else "number"
            if re.fullmatch(r"\d+(?:[٫٬،.,]\d+)*", text)
            else "prose"
        )
        stats[category + "_printed"] += 1
        if "٫" in text:
            stats["decimal_printed"] += 1
            stats["decimal_matched" if k in matched else "decimal_unmatched"] += 1
        if k not in matched:
            stats[category + "_unmatched"] += 1
            continue
        value = " ".join(texts[i].strip() for i in matched[k]).strip()
        stats[category + "_matched"] += 1
        stats[category + "_exact"] += int(text == value)
        stats["characters"] += len(text)
        stats["edits"] += edit_distance(value, text)
        stats["empty_reads"] += int(not value)
        if category == "symbol":
            stats["dash_variant"] += int(text in "-–—−" and value in ("-", "–", "—", "−"))
            stats["false_dash"] += int(text in ("_", "ـ") and value in ("-", "–", "—", "−"))
        if "٫" in value and "٫" not in text:
            stats["false_decimal"] += 1
        if "٫" in text:
            stats["decimal_exact"] += int(text == value)
            if "٫" not in value:
                stats[
                    "separator_omissions"
                    if value.isdigit()
                    else "separator_substitutions"
                    if value
                    else "decimal_empty"
                ] += 1
        if value != text:
            failures.append(dict(id=k, expected=text, actual=value))
    return stats, failures


def placement(lines, matched, tokens, grid: Grid):
    occurrences = [(v, r, c) for (r, c, _, _), s in grid.items() for v in s.split()]
    expected_ids = Counter(t for t in tokens if t)
    counts = Counter(v for v, _, _ in occurrences)
    if any(n != 1 for n in expected_ids.values()):
        raise ValueError("Expected unique detection IDs")
    if counts != expected_ids:
        raise ValueError(f"Line multiplicity changed: missing {expected_ids - counts}, extra {counts - expected_ids}")
    locations = {v: (r, c, i) for i, (v, r, c) in enumerate(occurrences)}
    stats = Counter(
        printed=len(lines),
        eligible=0,
        correct=0,
        wrong_row=0,
        wrong_column=0,
        ordered_cells=0,
        correct_cell_order=0,
        ordered_rows=0,
        correct_rtl=0,
    )
    failures = []
    by_cell = defaultdict(list)
    by_row = defaultdict(list)
    for name, (r, c, _, _) in lines.items():
        if name not in matched:
            continue
        tags = [tokens[i] for i in matched[name]]
        if not all(tags):
            continue
        positions = [locations[t] for t in tags]
        stats["eligible"] += 1
        errors = {(y - r, x - c) for y, x, _ in positions} - {(0, 0)}
        if errors:
            stats["wrong_row"] += int(any(y for y, x in errors))
            stats["wrong_column"] += int(any(x for y, x in errors))
            for dy, dx in sorted(errors):
                stats[f"delta_{dy}_{dx}"] += 1
                failures.append(dict(id=name, expected=[r, c], actual=[r + dy, c + dx], row_delta=dy, col_delta=dx))
        else:
            stats["correct"] += 1
            by_cell[r, c].extend((i, t) for (_, _, i), t in zip(positions, tags))
        if all(y == r for y, x, i in positions):
            by_row[r].append((c, min(i for y, x, i in positions)))
    stats["excluded"] = len(lines) - stats["eligible"]
    for (r, c), parts in by_cell.items():
        if len(parts) < 2:
            continue
        stats["ordered_cells"] += 1
        stats["correct_cell_order"] += int(parts == sorted(parts))
        if parts != sorted(parts):
            failures.append(dict(cell=[r, c], expected=[v for i, v in parts], actual=[v for i, v in sorted(parts)]))
    for r, parts in by_row.items():
        if len({c for c, i in parts}) < 2:
            continue
        seq = [c for c, i in sorted(parts, key=lambda x: x[1])]
        stats["ordered_rows"] += 1
        stats["correct_rtl"] += int(seq == sorted(seq))
        if seq != sorted(seq):
            failures.append(dict(row=r, expected=sorted(seq), actual=seq))
    return stats, failures
