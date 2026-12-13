"""Page layout rules for Arabic and classical turath books.

Splits two-page RTL spreads, assigns line roles (including MATN, SHARH, MARGINALIA, FOOTNOTE),
computes reading order (Header -> Matn -> Sharh/Body -> Marginalia -> Footnotes -> Page number),
marks paragraph starts, and verifies verse couplets by Arabic rhyme.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..alphabet import strip_diacritics
from .geometry import area, contains_center, line_height
from .page import _column_hits, _disjoint_column_clusters
from .roles import Role

Boxes = Sequence[Sequence[float]]
HINTED = {
    Role.MATN,
    Role.SHARH,
    Role.MARGINALIA,
    Role.HEADING,
    Role.HEADER,
    Role.FOOTNOTE,
    Role.CAPTION,
    Role.TABLE,
    Role.FIGURE_TEXT,
    Role.CODE,
}
FLOWING = (Role.BODY, Role.SHARH, Role.HEADING, Role.POETRY, Role.CAPTION, Role.CODE)
DIGITS_ONLY = re.compile(r"^[\s\-–—()\[\]۰-۹٠-٩0-9.:/]+$")
LEADER_NUMBER = re.compile(r"^[\s.…·ـ_\-]*[0-9۰-۹٠-٩]{1,4}[\s.…·ـ_\-]*$")
LEADER = re.compile(r"^[\s.…·ـ_\-]*$")
ARABIC_LETTER = re.compile("[ء-يپچژکگیۀٱ]")
FOLD = str.maketrans(
    {"ي": "ى", "ی": "ى", "ك": "ك", "ک": "ك", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}
)
NOTE_NUMBER = re.compile(r"^\W{0,2}([0-9۰-۹٠-٩]{1,3})\s*[.)\-:]|^[^.:]{1,40}\.\s*([0-9۰-۹٠-٩]{1,3})\s*:")
TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


@dataclass
class Layout:
    order: list[int] = field(default_factory=list)
    roles: dict[int, Role] = field(default_factory=dict)
    starts: set[int] = field(default_factory=set)
    pairs: list[tuple[int, int]] = field(default_factory=list)  # couplets: (right half, left half)
    entries: list[tuple[int, int]] = field(default_factory=list)  # contents rows: (title, page number)
    spread: bool = False


def layout(
    boxes: Boxes,
    texts: Sequence[str],
    width: float,
    height: float,
    hints: Mapping[int, Role] | None = None,
    figures: Boxes = (),
) -> Layout:
    out = Layout()
    if not boxes:
        return out
    hm = line_height(boxes)
    spread = split_spread(boxes, width, height)
    out.spread = spread is not None
    for ids in spread or [list(range(len(boxes)))]:
        part = _page(ids, boxes, texts, hm, hints, figures, page_height=height)
        out.order += part.order
        out.roles.update(part.roles)
        out.starts |= part.starts
        out.pairs += part.pairs
        out.entries += part.entries
    return out


def spread_gutter(boxes: Boxes, width: float, height: float) -> tuple[list[int], list[int], float] | None:
    """Landscape scan of two pages: widest empty vertical band near the middle -> (right, left, gutter_x)."""
    if width < 1.1 * height or len(boxes) < 6:
        return None
    w_int = max(1, int(width))
    cover = np.zeros(w_int + 1, int)
    cy = [(b[1] + b[3]) / 2 for b in boxes]
    y_lo, y_hi = np.percentile(cy, 5), np.percentile(cy, 95)
    for b, c in zip(boxes, cy):
        if b[2] - b[0] < 0.6 * width and y_lo <= c <= y_hi:
            x0 = max(0, min(w_int, int(b[0])))
            x1 = max(0, min(w_int, int(b[2])))
            cover[x0 : x1 + 1] += 1
    allowed = max(1, int(0.04 * len(boxes)))
    best_run, gutter, run = 0, None, 0
    for x in range(int(0.35 * width), int(0.65 * width)):
        run = run + 1 if cover[x] <= allowed else 0
        if run > best_run:
            best_run, gutter = run, x - run // 2
    if gutter is None or best_run < 0.01 * width:
        return None
    # Require positive evidence of separate left and right pages; wide single-column lines
    # excluded from `cover` must never create a false central gutter.
    left_only = sum(1 for b in boxes if b[2] <= gutter)
    right_only = sum(1 for b in boxes if b[0] >= gutter)
    body_crossing = sum(1 for b, c in zip(boxes, cy) if y_lo <= c <= y_hi and b[0] < gutter < b[2])
    total_crossing = sum(1 for b in boxes if b[0] < gutter < b[2])
    if left_only < 2 or right_only < 2 or body_crossing > allowed or total_crossing * 4 >= len(boxes):
        return None
    right = [i for i, b in enumerate(boxes) if (b[0] + b[2]) / 2 >= gutter]
    left = [i for i, b in enumerate(boxes) if (b[0] + b[2]) / 2 < gutter]
    return right, left, float(gutter)


def split_spread(boxes: Boxes, width: float, height: float) -> tuple[list[int], list[int]] | None:
    """Landscape scan of two pages: widest empty vertical band near the middle -> (right page, left page)."""
    res = spread_gutter(boxes, width, height)
    return (res[0], res[1]) if res is not None else None


def is_verse(pairs: Sequence[tuple[int, int]], texts: Sequence[str]) -> bool | None:
    """Check whether side-by-side rows rhyme like Arabic verse (urjuza/masnavi internal rhyme or qasida monorhyme).

    Strips Arabic diacritics before inspecting the rhyme letter (rawi).
    """
    both = [(_ending(texts[a], 1), _ending(texts[b], 1)) for a, b in pairs]
    both = [(x, y) for x, y in both if x and y]
    if len(both) < 3:
        return None
    # Urjuza / rajaz / masnavi: each couplet rhymes internally (0.65 avoids 2/4 Arabic prose coincidences on ة/ا)
    if sum(x == y for x, y in both) >= 0.65 * len(both):
        return True
    # Qasida: every second hemistich (ajuz) shares the same rawi (last 1 or 2 base letters)
    ends1 = [e for e in (_ending(texts[b], 1) for _, b in pairs) if e]
    ends2 = [e for e in (_ending(texts[b], 2) for _, b in pairs) if e]
    if len(ends2) >= 4 and Counter(ends2).most_common(1)[0][1] >= 0.6 * len(ends2):
        return True
    return len(ends1) >= 4 and Counter(ends1).most_common(1)[0][1] >= 0.75 * len(ends1)


def rows(ids: Sequence[int], boxes: Boxes, hm: float) -> list[list[int]]:
    out: list[tuple[float, list[int]]] = []
    for i in sorted(ids, key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        cy = (boxes[i][1] + boxes[i][3]) / 2
        if out and abs(cy - out[-1][0]) < 0.5 * hm:
            out[-1][1].append(i)
        else:
            out.append((cy, [i]))
    return [m for _, m in out]


def columns(ids: Sequence[int], boxes: Boxes, hm: float) -> list[list[int]]:
    groups: list[dict] = []
    for i in sorted(ids, key=lambda i: boxes[i][0]):
        if groups and boxes[i][0] <= groups[-1]["x1"] - 0.4 * hm:
            groups[-1]["ids"].append(i)
            groups[-1]["x1"] = max(groups[-1]["x1"], boxes[i][2])
        else:
            groups.append({"x1": boxes[i][2], "ids": [i]})
    return [g["ids"] for g in sorted(groups, key=lambda g: -g["x1"])]


def _ending(text: str, n: int) -> str | None:
    clean = strip_diacritics(text or "").translate(FOLD)
    letters = "".join(ARABIC_LETTER.findall(clean))
    return letters[-n:] if len(letters) >= n else None


def _couplet_rows(ids: Sequence[int], boxes: Boxes, hm: float) -> list[tuple[int, int]]:
    candidates = []
    for row in rows(ids, boxes, hm):
        if len(row) == 2:
            a, b = sorted(row, key=lambda i: -boxes[i][2])
            if boxes[a][0] - boxes[b][2] > 0.8 * hm:
                candidates.append((a, b, (boxes[a][0] + boxes[b][2]) / 2))
    if len(candidates) < 2:
        return []
    mid = np.median([g for *_, g in candidates])
    span = max(boxes[a][2] for a, *_ in candidates) - min(boxes[b][0] for _, b, _ in candidates)
    return [(a, b) for a, b, g in candidates if abs(g - mid) < 0.08 * span]


def contents_rows(ids: Sequence[int], boxes: Boxes, texts: Sequence[str], hm: float) -> list[tuple[int, int]]:
    found = []
    for row in rows(ids, boxes, hm):
        row = [i for i in sorted(row, key=lambda i: -boxes[i][2]) if not LEADER.match(texts[i] or "")]
        if len(row) == 2:
            title, number = row
            if LEADER_NUMBER.match(texts[number] or "") and len(ARABIC_LETTER.findall(texts[title] or "")) >= 2:
                found.append((title, number))
    return found if len(found) >= 3 else []


def _page(
    ids: list[int],
    boxes: Boxes,
    texts: Sequence[str],
    hm: float,
    hints: Mapping[int, Role] | None,
    figures: Boxes,
    *,
    page_height: float = 0.0,
) -> Layout:
    out = Layout()
    if not ids:
        return out
    roles, starts = out.roles, out.starts
    top = min(boxes[i][1] for i in ids)
    bottom = max(boxes[i][3] for i in ids)
    span = max(1.0, bottom - top)
    by_y = sorted(ids, key=lambda i: boxes[i][1])
    gaps = [boxes[b][1] - boxes[a][1] for a, b in zip(by_y, by_y[1:]) if 0 < boxes[b][1] - boxes[a][1] < 3 * hm]
    step = float(np.median(gaps or [1.5 * hm]))

    toc_candidates = [i for i in ids if not hints or hints.get(i) not in (Role.TABLE, Role.FIGURE_TEXT)]
    out.entries = contents_rows(toc_candidates, boxes, texts, hm)
    for title, number in out.entries:
        roles[title] = roles[number] = Role.BODY
        starts.add(title)

    row_peers = {i: row for row in rows(ids, boxes, hm) for i in row}
    non_page_num_hints = HINTED - {Role.HEADER}
    for i in ids:
        if i in roles:
            continue
        hint = hints.get(i) if hints else None
        if hint in non_page_num_hints:
            continue
        t = (texts[i] or "").strip()
        near_top = boxes[i][1] - top < 0.06 * span and (page_height <= 0 or boxes[i][1] < 0.22 * page_height)
        near_bottom = bottom - boxes[i][3] < 0.06 * span and (page_height <= 0 or boxes[i][3] > 0.72 * page_height)
        at_edge = near_top or near_bottom or hint == Role.PAGE_NUMBER
        if not at_edge:
            continue
        peers = row_peers.get(i, [i])
        if len(peers) >= 3 or any(
            j != i and (texts[j] or "").strip() and DIGITS_ONLY.match((texts[j] or "").strip()) for j in peers
        ):
            continue
        if (t and DIGITS_ONLY.match(t) and len(t) <= 6) or (not t and boxes[i][2] - boxes[i][0] < 2.5 * hm):
            roles[i] = Role.PAGE_NUMBER

    for k, i in enumerate(by_y):
        hint = hints.get(i) if hints else None
        if hint == Role.HEADER and boxes[i][1] - top >= 0.14 * span:
            hint = None
        if hint in HINTED and i not in roles:
            roles[i] = hint
            prev = by_y[k - 1] if k else None
            opens_block = prev is None or roles.get(prev) != hint or boxes[i][1] - boxes[prev][3] > 0.8 * hm
            if hint == Role.CODE or (
                hint in (Role.HEADING, Role.FOOTNOTE, Role.CAPTION, Role.MATN, Role.MARGINALIA) and opens_block
            ):
                starts.add(i)

    # Detect paragraph starts inside MATN, SHARH, and MARGINALIA columns too
    for special_role in (Role.MATN, Role.SHARH, Role.MARGINALIA):
        block_ids = [i for i in ids if roles.get(i) == special_role]
        for col in columns(block_ids, boxes, hm):
            _mark_paragraph_starts(col, boxes, starts, hm, figures)

    rest = [i for i in by_y if i not in roles]

    if hints is None:
        _rule_header_and_footnotes(rest, boxes, roles, starts, top, span, step, hm)
        rest = [i for i in rest if i not in roles]

    pairs = _couplet_rows(rest, boxes, hm)
    if is_verse(pairs, texts) is False:
        pairs = []
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
        starts.add(a)
    out.pairs = pairs
    rest = [i for i in rest if i not in roles]

    for col in columns(rest, boxes, hm):
        _column_roles(col, boxes, roles, starts, step, hm, figures, rules_only=hints is None)

    out.order = _order(ids, boxes, texts, roles, [*pairs, *out.entries], hm)
    return out


def _rule_header_and_footnotes(rest, boxes, roles, starts, top, span, step, hm) -> None:
    if len(rest) > 3:
        first = rest[0]
        nxt = next((j for j in rest if boxes[j][1] > boxes[first][3] + 0.2 * hm), None)
        if nxt is not None and boxes[nxt][1] - boxes[first][1] > 1.6 * step and boxes[first][1] - top < 0.08 * span:
            for j in rest:
                if boxes[j][1] < boxes[nxt][1] - 0.3 * hm:
                    roles[j] = Role.HEADER
    rest = [i for i in rest if i not in roles]
    if len(rest) > 4:
        body_h = np.median([boxes[i][3] - boxes[i][1] for i in rest])
        for k in range(len(rest) - 1, 0, -1):
            a, b = rest[k - 1], rest[k]
            if boxes[b][1] - boxes[a][1] > 1.35 * step:
                tail = rest[k:]
                if (
                    len(tail) <= 0.4 * len(rest)
                    and np.median([boxes[i][3] - boxes[i][1] for i in tail]) < 0.88 * body_h
                ):
                    for j in tail:
                        roles[j] = Role.FOOTNOTE
                    starts.add(tail[0])
                break


def _mark_paragraph_starts(col, boxes, starts, hm, figures) -> None:
    if len(col) < 2:
        return
    x0 = np.percentile([boxes[i][0] for i in col], 10)
    x1 = np.percentile([boxes[i][2] for i in col], 90)
    width = max(1.0, x1 - x0)
    left, right = _text_edges(col, boxes, figures, x0, x1, hm)
    ys = sorted(col, key=lambda i: boxes[i][1])
    for p, i in zip(ys, ys[1:]):
        if 0.8 * hm < right[i] - boxes[i][2] < 0.5 * width or boxes[p][0] - left[p] > 2.0 * hm:
            starts.add(i)


def _column_roles(col, boxes, roles, starts, step, hm, figures, rules_only: bool) -> None:
    x0 = np.percentile([boxes[i][0] for i in col], 10)
    x1 = np.percentile([boxes[i][2] for i in col], 90)
    width = max(1.0, x1 - x0)
    left, right = _text_edges(col, boxes, figures, x0, x1, hm)
    ys = sorted(col, key=lambda i: boxes[i][1])
    if rules_only:
        for k, i in enumerate(ys):
            w = boxes[i][2] - boxes[i][0]
            c = (boxes[i][0] + boxes[i][2]) / 2
            above = boxes[i][1] - boxes[ys[k - 1]][1] if k else 9 * step
            below = boxes[ys[k + 1]][1] - boxes[i][1] if k + 1 < len(ys) else 9 * step
            centred = abs(c - (x0 + x1) / 2) < 0.08 * width and w < 0.75 * width
            taller = boxes[i][3] - boxes[i][1] > 1.4 * hm and w < 0.9 * width
            if (centred and above > 1.3 * step and below > 1.3 * step) or taller:
                roles[i] = Role.HEADING
                starts.add(i)
    for i in col:
        roles.setdefault(i, Role.BODY)
    body = [i for i in ys if roles[i] == Role.BODY]
    for p, i in zip(body, body[1:]):
        if 0.8 * hm < right[i] - boxes[i][2] < 0.5 * width or boxes[p][0] - left[p] > 2.0 * hm:
            starts.add(i)
    if body:
        k = ys.index(body[0])
        first = body[0]
        if (k and roles.get(ys[k - 1]) == Role.HEADING) or 0.8 * hm < right[first] - boxes[first][2] < 0.5 * width:
            starts.add(first)


def _text_edges(col, boxes, figures, x0, x1, hm) -> tuple[dict[int, float], dict[int, float]]:
    left = dict.fromkeys(col, x0)
    right = dict.fromkeys(col, x1)
    for f in figures:
        beside = [i for i in col if boxes[i][1] < f[3] and boxes[i][3] > f[1]]
        on_left = [i for i in beside if f[2] <= boxes[i][0] + 0.5 * hm]
        on_right = [i for i in beside if f[0] >= boxes[i][2] - 0.5 * hm]
        if len(on_left) >= 2:
            edge = float(np.percentile([boxes[i][0] for i in on_left], 10))
            for i in on_left:
                left[i] = max(left[i], edge)
        if len(on_right) >= 2:
            edge = float(np.percentile([boxes[i][2] for i in on_right], 90))
            for i in on_right:
                right[i] = min(right[i], edge)
    return left, right


def _by_note_number(notes: list[int], texts: Sequence[str]) -> list[int]:
    groups: list[tuple[int, list[int]]] = []
    for i in notes:
        m = NOTE_NUMBER.match(texts[i] or "")
        if m:
            groups.append((int((m.group(1) or m.group(2)).translate(TO_ASCII)), [i]))
        elif groups:
            groups[-1][1].append(i)
        else:
            return notes
    if len(groups) < 2:
        return notes
    return [i for _, g in sorted(groups, key=lambda g: g[0]) for i in g]


def _split_vertical_blocks(block: list[int], boxes: Boxes, hm: float) -> list[list[int]]:
    """Split lines of the same role into separate vertical blocks when separated by a large gap."""
    ordered = sorted(block, key=lambda i: boxes[i][1])
    if not ordered:
        return []
    groups: list[list[int]] = [[ordered[0]]]
    max_y = boxes[ordered[0]][3]
    for i in ordered[1:]:
        if boxes[i][1] - max_y > 4.0 * hm:
            groups.append([i])
            max_y = boxes[i][3]
        else:
            groups[-1].append(i)
            max_y = max(max_y, boxes[i][3])
    return groups


def _order_flow(
    main: list[int],
    boxes: Boxes,
    roles: Mapping[int, Role],
    hm: float,
    left_of: dict[int, int],
) -> tuple[list[int], set[int]]:
    """Order flowing lines in RTL columns, returning ``(ordered_ids, section_separator_ids)``."""

    def _emit_band(band: list[int]) -> list[int]:
        out: list[int] = []
        for col in columns(band, boxes, hm):
            for i in sorted(col, key=lambda idx: boxes[idx][1]):
                out.append(i)
                if i in left_of:
                    out.append(left_of[i])
        return out

    if len(main) < 3:
        return _emit_band(main), set()

    def _eff_box(i: int) -> tuple[float, float, float, float]:
        b = boxes[i]
        if i not in left_of:
            return (b[0], b[1], b[2], b[3])
        lb = boxes[left_of[i]]
        return (min(b[0], lb[0]), min(b[1], lb[1]), max(b[2], lb[2]), max(b[3], lb[3]))

    eff = {i: _eff_box(i) for i in main}
    x_min = min(b[0] for b in eff.values())
    x_max = max(b[2] for b in eff.values())
    span_w = max(1.0, x_max - x_min)

    def _detect_columns(candidates: list[int]) -> list[tuple[float, float, float, float]]:
        cols = [c for c in columns(candidates, boxes, hm) if len(c) >= 2]
        if len(cols) >= 3:
            # Drop stacks of vertically isolated gutter headings that neither share a y-band
            # with another column nor mutually interleave 1-to-1 with a staggered neighbor column.
            sorted_cols = [sorted(c, key=lambda idx: eff[idx][1]) for c in cols]

            def _has_y_overlap(col_idx: int) -> bool:
                c = cols[col_idx]
                return any(
                    eff[i][1] < eff[j][3] and eff[i][3] > eff[j][1]
                    for i in c
                    for other_idx, other in enumerate(cols)
                    if other_idx != col_idx
                    for j in other
                )

            col_x = [(min(eff[i][0] for i in c), max(eff[i][2] for i in c)) for c in cols]
            col_w = [x2 - x0 for x0, x2 in col_x]

            def _is_narrow_gutter_stack(col_idx: int) -> bool:
                x0, x2 = col_x[col_idx]
                left_w = [col_w[j] for j in range(len(cols)) if j != col_idx and col_x[j][1] <= x0]
                right_w = [col_w[j] for j in range(len(cols)) if j != col_idx and col_x[j][0] >= x2]
                if not left_w or not right_w:
                    return False
                return col_w[col_idx] < 0.55 * min(max(left_w), max(right_w))

            def _interleave_counts(sc_a: list[int], sc_b: list[int]) -> tuple[int, int, bool]:
                one_gaps = 0
                multi_gaps = 0
                for a1, a2 in zip(sc_a, sc_a[1:]):
                    y_lo, y_hi = eff[a1][3], eff[a2][1]
                    if y_hi <= y_lo:
                        continue
                    inside = sum(1 for b in sc_b if y_lo <= eff[b][1] and eff[b][3] <= y_hi)
                    if inside > 2:
                        return 0, 0, False
                    if inside == 2:
                        multi_gaps += 1
                    elif inside == 1:
                        one_gaps += 1
                return one_gaps, multi_gaps, True

            def _staggered_pair(idx_a: int, idx_b: int) -> bool:
                sc_a, sc_b = sorted_cols[idx_a], sorted_cols[idx_b]
                w_a, w_b = col_w[idx_a], col_w[idx_b]
                comparable_width = min(w_a, w_b) >= 0.65 * max(w_a, w_b, 1.0)
                if not comparable_width and abs(len(sc_a) - len(sc_b)) > 1:
                    return False
                one_ab, multi_ab, ok_ab = _interleave_counts(sc_a, sc_b)
                one_ba, multi_ba, ok_ba = _interleave_counts(sc_b, sc_a)
                if not (ok_ab and ok_ba):
                    return False
                if one_ab > multi_ab and one_ba > multi_ba:
                    return True
                if not comparable_width:
                    return False
                return (
                    multi_ba == 0 and one_ba >= 1 and (one_ab >= multi_ab or (len(sc_a) == 2 and multi_ab <= 1))
                ) or (multi_ab == 0 and one_ab >= 1 and (one_ba >= multi_ba or (len(sc_b) == 2 and multi_ba <= 1)))

            def _mutually_staggered(col_idx: int) -> bool:
                if _is_narrow_gutter_stack(col_idx):
                    return False
                return any(
                    _staggered_pair(col_idx, other_idx) for other_idx in range(len(sorted_cols)) if other_idx != col_idx
                )

            filtered = [cols[idx] for idx in range(len(cols)) if _has_y_overlap(idx) or _mutually_staggered(idx)]
            if len(filtered) >= 2:
                cols = filtered
        if len(cols) < 2:
            return []
        bounds = [
            (
                min(boxes[i][0] for i in c),
                min(boxes[i][1] for i in c),
                max(boxes[i][2] for i in c),
                max(boxes[i][3] for i in c),
            )
            for c in cols
        ]
        # Confirm at least two columns actually coexist vertically (genuinely side-by-side layout).
        if not any(max(a[1], b[1]) < min(a[3], b[3]) for idx, a in enumerate(bounds) for b in bounds[idx + 1 :]):
            return []
        return bounds

    def _gutter_valley_columns(candidates: list[int]) -> list[tuple[float, float, float, float]]:
        """Fallback for staggered two-column layouts bridged by unhinted centered lines."""
        if len(candidates) < 4:
            return []
        lo = x_min + 0.25 * span_w
        hi = x_max - 0.25 * span_w
        if hi <= lo:
            return []
        steps = max(40, min(400, int(hi - lo)))
        xs = [lo + (hi - lo) * k / steps for k in range(steps + 1)]
        counts = [sum(1 for i in candidates if eff[i][0] < gx < eff[i][2]) for gx in xs]
        min_cross = min(counts)
        best_len, best_mid, run_start = 0, xs[0], None
        for idx, cnt in enumerate(counts):
            if cnt == min_cross:
                if run_start is None:
                    run_start = idx
            elif run_start is not None:
                run_len = idx - run_start
                if run_len > best_len:
                    best_len = run_len
                    best_mid = 0.5 * (xs[run_start] + xs[idx - 1])
                run_start = None
        if run_start is not None:
            run_len = len(counts) - run_start
            if run_len > best_len:
                best_mid = 0.5 * (xs[run_start] + xs[-1])

        gx = best_mid
        left_side = [i for i in candidates if eff[i][2] <= gx]
        right_side = [i for i in candidates if eff[i][0] >= gx]
        crossers = [i for i in candidates if eff[i][0] < gx < eff[i][2]]
        if len(left_side) < 2 or len(right_side) < 2 or len(crossers) >= min(len(left_side), len(right_side)):
            return []
        if min(eff[i][0] for i in right_side) - max(eff[i][2] for i in left_side) <= 0.4 * hm:
            return []
        return _detect_columns(left_side + right_side)

    narrow = [i for i in main if i not in left_of and (eff[i][2] - eff[i][0]) < 0.58 * span_w]
    # Infer prose columns without headings/headers/captions so short centered headings cannot bridge columns.
    body_narrow = [i for i in narrow if roles.get(i) not in (Role.HEADING, Role.HEADER, Role.CAPTION)]
    col_bounds = _detect_columns(body_narrow)
    # Fallback when an unhinted bridging line has Role.BODY: try multi-column rows, then gutter valley.
    if not col_bounds:
        paired = [i for row in rows(narrow, boxes, hm) if len(row) >= 2 for i in row]
        col_bounds = _detect_columns(paired)
    if not col_bounds:
        col_bounds = _gutter_valley_columns(narrow)
    if not col_bounds:
        return _emit_band(main), set()

    # A line divides sections if it overlaps >= 2 columns, or is a vertically isolated line centered in a gutter.
    row_size = {i: len(row) for row in rows(main, boxes, hm) for i in row}
    sorted_cols = sorted(col_bounds, key=lambda b: b[0])
    gutters = [(a[2], b[0]) for a, b in zip(sorted_cols, sorted_cols[1:]) if b[0] > a[2]]

    spanning: list[int] = []
    for i in main:
        eb = eff[i]
        overlaps = sum(1 for cx0, _, cx1, _ in col_bounds if min(eb[2], cx1) - max(eb[0], cx0) > 0.2 * hm)
        cx = 0.5 * (eb[0] + eb[2])
        in_gutter = any(gx0 <= cx <= gx1 for gx0, gx1 in gutters)
        isolated = row_size.get(i, 1) == 1 and not any(j != i and eff[j][1] < eb[3] and eff[j][3] > eb[1] for j in main)
        gutter_heading = (
            in_gutter and isolated and (roles.get(i) == Role.HEADING or (overlaps == 0 and (eb[2] - eb[0]) >= 1.2 * hm))
        )
        if overlaps >= 2 or gutter_heading:
            spanning.append(i)
    if not spanning:
        return _emit_band(main), set()

    spanning.sort(key=lambda i: ((eff[i][1] + eff[i][3]) / 2, -eff[i][2]))
    span_set = set(spanning)
    remaining = [i for i in main if i not in span_set]

    flow: list[int] = []
    for s in spanning:
        sy = (eff[s][1] + eff[s][3]) / 2
        before = [i for i in remaining if (eff[i][1] + eff[i][3]) / 2 < sy]
        if before:
            before_set = set(before)
            remaining = [i for i in remaining if i not in before_set]
            flow.extend(_emit_band(before))
        flow.append(s)
        if s in left_of:
            flow.append(left_of[s])
    if remaining:
        flow.extend(_emit_band(remaining))
    return flow, span_set


def order_page(
    boxes: Boxes,
    texts: Sequence[str],
    width: float,
    height: float,
    roles: Mapping[int, Role] | Sequence[Role],
    pairs: Sequence[tuple[int, int]] = (),
    entries: Sequence[tuple[int, int]] = (),
    *,
    asset_boxes: Mapping[Role, Boxes] | None = None,
) -> list[int]:
    """Compute reading order from finalized line roles, couplet pairs, and contents entries."""
    if not boxes:
        return []
    role_map = roles if isinstance(roles, Mapping) else dict(enumerate(roles))
    hm = line_height(boxes)
    spread = split_spread(boxes, width, height)
    order: list[int] = []
    for ids in spread or [list(range(len(boxes)))]:
        id_set = set(ids)
        side_pairs = [(a, b) for a, b in (*pairs, *entries) if a in id_set and b in id_set]
        order.extend(_order(ids, boxes, texts, role_map, side_pairs, hm, asset_boxes=asset_boxes))
    return order


def _flow_runs(
    flow: list[int],
    boxes: Boxes,
    roles: Mapping[int, Role] | None = None,
    separators: set[int] | frozenset[int] = frozenset(),
) -> list[tuple[list[int], float, float]]:
    """Split ``flow`` into monotonic-y column runs returning ``(positions, min_x0, max_x2)``.

    Section headings and spanning separators start/end their own runs so centered or full-width
    dividers above a multi-column section cannot widen a column's horizontal bounds.
    """
    runs: list[list[int]] = []
    prev_y0: float | None = None
    prev_h = 0.0
    prev_sep = False
    for pos, idx in enumerate(flow):
        b = boxes[idx]
        is_sep = (roles is not None and roles.get(idx) == Role.HEADING) or idx in separators
        if not runs or is_sep or prev_sep or (prev_y0 is not None and b[1] < prev_y0 - 0.5 * max(prev_h, 1.0)):
            runs.append([pos])
        else:
            runs[-1].append(pos)
        prev_y0 = b[1]
        prev_h = max(b[3] - b[1], 1.0)
        prev_sep = is_sep
    return [(run, min(boxes[flow[p]][0] for p in run), max(boxes[flow[p]][2] for p in run)) for run in runs]


def _section_starts(
    cur_runs: Sequence[tuple[list[int], float, float]],
    flow: Sequence[int],
    boxes: Boxes,
    roles: Mapping[int, Role],
    *,
    separators: set[int] | frozenset[int] = frozenset(),
    intervening_ys: Sequence[float] = (),
    hm: float = 0.0,
    disjoint_cols: Sequence[tuple[float, float]] = (),
    block_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[list[int], list[float], list[bool]]:
    """Partition flow runs into vertical sections at full-page headings and spanning separators."""
    run_y0 = [min(boxes[flow[p]][1] for p in run) for run, _, _ in cur_runs]
    run_y2 = [max(boxes[flow[p]][3] for p in run) for run, _, _ in cur_runs]
    run_is_sep = [
        all(roles.get(flow[p]) == Role.HEADING or flow[p] in separators for p in run) for run, _, _ in cur_runs
    ]
    section_starts = [0]
    for r_idx in range(1, len(cur_runs)):
        if not run_is_sep[r_idx]:
            continue
        hy = run_y0[r_idx]
        if run_is_sep[r_idx - 1] and section_starts[-1] == r_idx - 1:
            prev_y2 = run_y2[r_idx - 1]
            has_between = any(prev_y2 <= y < hy for y in intervening_ys)
            if not has_between and (hm <= 0.0 or hy - prev_y2 <= 2.5 * hm):
                continue
        if len(disjoint_cols) >= 2:
            r_run, rx0, rx2 = cur_runs[r_idx]
            if not any(flow[p] in separators for p in r_run):
                r_col_hits = [k for k, (cx0, cx2) in enumerate(disjoint_cols) if min(rx2, cx2) > max(rx0, cx0)]
                if len(r_col_hits) == 1:
                    col_k = r_col_hits[0]
                    j = r_idx - 1
                    while j >= 0:
                        _p_run, px0, px2 = cur_runs[j]
                        p_hits = [k for k, (cx0, cx2) in enumerate(disjoint_cols) if min(px2, cx2) > max(px0, cx0)]
                        if len(p_hits) >= 2:
                            break
                        if run_is_sep[j] and p_hits == [col_k]:
                            j -= 1
                            continue
                        j = -1
                        break
                    if j >= 0:
                        continue
                    next_span_idx = len(cur_runs)
                    other_cols_after: set[int] = set()
                    for k in range(r_idx + 1, len(cur_runs)):
                        _k_run, kx0, kx2 = cur_runs[k]
                        k_hits = [c for c, (cx0, cx2) in enumerate(disjoint_cols) if min(kx2, cx2) > max(kx0, cx0)]
                        if len(k_hits) >= 2:
                            next_span_idx = k
                            break
                        if len(k_hits) == 1 and k_hits[0] != col_k:
                            other_cols_after.add(k_hits[0])
                    next_span_y = run_y0[next_span_idx] if next_span_idx < len(cur_runs) else float("inf")
                    has_pending_other_block = any(
                        ab[3] > hy
                        and ab[1] < next_span_y
                        and len(ab_hits := _column_hits(ab[0], ab[2], disjoint_cols)) == 1
                        and ab_hits[0] != col_k
                        and ab_hits[0] not in other_cols_after
                        for ab in block_boxes
                    )
                    if has_pending_other_block:
                        continue
                    _pr, prev_x0, prev_x2 = cur_runs[r_idx - 1]
                    prev_hits = [
                        c for c, (cx0, cx2) in enumerate(disjoint_cols) if min(prev_x2, cx2) > max(prev_x0, cx0)
                    ]
                    if (
                        not other_cols_after
                        and prev_hits == [col_k]
                        and any(
                            len(
                                b_hits := [
                                    c
                                    for c, (cx0, cx2) in enumerate(disjoint_cols)
                                    if min(cur_runs[b][2], cx2) > max(cur_runs[b][1], cx0)
                                ]
                            )
                            == 1
                            and b_hits[0] != col_k
                            for b in range(section_starts[-1], r_idx)
                        )
                    ):
                        continue
        if all(run_y2[j] <= hy for j in range(r_idx)) and all(run_y0[j] >= hy for j in range(r_idx + 1, len(cur_runs))):
            section_starts.append(r_idx)
    return section_starts, run_y0, run_is_sep


def _insert_out_of_flow_blocks(
    flow: list[int],
    kind_ids: list[int],
    boxes: Boxes,
    roles: Mapping[int, Role],
    hm: float,
    *,
    separators: set[int] | frozenset[int] = frozenset(),
    region_boxes: Boxes = (),
) -> None:
    """Insert table/figure-text blocks into ``flow`` within their owning column/run."""
    if not kind_ids:
        return
    line_region: dict[int, tuple[float, float, float, float]] = {}
    if region_boxes:
        for i in kind_ids:
            enclosing_hits = [rb for rb in region_boxes if contains_center(rb, boxes[i])]
            if enclosing_hits:
                best = min(enclosing_hits, key=area)
                line_region[i] = (float(best[0]), float(best[1]), float(best[2]), float(best[3]))

    def _item_box(i: int) -> tuple[float, float, float, float]:
        b = boxes[i]
        rb = line_region.get(i)
        if rb is None:
            return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        return (min(float(b[0]), rb[0]), min(float(b[1]), rb[1]), max(float(b[2]), rb[2]), max(float(b[3]), rb[3]))

    # Group side-by-side tables/figures by column when flow has horizontally disjoint prose columns.
    runs = _flow_runs(flow, boxes, roles, separators)
    block_boxes = [_item_box(i) for i in kind_ids]
    prose_runs = [
        (run, rx0, rx2)
        for run, rx0, rx2 in runs
        if not all(roles.get(flow[p]) == Role.HEADING or flow[p] in separators for p in run)
    ]
    heading_runs = [
        (run, rx0, rx2)
        for run, rx0, rx2 in runs
        if all(roles.get(flow[p]) == Role.HEADING or flow[p] in separators for p in run)
    ]
    col_candidates = prose_runs or runs
    disjoint_cols = _disjoint_column_clusters(
        [(rx0, rx2) for _run, rx0, rx2 in col_candidates],
        bridge_spans=[(rx0, rx2) for _run, rx0, rx2 in heading_runs] if prose_runs else (),
        span_ys=[
            (min(boxes[flow[p]][1] for p in run), max(boxes[flow[p]][3] for p in run)) for run, _, _ in col_candidates
        ],
        bridge_ys=(
            [(min(boxes[flow[p]][1] for p in run), max(boxes[flow[p]][3] for p in run)) for run, _, _ in heading_runs]
            if prose_runs
            else ()
        ),
        concurrent_boxes=block_boxes,
    )
    if len(disjoint_cols) >= 2:
        col_buckets: dict[int, list[int]] = {}
        for i in kind_ids:
            ib = _item_box(i)
            bx0, bx2 = ib[0], ib[2]
            hits = _column_hits(bx0, bx2, disjoint_cols, cell_span=(float(boxes[i][0]), float(boxes[i][2])))
            key = hits[0] if len(hits) == 1 else -1
            col_buckets.setdefault(key, []).append(i)
        ordered_groups = [col_buckets[k] for k in sorted(col_buckets, key=lambda k: (k < 0, k))]
    else:
        ordered_groups = [kind_ids]

    def _is_local_single_col_heading(run: list[int], rx0: float, rx2: float) -> bool:
        if len(disjoint_cols) < 2 or any(flow[p] in separators for p in run):
            return False
        hits = [idx for idx, (cx0, cx2) in enumerate(disjoint_cols) if min(rx2, cx2) > max(rx0, cx0)]
        return len(hits) == 1

    intervening_ys = [boxes[i][1] for i in kind_ids]
    init_starts, init_run_y0, init_is_sep = _section_starts(
        runs,
        flow,
        boxes,
        roles,
        separators=separators,
        intervening_ys=intervening_ys,
        hm=hm,
        disjoint_cols=disjoint_cols,
        block_boxes=block_boxes,
    )
    section_breaks = [init_run_y0[s] for s in init_starts[1:]]
    if (
        runs
        and init_is_sep[0]
        and not _is_local_single_col_heading(*runs[0])
        and all(init_run_y0[j] >= init_run_y0[0] for j in range(1, len(runs)))
    ):
        section_breaks.insert(0, init_run_y0[0])

    for group in ordered_groups:
        sec_buckets: dict[int, list[int]] = {}
        for i in group:
            sec_key = sum(1 for hy in section_breaks if boxes[i][1] >= hy)
            sec_buckets.setdefault(sec_key, []).append(i)
        for sec_key in sorted(sec_buckets):
            for block in _split_vertical_blocks(sec_buckets[sec_key], boxes, hm):
                seq = [i for row in rows(block, boxes, hm) for i in sorted(row, key=lambda i: -boxes[i][2])]
                y0 = min(boxes[i][1] for i in block)
                cell_x0 = float(min(boxes[i][0] for i in block))
                cell_x2 = float(max(boxes[i][2] for i in block))
                bx0, bx2 = cell_x0, cell_x2
                block_regions = {line_region.get(i) for i in block}
                if len(block_regions) == 1:
                    enclosing = next(iter(block_regions))
                    if enclosing is not None:
                        bx0 = min(bx0, enclosing[0])
                        bx2 = max(bx2, enclosing[2])
                cur_runs = _flow_runs(flow, boxes, roles, separators)
                section_starts, run_y0, run_is_sep = _section_starts(
                    cur_runs,
                    flow,
                    boxes,
                    roles,
                    separators=separators,
                    intervening_ys=intervening_ys,
                    hm=hm,
                    disjoint_cols=disjoint_cols,
                    block_boxes=block_boxes,
                )
                if cur_runs and run_is_sep[0] and y0 < run_y0[0]:
                    r0_run, r0_x0, r0_x2 = cur_runs[0]
                    r0_hits = (
                        _column_hits(bx0, bx2, disjoint_cols, cell_span=(cell_x0, cell_x2))
                        if len(disjoint_cols) >= 2
                        else []
                    )
                    if len(r0_hits) == 1:
                        own_x0, own_x2 = disjoint_cols[r0_hits[0]]
                        other_dc = [c for idx, c in enumerate(disjoint_cols) if idx != r0_hits[0]]
                        r0_bx0 = max(bx0, max((ox2 for ox0, ox2 in other_dc if ox2 <= own_x0), default=bx0))
                        r0_bx2 = min(bx2, min((ox0 for ox0, ox2 in other_dc if ox0 >= own_x2), default=bx2))
                    else:
                        r0_bx0, r0_bx2 = bx0, bx2
                    if not _is_local_single_col_heading(r0_run, r0_x0, r0_x2) or min(r0_bx2, r0_x2) > max(
                        r0_bx0, r0_x0
                    ):
                        flow[0:0] = seq
                        continue
                sec_idx = 0
                for s in range(1, len(section_starts)):
                    if y0 >= run_y0[section_starts[s]]:
                        sec_idx = s
                    else:
                        break
                sec_lo = section_starts[sec_idx]
                sec_hi = section_starts[sec_idx + 1] if sec_idx + 1 < len(section_starts) else len(cur_runs)
                sec_runs = cur_runs[sec_lo:sec_hi]

                sec_prose_spans = [
                    (rx0, rx2) for offset, (_run, rx0, rx2) in enumerate(sec_runs) if not run_is_sep[sec_lo + offset]
                ]
                sec_prose_ys = [
                    (min(boxes[flow[p]][1] for p in run), max(boxes[flow[p]][3] for p in run))
                    for offset, (run, _rx0, _rx2) in enumerate(sec_runs)
                    if not run_is_sep[sec_lo + offset]
                ]
                sec_heading_spans = [
                    (rx0, rx2) for offset, (_run, rx0, rx2) in enumerate(sec_runs) if run_is_sep[sec_lo + offset]
                ]
                sec_heading_ys = [
                    (min(boxes[flow[p]][1] for p in run), max(boxes[flow[p]][3] for p in run))
                    for offset, (run, _rx0, _rx2) in enumerate(sec_runs)
                    if run_is_sep[sec_lo + offset]
                ]
                sec_block_boxes = [
                    ab
                    for ab in block_boxes
                    if (sec_idx == 0 or ab[1] >= run_y0[sec_lo]) and (sec_hi >= len(cur_runs) or ab[1] < run_y0[sec_hi])
                ]
                sec_cols = _disjoint_column_clusters(
                    sec_prose_spans,
                    bridge_spans=sec_heading_spans,
                    span_ys=sec_prose_ys,
                    bridge_ys=sec_heading_ys,
                    concurrent_boxes=sec_block_boxes,
                )
                eff_bx0, eff_bx2 = bx0, bx2
                if len(sec_cols) >= 2:
                    hit_indices = _column_hits(bx0, bx2, sec_cols, cell_span=(cell_x0, cell_x2))
                    if len(hit_indices) == 1:
                        own_x0, own_x2 = sec_cols[hit_indices[0]]
                        other_col_spans = [c for idx, c in enumerate(sec_cols) if idx != hit_indices[0]]
                        eff_bx0 = max(bx0, max((ox2 for ox0, ox2 in other_col_spans if ox2 <= own_x0), default=bx0))
                        eff_bx2 = min(bx2, min((ox0 for ox0, ox2 in other_col_spans if ox0 >= own_x2), default=bx2))
                        col_x0, col_x2 = min(eff_bx0, own_x0), max(eff_bx2, own_x2)
                    else:
                        hit_set = set(hit_indices)
                        other_col_spans = [c for idx, c in enumerate(sec_cols) if idx not in hit_set]
                        col_x0, col_x2 = eff_bx0, eff_bx2
                else:
                    other_col_spans = [
                        (rx0, rx2)
                        for offset, (_run, rx0, rx2) in enumerate(sec_runs)
                        if not run_is_sep[sec_lo + offset] and min(eff_bx2, rx2) <= max(eff_bx0, rx0)
                    ]
                    col_body_spans = [
                        (rx0, rx2)
                        for offset, (_run, rx0, rx2) in enumerate(sec_runs)
                        if not run_is_sep[sec_lo + offset]
                        and min(eff_bx2, rx2) > max(eff_bx0, rx0)
                        and not any(min(rx2, ox2) > max(rx0, ox0) for ox0, ox2 in other_col_spans)
                    ]
                    col_x0 = min((eff_bx0, *(rx0 for rx0, _ in col_body_spans)))
                    col_x2 = max((eff_bx2, *(rx2 for _, rx2 in col_body_spans)))
                col_matching = [
                    (offset, run)
                    for offset, (run, rx0, rx2) in enumerate(sec_runs)
                    if (
                        not run_is_sep[sec_lo + offset]
                        and (
                            min(eff_bx2, rx2) > max(eff_bx0, rx0)
                            or (
                                min(col_x2, rx2) > max(col_x0, rx0)
                                and not any(min(rx2, ox2) > max(rx0, ox0) for ox0, ox2 in other_col_spans)
                            )
                        )
                    )
                    or (
                        run_is_sep[sec_lo + offset]
                        and min(col_x2, rx2) > max(col_x0, rx0)
                        and not any(flow[p] in separators for p in run)
                        and not any(min(rx2, ox2) > max(rx0, ox0) for ox0, ox2 in other_col_spans)
                    )
                ]
                matching_runs = [run for _, run in col_matching] or [
                    run for run, rx0, rx2 in sec_runs if min(eff_bx2, rx2) > max(eff_bx0, rx0)
                ]
                if len(matching_runs) > 1:
                    # Prefer runs whose individual lines belong to the owning column (while keeping matched
                    # local column headings) so an unhinted full-width line in one run cannot steal another
                    # column's block.
                    local_head_runs = {id(run) for offset, run in col_matching if run_is_sep[sec_lo + offset]}
                    narrow_matches = [
                        run
                        for run in matching_runs
                        if id(run) in local_head_runs
                        or sum(
                            1
                            for p in run
                            if min(col_x2, boxes[flow[p]][2]) > max(col_x0, boxes[flow[p]][0])
                            and not any(
                                min(boxes[flow[p]][2], ox2) > max(boxes[flow[p]][0], ox0)
                                for ox0, ox2 in other_col_spans
                            )
                        )
                        > len(run) / 2
                    ]
                    if narrow_matches:
                        matching_runs = narrow_matches
                if matching_runs:
                    at = next(
                        (
                            pos
                            for run in matching_runs
                            for pos in run
                            if boxes[flow[pos]][1] > y0 and roles[flow[pos]] != Role.CAPTION
                        ),
                        matching_runs[-1][-1] + 1,
                    )
                elif sec_runs:
                    at = sec_runs[-1][0][-1] + 1
                else:
                    at = next(
                        (k for k, i in enumerate(flow) if boxes[i][1] > y0 and roles[i] != Role.CAPTION),
                        len(flow),
                    )
                flow[at:at] = seq


def _order(ids, boxes, texts, roles, pairs, hm, *, asset_boxes: Mapping[Role, Boxes] | None = None) -> list[int]:
    """Reading order per page:
    Header -> Matn (RTL columns) -> Sharh/Body/Headings/Poetry (with tables & figure text inline)
    -> Marginalia (RTL columns) -> Footnotes (numbered or RTL columns) -> Page numbers.
    """
    left_of = dict(pairs)

    # Classical matn layer comes first on the page before its sharh commentary,
    # keeping any chapter/section headings printed above the matn box ahead of it.
    matn_ids = [i for i in ids if roles[i] == Role.MATN and i not in left_of.values()]
    matn_flow: list[int] = []
    for col in columns(matn_ids, boxes, hm):
        for i in sorted(col, key=lambda i: boxes[i][1]):
            matn_flow.append(i)
            if i in left_of:
                matn_flow.append(left_of[i])

    pre_matn_headings: list[int] = []
    if matn_ids:
        matn_top = min(boxes[i][1] for i in matn_ids)
        pre_matn_headings = sorted(
            (i for i in ids if roles[i] == Role.HEADING and boxes[i][3] <= matn_top + 0.25 * hm),
            key=lambda i: (boxes[i][1], -boxes[i][2]),
        )
    pre_set = set(pre_matn_headings)

    # Only keep headers genuinely sitting above body/heading text; any header below joins vertical flow.
    first_content_y = min(
        (boxes[i][1] for i in ids if roles[i] in (*FLOWING, Role.MATN)),
        default=float("inf"),
    )
    raw_headers = [i for i in ids if roles[i] == Role.HEADER]
    header = sorted(
        (i for i in raw_headers if boxes[i][1] <= first_content_y + 0.3 * hm),
        key=lambda i: (boxes[i][1], -boxes[i][2]),
    )
    late_headers = [i for i in raw_headers if i not in header]

    main = [
        i for i in ids if (roles[i] in FLOWING or i in late_headers) and i not in left_of.values() and i not in pre_set
    ]
    flow, separators = _order_flow(main, boxes, roles, hm, left_of)
    for kind in (Role.TABLE, Role.FIGURE_TEXT):
        _insert_out_of_flow_blocks(
            flow,
            [i for i in ids if roles[i] == kind],
            boxes,
            roles,
            hm,
            separators=separators,
            region_boxes=asset_boxes.get(kind, ()) if asset_boxes else (),
        )
    marginalia = [
        i
        for col in columns([i for i in ids if roles[i] == Role.MARGINALIA], boxes, hm)
        for i in sorted(col, key=lambda i: boxes[i][1])
    ]
    notes = [
        i
        for col in columns([i for i in ids if roles[i] == Role.FOOTNOTE], boxes, hm)
        for i in sorted(col, key=lambda i: boxes[i][1])
    ]
    notes = _by_note_number(notes, texts)
    numbers = [i for i in ids if roles[i] == Role.PAGE_NUMBER]
    return header + pre_matn_headings + matn_flow + flow + marginalia + notes + numbers
