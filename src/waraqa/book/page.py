"""One page, analysed: its lines (box, text, role), reading order, couplets and assets (pictures, tables, ...)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from ._paths import _is_valid_sha256_hex
from .geometry import contains_center
from .roles import OUT_OF_FLOW, Role

SCHEMA_VERSION = 1
# Earlier readers would silently recompute layout on the wrong grid.
SCALED_PAGE_VERSION = 2
_Bounds = tuple[int, int, int, int]
_GlyphSlot = tuple[str, float, float, float, float]


def _x_overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0])


def plan_inline_assets(
    order: Sequence[int],
    lines: Sequence[Line],
    assets: Sequence[Asset],
    *,
    anchor_asset: Callable[[Asset], bool] | None = None,
) -> tuple[dict[int, list[int]], list[int]]:
    """Anchor assets to their first contained line in reading order, leaving others unanchored."""
    anchored: dict[int, list[int]] = {}
    unanchored: list[int] = []
    for k in sorted(range(len(assets)), key=lambda idx: assets[idx].box[1]):
        asset = assets[k]
        first_line: int | None = None
        if anchor_asset is None or anchor_asset(asset):
            for i in order:
                if contains_center(asset.box, lines[i].box):
                    first_line = i
                    break
        if first_line is not None:
            anchored.setdefault(first_line, []).append(k)
        else:
            unanchored.append(k)
    return anchored, unanchored


def spread_sides(
    lines: Sequence[Line],
    assets: Sequence[Asset],
    page_width: int,
    page_height: int,
) -> tuple[list[int], list[int]]:
    """Assign each line and asset to spread side ``0`` (right leaf) or ``1`` (left leaf)."""
    if page_width > 0 and page_height > 0 and lines:
        from .rules import spread_gutter

        spread = spread_gutter([line.box for line in lines], page_width, page_height)
        if spread is not None:
            right_set = set(spread[0])
            gutter = spread[2]
            line_sides = [0 if idx in right_set else 1 for idx in range(len(lines))]
            asset_sides = [0 if (a.box[0] + a.box[2]) / 2 >= gutter else 1 for a in assets]
            return line_sides, asset_sides
    return [0] * len(lines), [0] * len(assets)


def flow_run_metadata(
    order: Sequence[int],
    lines: Sequence[Line],
    flow_indices: Sequence[int],
    *,
    line_sides: Sequence[int] | None = None,
) -> tuple[dict[int, int], list[tuple[int, int, int]], list[bool]]:
    """Group flowing line indices into monotonic-y runs returning ``(line_to_run, run_bounds, run_is_heading)``.

    Each element in ``run_bounds`` is ``(min_x0, min_y0, max_x2)`` for that run, and
    ``run_is_heading[r]`` is ``True`` when every line in run ``r`` has role ``Role.HEADING``.
    """
    line_to_run: dict[int, int] = {}
    runs: list[list[int]] = []
    run_x_spans: list[tuple[int, int, int]] = []
    prev_y0: int | None = None
    prev_h = 0
    prev_heading = False
    prev_side: int | None = None
    for i in flow_indices:
        box = lines[i].box
        is_heading = lines[i].role == Role.HEADING
        side = line_sides[i] if line_sides is not None else 0
        spans_prior_column = False
        if runs and prev_side == side:
            cur_x0, cur_x2 = run_x_spans[-1][1], run_x_spans[-1][2]
            if min(box[2], cur_x2) > max(box[0], cur_x0):
                spans_prior_column = any(
                    r_side == side and min(cur_x2, rx2) <= max(cur_x0, rx0) and min(box[2], rx2) > max(box[0], rx0)
                    for r_side, rx0, rx2 in run_x_spans[:-1]
                )
        if (
            not runs
            or is_heading
            or prev_heading
            or spans_prior_column
            or (prev_side is not None and side != prev_side)
            or (prev_y0 is not None and box[1] < prev_y0 - 0.5 * max(prev_h, 1))
        ):
            runs.append([i])
            run_x_spans.append((side, box[0], box[2]))
        else:
            runs[-1].append(i)
            r_side, cur_x0, cur_x2 = run_x_spans[-1]
            run_x_spans[-1] = (r_side, min(cur_x0, box[0]), max(cur_x2, box[2]))
        line_to_run[i] = len(runs) - 1
        prev_y0 = box[1]
        prev_h = max(box[3] - box[1], 1)
        prev_heading = is_heading
        prev_side = side

    # Separate leading/trailing spanning prose around rewound side-by-side columns on the same
    # spread side so each column keeps tight horizontal bounds even when both an introduction
    # and a full-width continuation appear around the columns.
    work: list[tuple[int, list[int]]] = [(run_x_spans[idx][0], run) for idx, run in enumerate(runs)]
    r_idx = 0
    while r_idx + 1 < len(work):
        side_a, run_a = work[r_idx]
        side_b, run_b = work[r_idx + 1]
        if side_a != side_b:
            r_idx += 1
            continue
        first_b_box = lines[run_b[0]].box
        last_a_box = lines[run_a[-1]].box
        a_y2 = max(lines[idx].box[3] for idx in run_a)
        if first_b_box[1] >= a_y2 or _x_overlaps(last_a_box, first_b_box):
            r_idx += 1
            continue
        bx0, bx2 = first_b_box[0], first_b_box[2]
        for idx in run_b[1:]:
            b = lines[idx].box
            if b[1] >= a_y2 or _x_overlaps(last_a_box, b):
                break
            bx0 = min(bx0, b[0])
            bx2 = max(bx2, b[2])
        b_seed = (bx0, 0, bx2, 0)
        suffix_start = len(run_a)
        ax0, ax2 = last_a_box[0], last_a_box[2]
        while suffix_start > 0:
            b = lines[run_a[suffix_start - 1]].box
            if _x_overlaps(b, b_seed):
                break
            ax0 = min(ax0, b[0])
            ax2 = max(ax2, b[2])
            suffix_start -= 1
        a_span = (ax0, 0, ax2, 0)
        prefix_end = 0
        bx0, bx2 = first_b_box[0], first_b_box[2]
        while prefix_end < len(run_b):
            b = lines[run_b[prefix_end]].box
            if _x_overlaps(b, a_span):
                break
            bx0 = min(bx0, b[0])
            bx2 = max(bx2, b[2])
            prefix_end += 1
        a_is_heading = all(lines[idx].role == Role.HEADING for idx in run_a)
        b_is_heading = all(lines[idx].role == Role.HEADING for idx in run_b)
        split_a = not a_is_heading and 0 < suffix_start < len(run_a)
        split_b = not b_is_heading and 0 < prefix_end < len(run_b)
        if (
            0 <= suffix_start < len(run_a)
            and 0 < prefix_end <= len(run_b)
            and min(ax2, bx2) <= max(ax0, bx0)
            and (split_a or split_b)
        ):
            replacement: list[tuple[int, list[int]]] = []
            if split_a:
                replacement.append((side_a, run_a[:suffix_start]))
                replacement.append((side_a, run_a[suffix_start:]))
            else:
                replacement.append((side_a, run_a))
            if split_b:
                replacement.append((side_b, run_b[:prefix_end]))
                replacement.append((side_b, run_b[prefix_end:]))
            else:
                replacement.append((side_b, run_b))
            work[r_idx : r_idx + 2] = replacement
            r_idx += len(replacement) - 1
            continue
        r_idx += 1

    # Re-split trailing full-width continuations that became distinguishable from a prior column once
    # a leading full-width introduction was separated from that column above.
    final_runs: list[list[int]] = []
    final_spans: list[tuple[int, int, int]] = []
    for side, run in work:
        cur: list[int] = []
        cur_x0 = 0
        cur_x2 = 0
        for idx in run:
            box = lines[idx].box
            if cur and min(box[2], cur_x2) > max(box[0], cur_x0):
                spans_prior = any(
                    r_side == side and min(cur_x2, rx2) <= max(cur_x0, rx0) and min(box[2], rx2) > max(box[0], rx0)
                    for r_side, rx0, rx2 in final_spans
                )
                if spans_prior:
                    final_runs.append(cur)
                    final_spans.append((side, cur_x0, cur_x2))
                    cur = [idx]
                    cur_x0, cur_x2 = box[0], box[2]
                    continue
            if not cur:
                cur = [idx]
                cur_x0, cur_x2 = box[0], box[2]
            else:
                cur.append(idx)
                cur_x0 = min(cur_x0, box[0])
                cur_x2 = max(cur_x2, box[2])
        if cur:
            final_runs.append(cur)
            final_spans.append((side, cur_x0, cur_x2))

    runs = final_runs
    line_to_run = {idx: r_idx for r_idx, run in enumerate(runs) for idx in run}
    bounds = [
        (
            min(lines[idx].box[0] for idx in run),
            min(lines[idx].box[1] for idx in run),
            max(lines[idx].box[2] for idx in run),
        )
        for run in runs
    ]
    is_heading_run = [all(lines[idx].role == Role.HEADING for idx in run) for run in runs]
    return line_to_run, bounds, is_heading_run


def _column_hits(
    bx0: float,
    bx2: float,
    cols: Sequence[tuple[float, float]],
    *,
    cell_span: tuple[float, float] | None = None,
) -> list[int]:
    """Return indices of columns meaningfully overlapped by ``(bx0, bx2)``.

    A minor overhang into an adjacent column (< 25% of the narrower span and < 25% of the
    primary overlap) is ignored when another column owns the cells or holds substantial overlap.
    """
    bw = max(0.0, bx2 - bx0)
    raw: list[tuple[int, float, float]] = []
    for idx, (cx0, cx2) in enumerate(cols):
        ov = min(bx2, cx2) - max(bx0, cx0)
        if ov > 0.0:
            raw.append((idx, ov, max(0.0, cx2 - cx0)))
    if len(raw) <= 1:
        return [idx for idx, _, _ in raw]
    if cell_span is not None:
        c0, c2 = cell_span
        cell_hits = [idx for idx, (cx0, cx2) in enumerate(cols) if min(c2, cx2) > max(c0, cx0)]
        if len(cell_hits) == 1:
            owner = cell_hits[0]
            own_ov = next((ov for idx, ov, _ in raw if idx == owner), 0.0)
            if own_ov > 0.0 and all(
                ov < 0.25 * min(bw, cw) and ov < 0.25 * own_ov for idx, ov, cw in raw if idx != owner
            ):
                return [owner]
    max_ov = max(ov for _, ov, _ in raw)
    strong = [idx for idx, ov, cw in raw if ov >= 0.25 * min(bw, cw) or ov >= 0.25 * max_ov]
    return strong if strong else [idx for idx, _, _ in raw]


def _disjoint_column_clusters(
    spans: Sequence[tuple[float, float]],
    *,
    bridge_spans: Sequence[tuple[float, float]] = (),
    span_ys: Sequence[tuple[float, float]] | None = None,
    bridge_ys: Sequence[tuple[float, float]] | None = None,
    concurrent_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> list[tuple[float, float]]:
    """Build maximal horizontally disjoint column clusters without letting multi-column spans merge them."""
    has_ys = span_ys is not None and len(span_ys) == len(spans)
    picked: list[tuple[int, float, float]] = []
    for idx, (x0, x2) in sorted(enumerate(spans), key=lambda item: (item[1][1] - item[1][0], item[0])):
        if not any(min(x2, cx2) > max(x0, cx0) for _, cx0, cx2 in picked):
            picked.append((idx, x0, x2))
    picked.sort()
    clusters: list[list[float]] = [[cx0, cx2] for _, cx0, cx2 in picked]
    cluster_members: list[set[int]] = [{idx} for idx, _, _ in picked]
    if len(clusters) >= 2:
        prose_bridges: list[tuple[float, float, tuple[float, float] | None, bool]] = [
            (x0, x2, None, False) for x0, x2 in sorted(spans, key=lambda s: s[1] - s[0])
        ]
        heading_bridges: list[tuple[float, float, tuple[float, float] | None, bool]] = []
        if has_ys and bridge_ys is not None and len(bridge_ys) == len(bridge_spans):
            heading_bridges = [
                (x0, x2, by, True)
                for (x0, x2), by in sorted(zip(bridge_spans, bridge_ys), key=lambda item: item[0][1] - item[0][0])
            ]
        all_bridges = [*prose_bridges, *heading_bridges]

        def _cluster_ys(k: int) -> list[tuple[float, float]]:
            assert span_ys is not None
            ys = [span_ys[i] for i in cluster_members[k]]
            col_spans = [(ox0, ox2) for ox0, ox2 in clusters]
            for bx0, by0, bx2, by2 in concurrent_boxes:
                box_hits = _column_hits(bx0, bx2, col_spans)
                if box_hits == [k]:
                    ys.append((by0, by2))
            return ys

        changed = True
        while changed:
            changed = False
            for idx, (x0, x2) in enumerate(spans):
                hits = [k for k, (cx0, cx2) in enumerate(clusters) if min(x2, cx2) > max(x0, cx0)]
                if len(hits) == 1:
                    k = hits[0]
                    nx0, nx2 = min(clusters[k][0], x0), max(clusters[k][1], x2)
                    if not any(
                        min(nx2, clusters[j][1]) > max(nx0, clusters[j][0]) for j in range(len(clusters)) if j != k
                    ):
                        cluster_members[k].add(idx)
                        if (nx0, nx2) != (clusters[k][0], clusters[k][1]):
                            clusters[k][0], clusters[k][1] = nx0, nx2
                            changed = True
            if not changed and len(clusters) >= 3:
                for x0, x2, by, is_heading_bridge in all_bridges:
                    hits = [k for k, (cx0, cx2) in enumerate(clusters) if min(x2, cx2) > max(x0, cx0)]
                    if not (1 < len(hits) < len(clusters)):
                        continue
                    mx0 = min(x0, *(clusters[k][0] for k in hits))
                    mx2 = max(x2, *(clusters[k][1] for k in hits))
                    others = [clusters[j] for j in range(len(clusters)) if j not in hits]
                    if any(min(mx2, ox2) > max(mx0, ox0) for ox0, ox2 in others):
                        continue
                    if has_ys:
                        hit_ys = [_cluster_ys(k) for k in hits]
                        if any(
                            min(ay2, by2) > max(ay0, by0)
                            for a_idx, ys_a in enumerate(hit_ys)
                            for ys_b in hit_ys[a_idx + 1 :]
                            for ay0, ay2 in ys_a
                            for by0, by2 in ys_b
                        ):
                            continue
                        if is_heading_bridge:
                            assert by is not None
                            all_hit_ys = [iv for ys in hit_ys for iv in ys]
                            if not (
                                any(iv[1] <= by[0] for iv in all_hit_ys) and any(iv[0] >= by[1] for iv in all_hit_ys)
                            ):
                                continue
                    if not has_ys:
                        other_widths = [ox2 - ox0 for ox0, ox2 in others]
                        other_widths.extend(sx2 - sx0 for sx0, sx2 in spans if min(mx2, sx2) <= max(mx0, sx0))
                        ref_other_w = max(other_widths, default=0.0)
                        if not (ref_other_w > 0.0 and (mx2 - mx0) <= 1.6 * ref_other_w):
                            continue
                    clusters[hits[0]] = [mx0, mx2]
                    for k in hits[1:]:
                        cluster_members[hits[0]].update(cluster_members[k])
                    for k in reversed(hits[1:]):
                        del clusters[k]
                        del cluster_members[k]
                    changed = True
                    break
    return [(c[0], c[1]) for c in clusters]


def flow_run_section_end_ys(
    lines: Sequence[Line],
    flow_indices: Sequence[int],
    line_to_run: Mapping[int, int],
    run_bounds: Sequence[tuple[int, int, int]],
    run_is_heading: Sequence[bool],
    *,
    page_width: int = 0,
    page_height: int = 0,
    line_sides: Sequence[int] | None = None,
    unanchored_assets: Sequence[tuple[int, tuple[int, int, int, int]]] = (),
) -> list[int | None]:
    """Return the vertical section end ``y0`` (next section heading) for each flow run, per spread side."""
    n_runs = len(run_bounds)
    run_y2 = [b[1] for b in run_bounds]
    run_members: list[list[int]] = [[] for _ in range(n_runs)]
    for i in flow_indices:
        r = line_to_run[i]
        run_y2[r] = max(run_y2[r], lines[i].box[3])
        run_members[r].append(i)

    run_groups: list[tuple[int, list[int]]]
    if line_sides is not None:
        side0 = [r for r in range(n_runs) if run_members[r] and line_sides[run_members[r][0]] == 0]
        side1 = [r for r in range(n_runs) if run_members[r] and line_sides[run_members[r][0]] != 0]
        run_groups = [(side, g) for side, g in ((0, side0), (1, side1)) if g]
    elif page_width > 0 and page_height > 0 and lines:
        from .rules import split_spread

        spread = split_spread([line.box for line in lines], page_width, page_height)
        if spread is not None:
            right_set = set(spread[0])
            side0 = [r for r in range(n_runs) if run_members[r] and run_members[r][0] in right_set]
            side1 = [r for r in range(n_runs) if run_members[r] and run_members[r][0] not in right_set]
            run_groups = [(side, g) for side, g in ((0, side0), (1, side1)) if g]
        else:
            run_groups = [(0, list(range(n_runs)))]
    else:
        run_groups = [(0, list(range(n_runs)))]

    end_ys: list[int | None] = [None] * n_runs
    for side, group in run_groups:
        side_asset_boxes = [box for a_side, box in unanchored_assets if a_side == side]
        prose_runs = [r for r in group if not run_is_heading[r]]
        heading_runs = [r for r in group if run_is_heading[r]]
        col_runs = prose_runs or heading_runs
        col_spans = [(float(run_bounds[r][0]), float(run_bounds[r][2])) for r in col_runs]
        col_ys = [(float(run_bounds[r][1]), float(run_y2[r])) for r in col_runs]
        heading_spans = [(float(run_bounds[r][0]), float(run_bounds[r][2])) for r in heading_runs]
        heading_ys = [(float(run_bounds[r][1]), float(run_y2[r])) for r in heading_runs]
        disjoint_cols = _disjoint_column_clusters(
            col_spans,
            bridge_spans=heading_spans if prose_runs else (),
            span_ys=col_ys,
            bridge_ys=heading_ys if prose_runs else (),
            concurrent_boxes=[(float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])) for ab in side_asset_boxes],
        )
        section_starts = [0]
        for pos in range(1, len(group)):
            r_idx = group[pos]
            if not run_is_heading[r_idx]:
                continue
            prev_r = group[pos - 1]
            hy = run_bounds[r_idx][1]
            if run_is_heading[prev_r] and section_starts[-1] == pos - 1:
                has_intervening_asset = any(run_y2[prev_r] <= 0.5 * (ab[1] + ab[3]) <= hy for ab in side_asset_boxes)
                if not has_intervening_asset:
                    continue
            if len(disjoint_cols) >= 2:
                rx0, _, rx2 = run_bounds[r_idx]
                r_col_hits = [k for k, (cx0, cx2) in enumerate(disjoint_cols) if min(rx2, cx2) > max(rx0, cx0)]
                if len(r_col_hits) == 1:
                    col_k = r_col_hits[0]
                    j = pos - 1
                    while j >= 0:
                        px0, _, px2 = run_bounds[group[j]]
                        p_hits = [k for k, (cx0, cx2) in enumerate(disjoint_cols) if min(px2, cx2) > max(px0, cx0)]
                        if len(p_hits) >= 2:
                            break
                        if run_is_heading[group[j]] and p_hits == [col_k]:
                            j -= 1
                            continue
                        j = -1
                        break
                    if j >= 0:
                        continue
                    next_span_idx = len(group)
                    other_cols_after: set[int] = set()
                    for k in range(pos + 1, len(group)):
                        kx0, _, kx2 = run_bounds[group[k]]
                        k_hits = [c for c, (cx0, cx2) in enumerate(disjoint_cols) if min(kx2, cx2) > max(kx0, cx0)]
                        if len(k_hits) >= 2:
                            next_span_idx = k
                            break
                        if len(k_hits) == 1 and k_hits[0] != col_k:
                            other_cols_after.add(k_hits[0])
                    next_span_y = (
                        float(run_bounds[group[next_span_idx]][1]) if next_span_idx < len(group) else float("inf")
                    )
                    has_pending_other_asset = any(
                        ab[3] > hy
                        and ab[1] < next_span_y
                        and len(ab_hits := _column_hits(ab[0], ab[2], disjoint_cols)) == 1
                        and ab_hits[0] != col_k
                        and ab_hits[0] not in other_cols_after
                        for ab in side_asset_boxes
                    )
                    if has_pending_other_asset:
                        continue
                    prev_x0, _, prev_x2 = run_bounds[prev_r]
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
                                    if min(run_bounds[group[b]][2], cx2) > max(run_bounds[group[b]][0], cx0)
                                ]
                            )
                            == 1
                            and b_hits[0] != col_k
                            for b in range(section_starts[-1], pos)
                        )
                    ):
                        continue
            if all(run_y2[group[j]] <= hy for j in range(pos)) and all(
                run_bounds[group[j]][1] >= hy for j in range(pos + 1, len(group))
            ):
                section_starts.append(pos)
        for s_idx, start_pos in enumerate(section_starts[:-1]):
            next_pos = section_starts[s_idx + 1]
            sec_end_y = run_bounds[group[next_pos]][1]
            for pos in range(start_pos, next_pos):
                end_ys[group[pos]] = sec_end_y
    return end_ys


def _is_minor_column_graze(
    box_a: tuple[int, int, int, int] | tuple[int, int, int],
    box_b: tuple[int, int, int, int] | tuple[int, int, int],
    primary_col: tuple[int, int] | tuple[float, float],
) -> bool:
    """Return True when ``box_a`` does not meaningfully overlap ``box_b`` given ``primary_col``."""
    ax0, ax2 = box_a[0], box_a[2]
    bx0, bx2 = box_b[0], box_b[2]
    ov_b = min(ax2, bx2) - max(ax0, bx0)
    if ov_b <= 0:
        return True
    aw = max(0, ax2 - ax0)
    bw = max(0, bx2 - bx0)
    px0, px2 = primary_col
    pw = max(0.0, px2 - px0)
    ov_p = min(ax2, px2) - max(ax0, px0)
    return ov_p >= 0.25 * min(aw, pw) and ov_b < 0.25 * min(aw, bw) and ov_b < 0.25 * ov_p


def _anchor_transition_box(
    prev_bounds: tuple[int, int, int],
    anchor_box: tuple[int, int, int, int],
    upcoming_runs: Sequence[tuple[tuple[int, int, int], bool]],
    *,
    section_end_y: int | None = None,
) -> tuple[tuple[int, int, int, int], bool]:
    """Return ``(effective_anchor_box, is_disjoint_col)`` for an anchor relative to ``prev_bounds``."""
    prev_x0, _, prev_x2 = prev_bounds
    ax0, ay0, ax2, ay2 = anchor_box
    ov_prev = min(ax2, prev_x2) - max(ax0, prev_x0)
    disjoint_upcoming: list[tuple[int, int, int]] = []
    side_left: bool | None = None
    last_y0 = ay0
    for rb, _is_heading in upcoming_runs:
        rx0, ry0, rx2 = rb
        if section_end_y is not None and ry0 >= section_end_y:
            break
        if ry0 < last_y0:
            break
        if rx2 <= prev_x0:
            if side_left is False:
                break
            side_left = True
            disjoint_upcoming.append(rb)
            last_y0 = ry0
        elif rx0 >= prev_x2:
            if side_left is True:
                break
            side_left = False
            disjoint_upcoming.append(rb)
            last_y0 = ry0
        else:
            break
    if ov_prev <= 0:
        if disjoint_upcoming:
            ux0 = min(rb[0] for rb in disjoint_upcoming)
            ux2 = max(rb[2] for rb in disjoint_upcoming)
            aw = max(0, ax2 - ax0)
            uw = max(0, ux2 - ux0)
            ov_u = min(ax2, ux2) - max(ax0, ux0)
            if ov_u >= 0.25 * min(aw, uw):
                if side_left:
                    return (min(ax0, ux0), ay0, min(ax2, ux2), ay2), True
                return (max(ax0, ux0), ay0, max(ax2, ux2), ay2), True
        return anchor_box, True
    if not disjoint_upcoming:
        return anchor_box, False
    ux0 = min(rb[0] for rb in disjoint_upcoming)
    ux2 = max(rb[2] for rb in disjoint_upcoming)
    if not _is_minor_column_graze(anchor_box, (prev_x0, 0, prev_x2), (ux0, ux2)):
        return anchor_box, False
    if side_left:
        return (min(ax0, ux0), ay0, min(ax2, ux2), ay2), True
    return (max(ax0, ux0), ay0, max(ax2, ux2), ay2), True


def should_emit_unanchored_before_box(
    asset: Asset,
    target_box: tuple[int, int, int, int],
    remaining_boxes: Sequence[tuple[int, int, int, int]],
    *,
    target_col: tuple[int, int] | None = None,
) -> bool:
    """Return True when an unanchored asset belongs immediately before ``target_box`` in reading order."""
    if asset.box[1] >= target_box[1]:
        return False
    ax0, _, ax2, _ = asset.box
    tx0, _, tx2, _ = target_box
    aw = max(0, ax2 - ax0)
    tw = max(0, tx2 - tx0)
    ov_target = min(ax2, tx2) - max(ax0, tx0)
    if target_col is not None:
        tc0, tc2 = target_col
        for future in remaining_boxes:
            fx0, _, fx2, _ = future
            if (
                min(fx2, tc2) <= max(fx0, tc0)
                and _is_minor_column_graze(target_box, future, target_col)
                and _is_minor_column_graze(asset.box, (tc0, 0, tc2), (fx0, fx2))
            ):
                return False
    if ov_target > 0:
        if ov_target < 0.25 * min(aw, tw):
            for future in remaining_boxes:
                fx0, _, fx2, _ = future
                ov_future = min(ax2, fx2) - max(ax0, fx0)
                fw = max(0, fx2 - fx0)
                if ov_future < 0.25 * min(aw, fw) or ov_target >= 0.25 * ov_future:
                    continue
                ov_ft = min(fx2, tx2) - max(fx0, tx0)
                if ov_ft <= 0 or (ov_ft < 0.25 * min(fw, tw) and ov_ft < 0.25 * ov_future):
                    return False
        return True
    for future in remaining_boxes:
        fx0, _, fx2, _ = future
        ov_future = min(ax2, fx2) - max(ax0, fx0)
        if ov_future <= 0:
            continue
        fw = max(0, fx2 - fx0)
        ov_ft = min(fx2, tx2) - max(fx0, tx0)
        if ov_ft <= 0 or (ov_ft < 0.25 * min(fw, tw) and ov_ft < 0.25 * ov_future):
            return False
    return True


def should_emit_unanchored(
    asset: Asset,
    line: Line,
    remaining_boxes: Sequence[tuple[int, int, int, int]],
) -> bool:
    """Return True when an unanchored asset belongs immediately before ``line`` in reading order."""
    return should_emit_unanchored_before_box(asset, line.box, remaining_boxes)


def incoming_anchor_column_bounds(
    prev_bounds: tuple[int, int, int],
    anchor_box: tuple[int, int, int, int],
    next_run_bounds: tuple[int, int, int] | None,
) -> tuple[int, int, int]:
    """Expand a narrow anchored asset to its incoming column's horizontal extent when disjoint from ``prev_bounds``."""
    prev_x0, _, prev_x2 = prev_bounds
    ax0, ay0, ax2 = anchor_box[0], anchor_box[1], anchor_box[2]
    if next_run_bounds is not None:
        nx0, _, nx2 = next_run_bounds
        if (ax2 <= prev_x0 and nx2 <= prev_x0) or (ax0 >= prev_x2 and nx0 >= prev_x2):
            return min(ax0, nx0), ay0, max(ax2, nx2)
    return ax0, ay0, ax2


def outgoing_column_bounds(
    prev_bounds: tuple[int, int, int],
    curr_box: tuple[int, int, int] | tuple[int, int, int, int],
    prior_runs: Sequence[tuple[tuple[int, int, int], int | None]],
    *,
    section_end_y: int | None = None,
) -> tuple[int, int, int]:
    """Expand a narrow finishing run across preceding same-column runs when disjoint from ``curr_box``."""
    prev_x0, prev_y0, prev_x2 = prev_bounds
    cx0, _, cx2 = curr_box[0], curr_box[1], curr_box[2]
    if not (prev_x2 <= cx0 or prev_x0 >= cx2):
        return prev_bounds
    right_of_curr = prev_x0 >= cx2
    ox0, ox2 = prev_x0, prev_x2
    cur_top = prev_y0
    for (rx0, ry0, rx2), r_sec_end in prior_runs:
        if r_sec_end != section_end_y or ry0 >= cur_top:
            break
        same_side = (rx0 >= cx2) if right_of_curr else (rx2 <= cx0)
        if not same_side:
            break
        ox0 = min(ox0, rx0)
        ox2 = max(ox2, rx2)
        cur_top = ry0
    return ox0, prev_y0, ox2


def incoming_column_bounds(
    prev_bounds: tuple[int, int, int],
    curr_box: tuple[int, int, int] | tuple[int, int, int, int],
    upcoming_runs: Sequence[tuple[tuple[int, int, int], bool]],
    *,
    section_end_y: int | None = None,
) -> tuple[int, int, int]:
    """Expand an incoming anchor or local column heading to its column extent when disjoint from ``prev_bounds``."""
    prev_x0, _, prev_x2 = prev_bounds
    cx0, cy0, cx2 = curr_box[0], curr_box[1], curr_box[2]
    if not (cx2 <= prev_x0 or cx0 >= prev_x2):
        return cx0, cy0, cx2
    left_of_prev = cx2 <= prev_x0
    x0, x2 = cx0, cx2
    last_y0 = cy0
    for rb, _is_heading in upcoming_runs:
        rx0, ry0, rx2 = rb
        if section_end_y is not None and ry0 >= section_end_y:
            break
        if ry0 < last_y0:
            break
        same_side = (rx2 <= prev_x0) if left_of_prev else (rx0 >= prev_x2)
        if not same_side:
            break
        x0 = min(x0, rx0)
        x2 = max(x2, rx2)
        last_y0 = ry0
    return x0, cy0, x2


def _spans_both_columns(
    ix0: float,
    ix2: float,
    col_a: tuple[float, float],
    col_b: tuple[float, float],
) -> bool:
    """Return True when ``(ix0, ix2)`` meaningfully overlaps both disjoint columns."""
    return len(_column_hits(ix0, ix2, (col_a, col_b))) == 2


def column_continuation_end_y(
    prev_bounds: tuple[int, int, int],
    curr_bounds: tuple[int, int, int],
    future_items: Sequence[tuple[int, int, int] | tuple[int, int, int, int]],
    *,
    section_end_y: int | None = None,
) -> int | None:
    """Return the vertical boundary for a column transition, capping at any spanning continuation."""
    prev_x0, prev_y0, prev_x2 = prev_bounds
    curr_x0, curr_y0, curr_x2 = curr_bounds
    end_y = section_end_y
    if min(prev_x2, curr_x2) <= max(prev_x0, curr_x0):
        min_y = max(prev_y0, curr_y0)
        prev_col = (float(prev_x0), float(prev_x2))
        curr_col = (float(curr_x0), float(curr_x2))
        for item in future_items:
            ix0, iy0, ix2 = item[0], item[1], item[2]
            if (
                iy0 > min_y
                and _spans_both_columns(float(ix0), float(ix2), prev_col, curr_col)
                and (end_y is None or iy0 < end_y)
            ):
                end_y = iy0
    return end_y


def should_flush_on_run_change(
    asset: Asset,
    prev_bounds: tuple[int, int, int],
    curr_bounds: tuple[int, int, int],
    *,
    prev_is_heading: bool = False,
    prev_section_end_y: int | None = None,
    future_bounds: Sequence[tuple[int, int, int]] = (),
) -> bool:
    """Return True when an unanchored asset belongs at the bottom of the finishing column/run."""
    if prev_section_end_y is not None and curr_bounds[1] >= prev_section_end_y:
        return asset.box[1] < prev_section_end_y
    prev_x0, prev_y0, prev_x2 = prev_bounds
    curr_x0, curr_y0, curr_x2 = curr_bounds
    is_column_rewind = curr_y0 < prev_y0 and min(prev_x2, curr_x2) <= max(prev_x0, curr_x0)
    if prev_is_heading and not is_column_rewind:
        return False
    if prev_section_end_y is not None and asset.box[1] >= prev_section_end_y:
        return False
    if min(prev_x2, curr_x2) > max(prev_x0, curr_x0):
        return False
    ax0, _, ax2, _ = asset.box
    aw = max(0, ax2 - ax0)
    prev_w = max(0, prev_x2 - prev_x0)
    curr_w = max(0, curr_x2 - curr_x0)
    ov_prev = min(ax2, prev_x2) - max(ax0, prev_x0)
    ov_curr = min(ax2, curr_x2) - max(ax0, curr_x0)
    overlaps_prev = ov_prev > 0
    overlaps_curr = ov_curr > 0 and not (
        ov_prev >= 0.25 * min(aw, prev_w) and ov_curr < 0.25 * min(aw, curr_w) and ov_curr < 0.25 * ov_prev
    )
    if not (overlaps_prev and not overlaps_curr and asset.box[1] >= prev_y0):
        return False
    if ov_prev < 0.25 * min(aw, prev_w):
        for fx0, _, fx2 in future_bounds:
            ov_f = min(ax2, fx2) - max(ax0, fx0)
            fw = max(0, fx2 - fx0)
            if ov_f >= 0.25 * min(aw, fw) and ov_prev < 0.25 * ov_f:
                return False
    return not any(
        not _is_minor_column_graze(asset.box, (fx0, fy0, fx2), (prev_x0, prev_x2)) and fy0 <= asset.box[1]
        for fx0, fy0, fx2 in future_bounds
    )


@dataclass
class Line:
    box: tuple[int, int, int, int]
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed, for the searchable PDF's text layer
    role: Role = Role.BODY
    start: bool = False  # starts a paragraph (or heading, matn block, footnote, couplet)
    reader: str = "waraqa"  # "english" when the English fallback reader's text was kept


@dataclass(frozen=True)
class AssetPlacement:
    """Retain a layout rectangle only when native rounding would lose it."""

    grid: tuple[int, int, int, int]  # native and analysis dimensions
    native: _Bounds
    layout: _Bounds

    def matches(self, page: Page, box: _Bounds) -> bool:
        frame = page.analysis
        return (
            frame is not None
            and box == self.native
            and self.grid == (page.width, page.height, frame.width, frame.height)
        )


@dataclass
class Asset:
    label: str  # picture, table, formula, ornament
    box: tuple[int, int, int, int]
    file: str  # image file name inside the book's assets
    score: float
    cells: list[list[str]] = field(default_factory=list)  # tables: rows of cells, right to left
    spans: list[list[list[int]]] = field(default_factory=list)  # tables: [rowspan, colspan] per cell
    caption_lines: list[int] = field(default_factory=list)
    text: bool = False  # picture made mostly of text lines (chart of labelled boxes)
    placement: AssetPlacement | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Asset:
        fields = dict(data)
        placement = fields.pop("placement", None)
        asset = cls(**{**fields, "box": tuple(fields["box"])})
        if placement is not None:
            if not isinstance(placement, Mapping):
                raise ValueError("Invalid asset placement")
            values = [placement.get(k) for k in ("grid", "native", "layout")]
            for value in values:
                if not isinstance(value, (list, tuple)) or len(value) != 4 or any(type(n) is not int for n in value):
                    raise ValueError("Invalid asset placement")
            asset.placement = AssetPlacement(*(tuple(v) for v in values))
        return asset


@dataclass(frozen=True)
class Source:
    """Immutable PDF page metadata needed to build ``searchable.pdf``."""

    pdf: str
    index: int  # 0-based page index in the PDF
    scale: float  # pixels per PDF point of the rendered image
    has_text: bool = False  # the PDF page already carries real text (no text layer needed)
    scan: bool = False  # the page is one big image
    sha256: str | None = None  # SHA-256 hex digest of the source PDF bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdf": self.pdf,
            "sha256": self.sha256,
            "index": self.index,
            "scale": self.scale,
            "has_text": self.has_text,
            "scan": self.scan,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Source:
        if not isinstance(d, Mapping):
            raise ValueError("source must be a JSON object")
        pdf = d.get("pdf")
        if not isinstance(pdf, str) or not pdf or "\x00" in pdf:
            raise ValueError("source.pdf must be a non-empty string")
        sha256 = d.get("sha256")
        if sha256 is not None and not _is_valid_sha256_hex(sha256):
            raise ValueError("source.sha256 must be a 64-character lowercase hex SHA-256 digest or null")
        index = d.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("source.index must be a non-negative integer")
        scale = d.get("scale")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("source.scale must be a positive finite number")
        has_text = d.get("has_text", False)
        scan = d.get("scan", False)
        if not isinstance(has_text, bool) or not isinstance(scan, bool):
            raise ValueError("source.has_text and source.scan must be booleans")
        return cls(pdf=pdf, index=index, scale=float(scale), has_text=has_text, scan=scan, sha256=sha256)


@dataclass(frozen=True)
class AnalysisFrame:
    """Geometry used by the layout engine before a page was restored to native resolution."""

    width: int
    height: int

    def project(self, box: _Bounds, page: Page) -> _Bounds:
        # Rounding from an integer grid to a finer grid is reversible on both axes.
        x, y, right, bottom = box
        sx, sy = self.width / page.width, self.height / page.height
        return round(x * sx), round(y * sy), round(right * sx), round(bottom * sy)

    def asset_box(self, asset: Asset, page: Page) -> _Bounds:
        if asset.placement and asset.placement.matches(page, asset.box):
            return asset.placement.layout
        return self.project(asset.box, page)

    @classmethod
    def from_dict(cls, data, width: int, height: int) -> AnalysisFrame:
        if not isinstance(data, Mapping):
            raise ValueError("Invalid page analysis frame")
        w, h = data.get("width"), data.get("height")
        if type(w) is not int or type(h) is not int or not 0 < w <= width or not 0 < h <= height:
            raise ValueError("Invalid page analysis size")
        return cls(w, h)


@dataclass
class Page:
    name: str
    width: int
    height: int
    lines: list[Line]
    order: list[int]
    pairs: list[tuple[int, int]]  # couplets: (right half, left half)
    assets: list[Asset]
    source: Source | None = None
    entries: list[tuple[int, int]] = field(default_factory=list)  # contents rows: (title, page number)
    rotation: int = 0  # CCW degrees applied by auto-orientation (0, 90, or 270)
    source_name: str | None = None  # original input stem or PDF page label preserved separately from artifact ID
    image_path: str | None = None  # canonical path for standalone image pages (None for PDF/synthetic pages)
    analysis: AnalysisFrame | None = None

    def __post_init__(self) -> None:
        if self.source is not None and self.image_path is not None:
            raise ValueError("Page cannot set both source and image_path")

    @property
    def source_path(self) -> str | None:
        """Canonical source file path derived from ``source.pdf`` or ``image_path``."""
        return self.source.pdf if self.source is not None else self.image_path

    def layout_page(self) -> Page:
        """Use the exact analysis grid for role thresholds, line containment and reading flow."""
        frame = self.analysis
        if frame is None:
            return self

        return replace(
            self,
            width=frame.width,
            height=frame.height,
            lines=[replace(line, box=frame.project(line.box, self)) for line in self.lines],
            assets=[replace(a, box=frame.asset_box(a, self), placement=None) for a in self.assets],
            analysis=None,
        )

    def in_order(self) -> list[Line]:
        order = self.order if self.order else list(range(len(self.lines)))
        return [self.lines[i] for i in order]

    @property
    def page_number(self) -> int | None:
        """1-based page number from the source PDF, or None for standalone images."""
        return self.source.index + 1 if self.source is not None else None

    @property
    def printed_page(self) -> str | None:
        """Detected printed page number on this page, if any."""
        nums = [line.text.strip() for line in self.in_order() if line.role == Role.PAGE_NUMBER and line.text.strip()]
        return " ".join(nums) if nums else None

    @property
    def text(self) -> str:
        """Reading-order plain text of this physical page (excluding running headers and page numbers)."""
        return self.plain_text(include_headers=False)

    def plain_text(self, *, include_headers: bool = False) -> str:
        """Reading-order plain text of this exact physical page."""
        if self.analysis is not None:
            return self.layout_page().plain_text(include_headers=include_headers)
        order = self.order if self.order else list(range(len(self.lines)))
        partner = {a: b for a, b in self.pairs} | {b: a for a, b in self.pairs}
        done: set[int] = set()
        out: list[str] = []
        skip = (OUT_OF_FLOW - {Role.HEADER, Role.PAGE_NUMBER}) if include_headers else OUT_OF_FLOW
        tables = [a for a in self.assets if a.label == "table" and any(c.strip() for row in a.cells for c in row)]
        anchored, unanchored = plan_inline_assets(order, self.lines, tables)
        emitted: set[int] = set()
        flow_indices = [
            i
            for i in order
            if self.lines[i].role not in skip
            and self.lines[i].role not in (Role.HEADER, Role.MATN, Role.MARGINALIA, Role.FOOTNOTE, Role.PAGE_NUMBER)
            and self.lines[i].text.strip()
        ]
        line_sides, all_asset_sides = spread_sides(self.lines, self.assets, self.width, self.height)
        asset_side_by_id = {id(a): side for a, side in zip(self.assets, all_asset_sides)}
        table_sides = [asset_side_by_id[id(t)] for t in tables]
        table_idx_by_id = {id(t): idx for idx, t in enumerate(tables)}
        line_to_run, run_bounds, run_is_heading = flow_run_metadata(
            order, self.lines, flow_indices, line_sides=line_sides
        )
        run_sides = [0] * len(run_bounds)
        run_y2 = [b[1] for b in run_bounds]
        for idx in flow_indices:
            r = line_to_run[idx]
            run_sides[r] = line_sides[idx]
            run_y2[r] = max(run_y2[r], self.lines[idx].box[3])
        run_section_end_y = flow_run_section_end_ys(
            self.lines,
            flow_indices,
            line_to_run,
            run_bounds,
            run_is_heading,
            page_width=self.width,
            page_height=self.height,
            line_sides=line_sides,
            unanchored_assets=[(table_sides[k], tables[k].box) for k in unanchored],
        )
        flow_pos = {idx: pos for pos, idx in enumerate(flow_indices)}
        flow_boxes = [self.lines[idx].box for idx in flow_indices]
        flow_sides = [line_sides[idx] for idx in flow_indices]
        prev_run: int | None = None

        def _emit_table(k: int) -> None:
            if k in emitted:
                return
            emitted.add(k)
            for row in tables[k].cells:
                joined = " | ".join(cell.strip() for cell in row if cell.strip())
                if joined:
                    out.append(joined)

        flow_seen = 0
        active_side: int | None = None

        def _switch_side(next_side: int) -> None:
            nonlocal active_side
            if active_side is not None and active_side != next_side:
                for k in unanchored:
                    if k not in emitted and table_sides[k] == active_side:
                        _emit_table(k)
            elif active_side is None and next_side > 0:
                for k in unanchored:
                    if k not in emitted and table_sides[k] < next_side:
                        _emit_table(k)
            active_side = next_side

        anchored_indices = [k for ks in anchored.values() for k in ks]

        def _flush_unanchored_before_anchor(k: int) -> None:
            side_k = table_sides[k]
            anchor_box = tables[k].box
            future_boxes = [
                flow_boxes[j]
                for j in range(flow_seen, len(flow_boxes))
                if flow_sides[j] == side_k and flow_indices[j] not in done
            ]
            future_boxes.extend(
                tables[m].box for m in anchored_indices if m != k and m not in emitted and table_sides[m] == side_k
            )
            target_col: tuple[int, int] | None = None
            if prev_run is not None and run_sides[prev_run] == side_k:
                sec_end = run_section_end_y[prev_run]
                upcoming_runs: list[tuple[tuple[int, int, int], bool]] = []
                seen_upcoming: set[int] = set()
                for j in range(flow_seen, len(flow_indices)):
                    if flow_sides[j] == side_k and flow_indices[j] not in done:
                        nxt_r = line_to_run[flow_indices[j]]
                        if nxt_r not in seen_upcoming:
                            seen_upcoming.add(nxt_r)
                            upcoming_runs.append((run_bounds[nxt_r], run_is_heading[nxt_r]))
                effective_anchor_box, is_disjoint_col = _anchor_transition_box(
                    run_bounds[prev_run], anchor_box, upcoming_runs, section_end_y=sec_end
                )
                is_section_end = sec_end is not None and anchor_box[1] >= sec_end
                is_col_transition = is_disjoint_col and anchor_box[1] < run_y2[prev_run]
                if not is_disjoint_col:
                    target_col = (run_bounds[prev_run][0], run_bounds[prev_run][2])
                if is_section_end or is_col_transition:
                    prior_runs = [
                        (run_bounds[r], run_section_end_y[r])
                        for r in range(prev_run - 1, -1, -1)
                        if run_sides[r] == side_k
                    ]
                    outgoing_bounds = outgoing_column_bounds(
                        run_bounds[prev_run], effective_anchor_box, prior_runs, section_end_y=sec_end
                    )
                    prev_span = (outgoing_bounds[0], 0, outgoing_bounds[2], 0)
                    anchor_bounds = incoming_column_bounds(
                        outgoing_bounds, effective_anchor_box, upcoming_runs, section_end_y=sec_end
                    )
                    incoming_span = (anchor_bounds[0], 0, anchor_bounds[2], 0)
                    continuation_candidates: list[tuple[int, int, int] | tuple[int, int, int, int]] = list(future_boxes)
                    continuation_candidates.extend(
                        (a.box[0], a.box[1], a.box[2])
                        for a_idx, a in enumerate(self.assets)
                        if all_asset_sides[a_idx] == side_k
                        and a is not tables[k]
                        and table_idx_by_id.get(id(a)) not in emitted
                    )
                    effective_sec_end = column_continuation_end_y(
                        outgoing_bounds,
                        anchor_bounds,
                        continuation_candidates,
                        section_end_y=sec_end,
                    )
                    col_future_boxes = [
                        fb
                        for fb in future_boxes
                        if (effective_sec_end is None or fb[1] < effective_sec_end)
                        and not _spans_both_columns(
                            float(fb[0]),
                            float(fb[2]),
                            (float(prev_span[0]), float(prev_span[2])),
                            (float(incoming_span[0]), float(incoming_span[2])),
                        )
                    ]
                    future_run_bounds = [(fb[0], fb[1], fb[2]) for fb in col_future_boxes]
                    for u in unanchored:
                        if (
                            u not in emitted
                            and table_sides[u] == side_k
                            and not any(
                                not _is_minor_column_graze(tables[u].box, fb, (outgoing_bounds[0], outgoing_bounds[2]))
                                for fb in col_future_boxes
                            )
                            and should_flush_on_run_change(
                                tables[u],
                                outgoing_bounds,
                                anchor_bounds,
                                prev_is_heading=run_is_heading[prev_run],
                                prev_section_end_y=effective_sec_end,
                                future_bounds=future_run_bounds,
                            )
                        ):
                            _emit_table(u)
            for u in unanchored:
                if (
                    u not in emitted
                    and table_sides[u] == side_k
                    and should_emit_unanchored_before_box(tables[u], anchor_box, future_boxes, target_col=target_col)
                ):
                    _emit_table(u)

        for i in order:
            if i in anchored:
                for k in anchored[i]:
                    if k not in emitted:
                        _switch_side(table_sides[k])
                        _flush_unanchored_before_anchor(k)
                        _emit_table(k)
            if i in done:
                continue
            line = self.lines[i]
            if line.role in skip or not line.text.strip():
                continue
            curr_side = line_sides[i]
            _switch_side(curr_side)
            if line.role in (Role.MARGINALIA, Role.FOOTNOTE, Role.PAGE_NUMBER):
                # Never flush tables across spread sides or prematurely before overlapping flow text.
                future_boxes = [
                    flow_boxes[j]
                    for j in range(flow_seen, len(flow_boxes))
                    if flow_sides[j] == curr_side and flow_indices[j] not in done
                ]
                if not future_boxes:
                    for k in unanchored:
                        if table_sides[k] == curr_side:
                            _emit_table(k)
                else:
                    for k in unanchored:
                        if (
                            k not in emitted
                            and table_sides[k] == curr_side
                            and tables[k].box[1] < line.box[1]
                            and not any(_x_overlaps(tables[k].box, fb) for fb in future_boxes)
                        ):
                            _emit_table(k)
            elif line.role not in (Role.HEADER, Role.MATN):
                curr_run = line_to_run[i]
                if prev_run is not None and curr_run != prev_run:
                    prev_side = run_sides[prev_run]
                    if prev_side != curr_side:
                        for k in unanchored:
                            if k not in emitted and table_sides[k] == prev_side:
                                _emit_table(k)
                    else:
                        prior_runs = [
                            (run_bounds[r], run_section_end_y[r])
                            for r in range(prev_run - 1, -1, -1)
                            if run_sides[r] == prev_side
                        ]
                        outgoing_bounds = outgoing_column_bounds(
                            run_bounds[prev_run],
                            run_bounds[curr_run],
                            prior_runs,
                            section_end_y=run_section_end_y[prev_run],
                        )
                        incoming_bounds = incoming_column_bounds(
                            outgoing_bounds,
                            run_bounds[curr_run],
                            [
                                (run_bounds[r], run_is_heading[r])
                                for r in range(curr_run + 1, len(run_bounds))
                                if run_sides[r] == prev_side
                            ],
                            section_end_y=run_section_end_y[prev_run],
                        )
                        continuation_candidates = [
                            run_bounds[r] for r in range(curr_run + 1, len(run_bounds)) if run_sides[r] == prev_side
                        ]
                        continuation_candidates.extend(
                            (a.box[0], a.box[1], a.box[2])
                            for a_idx, a in enumerate(self.assets)
                            if all_asset_sides[a_idx] == prev_side and table_idx_by_id.get(id(a)) not in emitted
                        )
                        effective_sec_end = column_continuation_end_y(
                            outgoing_bounds,
                            incoming_bounds,
                            continuation_candidates,
                            section_end_y=run_section_end_y[prev_run],
                        )
                        future_runs = [
                            run_bounds[r]
                            for r in range(curr_run + 1, len(run_bounds))
                            if not run_is_heading[r]
                            and run_sides[r] == prev_side
                            and (effective_sec_end is None or run_bounds[r][1] < effective_sec_end)
                        ]
                        for k in unanchored:
                            if (
                                k not in emitted
                                and table_sides[k] == prev_side
                                and should_flush_on_run_change(
                                    tables[k],
                                    outgoing_bounds,
                                    incoming_bounds,
                                    prev_is_heading=run_is_heading[prev_run],
                                    prev_section_end_y=effective_sec_end,
                                    future_bounds=future_runs,
                                )
                            ):
                                _emit_table(k)
                prev_run = curr_run
                flow_seen = max(flow_seen, flow_pos[i] + 1)
                future_boxes = [
                    flow_boxes[j]
                    for j in range(flow_seen, len(flow_boxes))
                    if flow_sides[j] == curr_side and flow_indices[j] not in done
                ]
                for k in unanchored:
                    if (
                        k not in emitted
                        and table_sides[k] == curr_side
                        and should_emit_unanchored(tables[k], line, future_boxes)
                    ):
                        _emit_table(k)
            if line.role == Role.POETRY and i in partner:
                b = partner[i]
                done |= {i, b}
                out.append(f"{line.text.strip()}   {self.lines[b].text.strip()}")
            else:
                done.add(i)
                out.append(line.text.strip())
        for k in sorted(range(len(tables)), key=lambda idx: (table_sides[idx], tables[idx].box[1])):
            _emit_table(k)
        return "\n".join(out)

    def parts(self) -> dict[str, Any]:
        """Semantic text groups on this physical page in reading order."""
        order = self.order if self.order else list(range(len(self.lines)))
        partner = {a: b for a, b in self.pairs} | {b: a for a, b in self.pairs}
        done: set[int] = set()
        grouped: dict[str, Any] = {
            "headers": [],
            "headings": [],
            "matn": [],
            "body": [],
            "poetry": [],
            "marginalia": [],
            "footnotes": [],
            "tables": [
                asset.cells
                for asset in self.assets
                if asset.label == "table" and any(c.strip() for row in asset.cells for c in row)
            ],
        }
        for i in order:
            if i in done:
                continue
            line = self.lines[i]
            txt = line.text.strip()
            if not txt:
                continue
            if line.role == Role.HEADER:
                grouped["headers"].append(txt)
            elif line.role == Role.HEADING:
                grouped["headings"].append(txt)
            elif line.role == Role.MATN:
                grouped["matn"].append(txt)
            elif line.role == Role.MARGINALIA:
                grouped["marginalia"].append(txt)
            elif line.role == Role.FOOTNOTE:
                grouped["footnotes"].append(txt)
            elif line.role == Role.POETRY:
                if i in partner:
                    b = partner[i]
                    done |= {i, b}
                    grouped["poetry"].append([txt, self.lines[b].text.strip()])
                else:
                    grouped["poetry"].append([txt])
            elif line.role in (Role.BODY, Role.SHARH, Role.CAPTION, Role.CODE):
                grouped["body"].append(txt)
            done.add(i)
        return grouped

    def to_record(self, page: int | None = None) -> dict[str, Any]:
        """Compact per-page record written to ``book.jsonl``."""
        record: dict[str, Any] = {
            "page": self.page_number if self.page_number is not None else page,
            "name": self.name,
            "printed_page": self.printed_page,
            "text": self.text,
            "parts": self.parts(),
        }
        if self.source_name is not None:
            record["source_name"] = self.source_name
        if self.source_path is not None:
            record["source_path"] = self.source_path
        return record

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for asset, raw in zip(self.assets, d["assets"], strict=True):
            if not asset.placement or not asset.placement.matches(self, asset.box):
                del raw["placement"]
        for line in d["lines"]:
            line["role"] = str(line["role"])
        return {
            "schema_version": SCALED_PAGE_VERSION if self.analysis else SCHEMA_VERSION,
            **({"analysis": d["analysis"]} if self.analysis is not None else {}),
            "name": d["name"],
            "width": d["width"],
            "height": d["height"],
            "lines": d["lines"],
            "order": d["order"],
            "pairs": [list(p) for p in self.pairs],
            "assets": d["assets"],
            "entries": [list(e) for e in self.entries],
            "rotation": d["rotation"],
            "source_name": d["source_name"],
            "image_path": d["image_path"],
            "source": self.source.to_dict() if self.source is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Page:
        if not isinstance(d, Mapping):
            raise ValueError("page record must be a JSON object")
        version = d.get("schema_version")
        expected = SCALED_PAGE_VERSION if "analysis" in d else SCHEMA_VERSION
        if type(version) is not int or version != expected:
            raise ValueError(
                f"unsupported page schema_version {version!r} (expected {expected}); "
                "regenerate into a fresh output directory"
            )
        name = d.get("name")
        if not isinstance(name, str) or not name or "\x00" in name:
            raise ValueError("page.name must be a non-empty string")
        width = d.get("width")
        height = d.get("height")
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("page.width must be a positive integer")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError("page.height must be a positive integer")
        rotation = d.get("rotation", 0)
        if isinstance(rotation, bool) or not isinstance(rotation, int) or rotation not in (0, 90, 180, 270):
            raise ValueError("page.rotation must be one of 0, 90, 180, 270")
        source_name = d.get("source_name")
        if source_name is not None and (not isinstance(source_name, str) or "\x00" in source_name):
            raise ValueError("page.source_name must be a string or null")
        image_path = d.get("image_path")
        if image_path is not None and (not isinstance(image_path, str) or not image_path or "\x00" in image_path):
            raise ValueError("page.image_path must be a non-empty string or null")
        raw_source = d.get("source")
        source = Source.from_dict(raw_source) if raw_source is not None else None
        raw_lines = d.get("lines")
        raw_order = d.get("order")
        raw_pairs = d.get("pairs")
        raw_assets = d.get("assets")
        raw_entries = d.get("entries", [])
        if (
            not isinstance(raw_lines, list)
            or not isinstance(raw_order, list)
            or not isinstance(raw_pairs, list)
            or not isinstance(raw_assets, list)
            or not isinstance(raw_entries, list)
        ):
            raise ValueError("page lines, order, pairs, assets, and entries must be lists")
        return cls(
            name=name,
            width=width,
            height=height,
            lines=[Line(**{**x, "box": tuple(x["box"]), "role": Role(x["role"])}) for x in raw_lines],
            order=list(raw_order),
            pairs=[tuple(p) for p in raw_pairs],  # type: ignore[misc]
            assets=[Asset.from_dict(a) for a in raw_assets],
            analysis=AnalysisFrame.from_dict(d["analysis"], width, height) if "analysis" in d else None,
            source=source,
            entries=[tuple(e) for e in raw_entries],  # type: ignore[misc]
            rotation=rotation,
            source_name=source_name,
            image_path=image_path,
        )
