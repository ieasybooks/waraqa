"""Framed classical Arabic page detection and outer-margin separation (e.g. Bulaq & Ottoman prints).

Detects genuine printed rectangular matn frames (single or double borders ``||``) via tall
morphological stroke filtering, splits DBNet line boxes that cross vertical frame walls before
cropping, and assigns ``Role.MARGINALIA`` to outer side-margin hawashi so ``rules.layout`` reads
the inner matn top-to-bottom before side-margin glosses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box
from .roles import Role

PRESERVED_OUTER_ROLES = {
    Role.HEADER,
    Role.PAGE_NUMBER,
    Role.TABLE,
    Role.FIGURE_TEXT,
    Role.FOOTNOTE,
}


@dataclass(frozen=True)
class PageFrame:
    """Detected inner matn frame coordinates on a grayscale page image."""

    x_left_outer: int
    x_left_inner: int
    x_right_inner: int
    x_right_outer: int
    y_top_outer: int
    y_top_inner: int
    y_bot_inner: int
    y_bot_outer: int
    page_w: int
    page_h: int


def _cluster_runs(indices: np.ndarray, max_gap: int = 24) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    clusters: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = start
    for x in indices[1:]:
        xi = int(x)
        if xi - prev > max_gap:
            clusters.append((start, prev))
            start = xi
        prev = xi
    clusters.append((start, prev))
    return clusters


def detect_page_frame(gray: np.ndarray) -> PageFrame | None:
    """Detect a printed vertical page frame enclosing the central matn body, or ``None`` if unframed."""
    if gray.ndim != 2:
        return None
    h, w = gray.shape
    if h < 300 or w < 200:
        return None

    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    thr = min(200, max(90, int(otsu)))
    ink = (gray < thr).astype(np.uint8)

    v_close = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((19, 5), np.uint8))
    min_stroke_h = max(65, round(h * 0.085))
    v_lines = cv2.morphologyEx(v_close, cv2.MORPH_OPEN, np.ones((min_stroke_h, 1), np.uint8))

    v_bow = cv2.dilate(v_lines, np.ones((1, 7), np.uint8))
    col_cov = v_bow.mean(axis=0)
    strong_cols = np.where(col_cov >= 0.28)[0]
    if strong_cols.size == 0:
        return None

    raw_clusters = _cluster_runs(strong_cols, max_gap=max(20, round(w * 0.022)))

    borders: list[tuple[int, int, int, int, float]] = []
    for x0, x1 in raw_clusters:
        if x1 < int(w * 0.012) or x0 > int(w * 0.988):
            continue
        if (x1 - x0) > max(44, int(w * 0.055)):
            continue
        band = v_lines[:, x0 : x1 + 1].max(axis=1)
        ys = np.where(band > 0)[0]
        if ys.size == 0:
            continue
        y_min, y_max = int(ys[0]), int(ys[-1])
        span_frac = float(y_max - y_min) / float(h)
        fill_frac = float(band[y_min : y_max + 1].mean())
        if span_frac >= 0.58 and fill_frac >= 0.55:
            raw_x = np.where(v_lines[y_min : y_max + 1, x0 : x1 + 1].any(axis=0))[0]
            if raw_x.size == 0:
                continue
            borders.append((x0 + int(raw_x[0]), x0 + int(raw_x[-1]), y_min, y_max, span_frac))

    if len(borders) < 2:
        return None

    best_pair: tuple[tuple[int, int, int, int, float], tuple[int, int, int, int, float]] | None = None
    best_score = -1.0
    for i in range(len(borders)):
        left_b = borders[i]
        for j in range(i + 1, len(borders)):
            right_b = borders[j]
            inner_w = right_b[0] - left_b[1]
            if inner_w < int(w * 0.35) or inner_w > int(w * 0.88):
                continue
            if max(left_b[0], w - right_b[1]) < int(w * 0.06):
                continue
            ov_top = max(left_b[2], right_b[2])
            ov_bot = min(left_b[3], right_b[3])
            ov_h = ov_bot - ov_top
            if ov_h < int(h * 0.58):
                continue
            # Reject multi-column tables that contain internal vertical divider rules
            has_split_inside = any(
                k not in (i, j) and (left_b[1] + int(w * 0.12) < borders[k][0] < right_b[0] - int(w * 0.12))
                for k in range(len(borders))
            )
            if has_split_inside:
                continue
            interior_ink = (
                float(ink[ov_top:ov_bot, left_b[1] + 4 : right_b[0] - 4].mean()) if right_b[0] - left_b[1] > 10 else 0.0
            )
            score = (ov_h / float(h)) * (inner_w / float(w)) * (0.5 + interior_ink * 4.0)
            if score > best_score:
                best_score = score
                best_pair = (left_b, right_b)

    if best_pair is None:
        return None

    left_b, right_b = best_pair
    x_l_out, x_l_in = max(0, left_b[0] - 2), min(w - 1, left_b[1] + 2)
    x_r_in, x_r_out = max(0, right_b[0] - 2), min(w - 1, right_b[1] + 2)
    y_top_est = min(left_b[2], right_b[2])
    y_bot_est = max(left_b[3], right_b[3])

    # Reject ruled data tables that contain multiple wall-to-wall interior horizontal grid rules
    interior_band = ink[y_top_est + 25 : max(y_top_est + 26, y_bot_est - 25), x_l_in : max(x_l_in + 5, x_r_in + 1)]
    if interior_band.size > 0 and interior_band.shape[1] >= 60:
        min_grid_w = max(50, round(interior_band.shape[1] * 0.90))
        int_h = cv2.morphologyEx(interior_band, cv2.MORPH_OPEN, np.ones((1, min_grid_w), np.uint8))
        int_rows = [
            (r0, r1) for r0, r1 in _cluster_runs(np.where(int_h.mean(axis=1) >= 0.85)[0], max_gap=8) if (r1 - r0) <= 8
        ]
        if len(int_rows) >= 2:
            return None

    h_close = cv2.morphologyEx(ink[:, x_l_out : x_r_out + 1], cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    min_h_len = max(80, round((x_r_out - x_l_out) * 0.45))
    h_lines = cv2.morphologyEx(h_close, cv2.MORPH_OPEN, np.ones((1, min_h_len), np.uint8))
    row_cov = h_lines.mean(axis=1)

    top_band = np.where(row_cov[max(0, y_top_est - 45) : min(h, y_top_est + 55)] >= 0.45)[0]
    if top_band.size > 0:
        off_t = max(0, y_top_est - 45)
        y_t_out = max(0, off_t + int(top_band[0]) - 2)
        y_t_in = min(h - 1, off_t + int(top_band[-1]) + 2)
    else:
        y_t_out = max(0, y_top_est - 2)
        y_t_in = min(h - 1, y_top_est + 4)

    bot_band = np.where(row_cov[max(0, y_bot_est - 55) : min(h, y_bot_est + 45)] >= 0.45)[0]
    if bot_band.size > 0:
        off_b = max(0, y_bot_est - 55)
        y_b_in = max(0, off_b + int(bot_band[0]) - 2)
        y_b_out = min(h - 1, off_b + int(bot_band[-1]) + 2)
    else:
        y_b_in = max(0, y_bot_est - 4)
        y_b_out = min(h - 1, y_bot_est + 2)

    return PageFrame(
        x_left_outer=x_l_out,
        x_left_inner=x_l_in,
        x_right_inner=x_r_in,
        x_right_outer=x_r_out,
        y_top_outer=y_t_out,
        y_top_inner=y_t_in,
        y_bot_inner=y_b_in,
        y_bot_outer=y_b_out,
        page_w=w,
        page_h=h,
    )


def split_boxes_at_frame(
    boxes: Sequence[Box],
    frame: PageFrame | None,
    *,
    min_piece_w: int = 18,
) -> list[Box]:
    """Split horizontal line boxes that cross a vertical frame wall before line cropping."""
    if frame is None or not boxes:
        return list(boxes)

    out: list[Box] = []
    for x0, y0, x1, y1 in boxes:
        cy = 0.5 * (y0 + y1)
        if cy < frame.y_top_outer - 8 or cy > frame.y_bot_outer + 8:
            out.append((int(x0), int(y0), int(x1), int(y1)))
            continue

        pieces: list[tuple[float, float]] = [(x0, x1)]
        next_pieces: list[tuple[float, float]] = []
        for px0, px1 in pieces:
            if px0 < frame.x_left_inner and px1 > frame.x_left_outer:
                if frame.x_left_outer - px0 >= min_piece_w:
                    next_pieces.append((px0, float(frame.x_left_outer)))
                if px1 - frame.x_left_inner >= min_piece_w:
                    next_pieces.append((float(frame.x_left_inner), px1))
            else:
                next_pieces.append((px0, px1))

        final_pieces: list[tuple[float, float]] = []
        for px0, px1 in next_pieces:
            if px0 < frame.x_right_outer and px1 > frame.x_right_inner:
                if frame.x_right_inner - px0 >= min_piece_w:
                    final_pieces.append((px0, float(frame.x_right_inner)))
                if px1 - frame.x_right_outer >= min_piece_w:
                    final_pieces.append((float(frame.x_right_outer), px1))
            else:
                final_pieces.append((px0, px1))

        for px0, px1 in final_pieces:
            if px1 - px0 >= 12:
                out.append((int(round(px0)), int(round(y0)), int(round(px1)), int(round(y1))))
    return out


def framed_marginalia_hints(
    boxes: Sequence[Box],
    frame: PageFrame | None,
    hints: Mapping[int, Role] | None = None,
) -> dict[int, Role]:
    """Assign ``Role.MARGINALIA`` to side-margin boxes outside ``frame`` for ``rules.layout``."""
    merged: dict[int, Role] = dict(hints) if hints else {}
    if frame is None:
        return merged

    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        existing = merged.get(idx)
        if existing in PRESERVED_OUTER_ROLES:
            continue
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        if frame.y_top_outer - 8 <= cy <= frame.y_bot_outer + 8 and (
            x1 <= frame.x_left_inner + 4
            or x0 >= frame.x_right_inner - 4
            or cx < frame.x_left_outer
            or cx > frame.x_right_outer
        ):
            merged[idx] = Role.MARGINALIA
    return merged


def suppress_detached_vowel_boxes(boxes: Sequence[Box]) -> list[Box]:
    """Drop tiny floating vowel/diacritic sub-boxes trapped inside or hugging a much taller parent line."""
    if len(boxes) <= 1:
        return list(boxes)

    drop_idx: set[int] = set()
    for i, (ax0, ay0, ax1, ay1) in enumerate(boxes):
        ah = ay1 - ay0
        aw = ax1 - ax0
        if aw <= 0 or ah <= 0:
            drop_idx.add(i)
            continue
        for j, (bx0, by0, bx1, by1) in enumerate(boxes):
            if i == j or j in drop_idx:
                continue
            bh = by1 - by0
            bw = bx1 - bx0
            if bh < ah * 1.85 or bw < aw * 1.8:
                continue
            if min(ax1, bx1) - max(ax0, bx0) < 0.65 * aw:
                continue
            v_ov = min(ay1, by1) - max(ay0, by0)
            near_top_or_bot = aw < 0.28 * bw and (
                -0.35 * ah <= by0 - ay1 <= 0.15 * bh or -0.35 * ah <= ay0 - by1 <= 0.15 * bh
            )
            if v_ov >= 0.30 * ah or near_top_or_bot:
                drop_idx.add(i)
                break
    return [b for i, b in enumerate(boxes) if i not in drop_idx]
