"""Grayscale source-page geometry and illumination cleanup for classical Arabic scans.

Preserves 8-bit grayscale anti-aliasing required by neural CTC line readers and DBNet
(never applies hard 1-bit Otsu/Sauvola thresholding that erases faint Arabic nuqat and harakat):

1. ``clean_scan_borders``       — Masks solid dark scanner borders and dark spine-gutter bars.
2. ``dewarp_curved_baselines``  — Flattens horizontal spine curvature (bowed lines near thick bindings).
3. ``normalize_illumination_gray`` — Divides out yellowed paper and uneven lighting via smooth background field.
4. ``despeckle_preserve_nuqat`` — Removes isolated 1-2 px dust specks while keeping >= 3 px Arabic dots.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ..ocr import flatten_alpha, to_luma_image


@dataclass(frozen=True)
class CleanPageStats:
    borders_cleaned: bool = False
    dewarp_bow_px: float = 0.0
    illum_normalized: bool = False
    specks_removed: int = 0


def clean_scan_borders(gray: np.ndarray, *, max_border_frac: float = 0.06) -> tuple[np.ndarray, bool]:
    """Mask solid dark scanner borders or dark gutter strips touching the four outer edges."""
    if gray.ndim != 2:
        raise ValueError("clean_scan_borders expects a 2D grayscale array")
    h, w = gray.shape
    if min(h, w) < 128:
        return gray, False
    interior = gray[int(h * 0.12) : int(h * 0.88), int(w * 0.12) : int(w * 0.88)]
    paper = int(np.percentile(interior, 92))
    dark_thr = max(60, int(paper * 0.58))

    out = gray.copy()
    changed = False

    max_top = int(h * max_border_frac)
    top_cut = 0
    for y in range(max_top):
        if float((gray[y, :] < dark_thr).mean()) >= 0.45:
            top_cut = y + 1
        elif y > top_cut + 2:
            break
    if top_cut > 0:
        out[:top_cut, :] = paper
        changed = True

    bot_cut = 0
    for dy in range(max_top):
        y = h - 1 - dy
        if float((gray[y, :] < dark_thr).mean()) >= 0.45:
            bot_cut = dy + 1
        elif dy > bot_cut + 2:
            break
    if bot_cut > 0:
        out[h - bot_cut :, :] = paper
        changed = True

    max_side = int(w * max_border_frac)
    left_cut = 0
    for x in range(max_side):
        if float((gray[:, x] < dark_thr).mean()) >= 0.40:
            left_cut = x + 1
        elif x > left_cut + 2:
            break
    if left_cut > 0:
        out[:, :left_cut] = paper
        changed = True

    right_cut = 0
    for dx in range(max_side):
        x = w - 1 - dx
        if float((gray[:, x] < dark_thr).mean()) >= 0.40:
            right_cut = dx + 1
        elif dx > right_cut + 2:
            break
    if right_cut > 0:
        out[:, w - right_cut :] = paper
        changed = True

    return out, changed


def dewarp_curved_baselines(
    gray: np.ndarray,
    *,
    n_slices: int = 13,
    min_bow_px: float = 3.0,
    max_bow_px: float = 42.0,
) -> tuple[np.ndarray, float]:
    """Flatten horizontal baseline curvature (spine bow) across the page width via cubic ``cv2.remap``."""
    if gray.ndim != 2:
        raise ValueError("dewarp_curved_baselines expects a 2D grayscale array")
    h, w = gray.shape
    if min(h, w) < 300:
        return gray, 0.0

    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    roi = gray[y0:y1, x0:x1]
    rh, rw = roi.shape
    if rh < 160 or rw < 200:
        return gray, 0.0

    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = (roi < min(200, max(75, int(otsu)))).astype(np.float32)
    if float(ink.sum()) < 800.0:
        return gray, 0.0

    strip_w = rw // n_slices
    if strip_w < 16:
        return gray, 0.0

    profiles: list[np.ndarray] = []
    xs: list[float] = []
    valid_mask: list[bool] = []
    for s in range(n_slices):
        sx0 = s * strip_w
        sx1 = rw if s == n_slices - 1 else (s + 1) * strip_w
        prof = ink[:, sx0:sx1].sum(axis=1)
        prof_smooth = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 2.0).ravel()
        xs.append(x0 + 0.5 * (sx0 + sx1))
        profiles.append(prof_smooth)
        valid_mask.append(float(prof.sum()) >= 40.0 and float(np.std(prof_smooth)) >= 1.2)

    if sum(valid_mask) < 6:
        return gray, 0.0

    max_lag = min(18, rh // 14)
    dys = np.zeros(n_slices, dtype=np.float64)
    active_idxs = [i for i, ok in enumerate(valid_mask) if ok]
    mid_pos = len(active_idxs) // 2

    def _rel_shift(p_ref: np.ndarray, p_cur: np.ndarray) -> float:
        a = p_ref - float(np.mean(p_ref))
        b = p_cur - float(np.mean(p_cur))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-6:
            return 0.0
        best_lag = 0
        best_c = -1.0
        for lag in range(-max_lag, max_lag + 1):
            if lag < 0:
                c = float(np.dot(a[-lag:], b[: rh + lag])) / denom
            elif lag > 0:
                c = float(np.dot(a[: rh - lag], b[lag:])) / denom
            else:
                c = float(np.dot(a, b)) / denom
            if c > best_c:
                best_c = c
                best_lag = lag
        return float(best_lag) if best_c >= 0.32 else 0.0

    for k in range(mid_pos + 1, len(active_idxs)):
        i_prev, i_cur = active_idxs[k - 1], active_idxs[k]
        if i_cur - i_prev <= 2:
            dys[i_cur] = dys[i_prev] + _rel_shift(profiles[i_prev], profiles[i_cur])
    for k in range(mid_pos - 1, -1, -1):
        i_next, i_cur = active_idxs[k + 1], active_idxs[k]
        if i_next - i_cur <= 2:
            dys[i_cur] = dys[i_next] + _rel_shift(profiles[i_next], profiles[i_cur])

    fit_x = np.array([xs[i] / float(w) for i in active_idxs], dtype=np.float64)
    fit_y = np.array([dys[i] for i in active_idxs], dtype=np.float64)

    lin_coef = np.polyfit(fit_x, fit_y, 1)
    lin_y = np.polyval(lin_coef, fit_x)
    resid_bow = float(np.max(fit_y - lin_y) - np.min(fit_y - lin_y))
    total_span = float(np.max(fit_y) - np.min(fit_y))
    if resid_bow < min_bow_px or total_span > max_bow_px:
        return gray, 0.0

    poly = np.polyfit(fit_x, fit_y, 3)
    full_x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)
    col_dy = np.polyval(poly, full_x_norm).astype(np.float32)
    col_dy -= float(np.median(col_dy))

    bow_px = float(np.max(col_dy) - np.min(col_dy))
    if bow_px < min_bow_px or bow_px > max_bow_px:
        return gray, 0.0

    paper = int(np.percentile(roi, 94))
    grid_x = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    grid_y = np.arange(h, dtype=np.float32)[:, None] + col_dy[None, :]
    dewarped = cv2.remap(
        gray,
        grid_x,
        grid_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper,
    )
    return dewarped, round(bow_px, 2)


def normalize_illumination_gray(gray: np.ndarray, *, target_paper: float = 248.0) -> tuple[np.ndarray, bool]:
    """Normalize yellowed paper and spine shadows via smooth background division without binarizing."""
    if gray.ndim != 2:
        raise ValueError("normalize_illumination_gray expects a 2D grayscale array")
    h, w = gray.shape
    if min(h, w) < 96:
        return gray, False

    interior = gray[int(h * 0.08) : int(h * 0.92), int(w * 0.08) : int(w * 0.92)]
    p95 = float(np.percentile(interior, 95))
    p50 = float(np.percentile(interior, 50))

    sh, sw = max(32, h // 4), max(32, w // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_close)
    bg_low = cv2.GaussianBlur(closed, (0, 0), sigmaX=max(8.0, min(sh, sw) * 0.06))

    bg_int = bg_low[int(sh * 0.08) : int(sh * 0.92), int(sw * 0.08) : int(sw * 0.92)]
    bg_spread = float(np.percentile(bg_int, 95) - np.percentile(bg_int, 10)) if bg_int.size > 0 else 0.0
    if p95 >= 246.0 and p50 >= 235.0 and bg_spread < 12.0:
        return gray, False

    bg = cv2.resize(bg_low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    norm = (gray.astype(np.float32) / np.maximum(bg, 45.0)) * target_paper
    out = np.clip(np.rint(norm), 0, 255).astype(np.uint8)
    return out, True


def despeckle_preserve_nuqat(gray: np.ndarray, *, max_speck_area: int = 2) -> tuple[np.ndarray, int]:
    """Remove isolated 1-2 px dust specks while preserving >= 3 px Arabic nuqat, hamzas, and sukun."""
    if gray.ndim != 2:
        raise ValueError("despeckle_preserve_nuqat expects a 2D grayscale array")
    h, w = gray.shape
    if min(h, w) < 96:
        return gray, 0
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark = (gray < min(205, max(80, int(otsu)))).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n_labels <= 1:
        return gray, 0
    areas = stats[:, cv2.CC_STAT_AREA]
    tiny_ids = np.where((np.arange(n_labels) > 0) & (areas <= max_speck_area))[0]
    if len(tiny_ids) == 0 or len(tiny_ids) > 15000:
        return gray, 0
    lut = np.zeros(n_labels, dtype=np.uint8)
    lut[tiny_ids] = 1
    speck_mask = lut[labels] > 0
    paper_local = cv2.medianBlur(gray, 5)
    out = gray.copy()
    out[speck_mask] = paper_local[speck_mask]
    return out, int(len(tiny_ids))


def clean_page_gray(
    gray: np.ndarray,
    *,
    borders: bool = True,
    dewarp: bool = True,
    illumination: bool = True,
    despeckle: bool = True,
) -> tuple[np.ndarray, CleanPageStats]:
    """Run the zero-binarization classical Arabic scan cleanup pipeline on an 8-bit grayscale array."""
    out = gray
    b_chg = False
    i_chg = False
    n_sp = 0
    bow = 0.0
    if borders:
        out, b_chg = clean_scan_borders(out)
    if illumination:
        out, i_chg = normalize_illumination_gray(out)
    if despeckle:
        out, n_sp = despeckle_preserve_nuqat(out, max_speck_area=2)
    if dewarp:
        out, bow = dewarp_curved_baselines(out)
    return out, CleanPageStats(
        borders_cleaned=b_chg,
        dewarp_bow_px=bow,
        illum_normalized=i_chg,
        specks_removed=n_sp,
    )


def clean_page_image(
    image: Image.Image,
    *,
    borders: bool = True,
    dewarp: bool = True,
    illumination: bool = True,
    despeckle: bool = True,
) -> tuple[Image.Image, CleanPageStats]:
    """Clean a PIL page image to an 8-bit grayscale ``L`` image plus diagnostic ``CleanPageStats``."""
    luma = np.asarray(to_luma_image(flatten_alpha(image)))
    cleaned, stats = clean_page_gray(
        luma,
        borders=borders,
        dewarp=dewarp,
        illumination=illumination,
        despeckle=despeckle,
    )
    return Image.fromarray(cleaned, mode="L"), stats
