"""Couplet (bayt) pairing: a small transformer over a page's lines that pairs right and left hemistichs.

Maps Waraqa's classical turath roles/regions (matn, sharh, marginalia) cleanly onto the 59-feature schema
expected by ``book/couplets.onnx``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .._onnx import Device, session
from .geometry import area, contains_center, line_height
from .layout_detector import Region
from .rules import Layout

ROLES = ["body", "heading", "header", "pagenum", "footnote", "poetry", "caption", "table", "figure_text", "other"]
ROLE_ALIAS = {
    "matn": "body",
    "sharh": "body",
    "marginalia": "footnote",
    "code": "other",
}
REGIONS = [
    "text",
    "section_header",
    "page_header",
    "page_footer",
    "footnote",
    "caption",
    "picture",
    "table",
    "formula",
    "list_item",
    "ornament",
]
REGION_ALIAS = {
    "title": "section_header",
    "code": "text",
    "matn": "text",
    "sharh": "text",
    "marginalia": "footnote",
    "key_value_region": "text",
    "form": "text",
    "document_index": "text",
    "checkbox_selected": "ornament",
    "checkbox_unselected": "ornament",
}
FIGURE_TAG = re.compile(r"^(شكل|جدول|رسم|صورة|خريطة|لوحة|مخطط|شکل|نمودار|تصویر|عکس|نقشه)")
N_BASE = 33 + len(REGIONS) + 2
N_FEATURES = N_BASE + len(ROLES) + 3
N_PAIRWISE = 10


class CoupletModel:
    def __init__(self, model_path: str | Path, threads: int | None = None, *, device: Device = "cpu"):
        self.session = session(model_path, threads, device=device)

    def pairs(self, boxes, texts, width, height, regions: Sequence[Region], rules: Layout) -> list[tuple[int, int]]:
        """-> [(right half, left half)]"""
        n = len(boxes)
        if n < 2:
            return []
        f, g = features(boxes, texts, width, height, regions, rules)
        scores = self.session.run(None, {"lines": f[None], "pairwise": g[None]})[0][0]
        partner = scores.argmax(-1)
        found = [(i, int(j)) for i, j in enumerate(partner) if j < n and partner[j] == i and i < j]
        return [tuple(sorted(p, key=lambda i: -boxes[i][2])) for p in found]  # type: ignore[misc]


def features(boxes, texts, width, height, regions: Sequence[Region], rules: Layout) -> tuple[np.ndarray, np.ndarray]:
    n = len(boxes)
    a = np.array(boxes, np.float32).reshape(-1, 4)
    hm = max(4.0, line_height(boxes))
    x0, y0, x1, y1 = a.T
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    tx0, tx1 = np.percentile(x0, 10), np.percentile(x1, 90)
    ty0, ty1 = y0.min(), y1.max()
    th = max(1.0, ty1 - ty0)
    median_w = float(np.median(w))
    f = np.zeros((n, N_FEATURES), np.float32)
    f[:, 0], f[:, 1], f[:, 2], f[:, 3] = x0 / width, x1 / width, y0 / height, y1 / height
    f[:, 4], f[:, 5], f[:, 6], f[:, 7] = w / width, np.clip(h / hm / 3, 0, 3), cx / width, cy / height
    f[:, 8], f[:, 9] = np.clip((tx1 - x1) / hm / 10, -1, 3), np.clip((x0 - tx0) / hm / 10, -1, 3)
    f[:, 10], f[:, 11] = (y0 - ty0) / th, (ty1 - y1) / th
    f[:, 12] = np.clip(w / max(1, median_w), 0, 3)
    idx = np.arange(n)
    for i in range(n):
        overlap = (np.minimum(x1, x1[i]) - np.maximum(x0, x0[i])) > 0.3 * np.minimum(w, w[i])
        up = overlap & (y1 <= cy[i]) & (idx != i)
        down = overlap & (y0 >= cy[i]) & (idx != i)
        f[i, 13] = np.clip((y0[i] - y1[up].max()) / hm / 5, 0, 3) if up.any() else 3
        f[i, 14] = np.clip((y0[down].min() - y1[i]) / hm / 5, 0, 3) if down.any() else 3
        row = np.abs(cy - cy[i]) < 0.5 * hm
        f[i, 15] = row.sum() / 4
        f[i, 16] = (row & (x1 > x1[i])).sum() / 4
        f[i, 17] = np.clip(np.median(h[row]) / max(1, h[i]), 0, 3)
        if up.any():
            j = np.where(up)[0][np.argmax(y1[up])]
            f[i, 18] = np.clip((x1[j] - x1[i]) / hm / 5, -3, 3)
            f[i, 19] = np.clip((x0[i] - x0[j]) / hm / 5, -3, 3)
            f[i, 20] = np.clip(h[j] / max(1, h[i]), 0, 3)
        if down.any():
            j = np.where(down)[0][np.argmin(y0[down])]
            f[i, 21] = np.clip((x1[j] - x1[i]) / hm / 5, -3, 3)
            f[i, 22] = np.clip(h[j] / max(1, h[i]), 0, 3)
        t = (texts[i] or "").strip()
        f[i, 23] = bool(t)
        f[i, 24] = min(len(t), 200) / 100
        f[i, 25] = bool(t) and bool(re.fullmatch(r"[\s\-–—()\[\]۰-۹٠-٩0-9.:/]+", t))
        f[i, 26] = bool(t) and t[:1] in "-–—•▪*"
        f[i, 27] = bool(re.match(r"^[۰-۹٠-٩0-9]+\s*[.\-)]", t))
        f[i, 28] = bool(FIGURE_TAG.match(t))
        f[i, 29] = t.endswith(":")
        f[i, 30] = sum(c.isascii() and c.isalpha() for c in t) / max(1, len(t))
    f[:, 31] = width / height
    f[:, 32] = n / 100
    for i, b in enumerate(boxes):
        region = _region_of(b, regions)
        if region is None:
            f[i, 33 + len(REGIONS)] = 1
            continue
        label = REGION_ALIAS.get(region.label, region.label)
        if label in REGIONS:
            f[i, 33 + REGIONS.index(label)] = 1
        f[i, 34 + len(REGIONS)] = region.score
    position = {i: k for k, i in enumerate(rules.order)}
    partner = {a_: b_ for a_, b_ in rules.pairs} | {b_: a_ for a_, b_ in rules.pairs}
    for i in range(n):
        raw_role = str(rules.roles.get(i, "body"))
        role = ROLE_ALIAS.get(raw_role, raw_role)
        f[i, N_BASE + (ROLES.index(role) if role in ROLES else 0)] = 1
        f[i, N_BASE + len(ROLES)] = i in rules.starts
        f[i, N_BASE + len(ROLES) + 1] = i in partner
        f[i, N_BASE + len(ROLES) + 2] = position.get(i, n) / max(1, n)
    g = np.zeros((n, n, N_PAIRWISE), np.float32)
    for p, q in zip(rules.order, rules.order[1:]):
        g[p, q, 8] = 1
    for p, q in partner.items():
        g[p, q, 9] = 1
    g[..., 0] = (cx[None, :] - cx[:, None]) / width
    g[..., 1] = (cy[None, :] - cy[:, None]) / height
    g[..., 2] = np.clip((y0[None, :] - y1[:, None]) / hm / 5, -3, 3)
    g[..., 3] = np.clip((x1[None, :] - x0[:, None]) / hm / 10, -3, 3)
    min_w = np.maximum(1, np.minimum(w[:, None], w[None, :]))
    min_h = np.maximum(1, np.minimum(h[:, None], h[None, :]))
    g[..., 4] = np.clip((np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])) / min_w, -2, 1)
    g[..., 5] = np.clip((np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])) / min_h, -2, 1)
    g[..., 6] = np.clip((x1[None, :] - x1[:, None]) / hm / 10, -3, 3)
    g[..., 7] = np.clip((x0[None, :] - x0[:, None]) / hm / 10, -3, 3)
    return f, g


def _region_of(box, regions: Sequence[Region]) -> Region | None:
    hits = [r for r in regions if contains_center(r.box, box)]
    return min(hits, key=lambda r: area(r.box)) if hits else None
