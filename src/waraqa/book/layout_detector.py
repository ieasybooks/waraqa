"""Layout detector: RT-DETRv2 (Docling Heron base or Waraqa turath fine-tune, Apache-2.0) run with ONNX Runtime.

Supports both standard 17-class Docling Heron checkpoints and Waraqa's extended 20-class classical turath
checkpoints (adding ``matn``, ``sharh``, and ``marginalia``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .._onnx import Device, session
from .geometry import Box

# Standard Docling Heron 17 layout classes (in order) + 3 classical Arabic turath classes.
BASE_LAYOUT_LABELS: tuple[str, ...] = (
    "caption",
    "footnote",
    "formula",
    "list_item",
    "page_footer",
    "page_header",
    "picture",
    "section_header",
    "table",
    "text",
    "title",
    "document_index",
    "code",
    "checkbox_selected",
    "checkbox_unselected",
    "form",
    "key_value_region",
)

TURATH_LAYOUT_LABELS: tuple[str, ...] = (
    *BASE_LAYOUT_LABELS,
    "matn",
    "sharh",
    "marginalia",
)


@dataclass(frozen=True)
class Region:
    label: str
    box: Box
    score: float


class LayoutDetector:
    def __init__(
        self, model_path: str | Path, *, threshold: float = 0.3, threads: int | None = None, device: Device = "cpu"
    ):
        self.session = session(model_path, threads, device=device)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels: list[str] = json.loads(meta["labels"])
        self.size = int(meta.get("input_size", 640))
        self.threshold = threshold

    def detect(self, page: Image.Image) -> list[Region]:
        width, height = page.size
        x = np.asarray(page.convert("RGB").resize((self.size, self.size), Image.BILINEAR), np.float32) / 255.0
        logits, boxes = self.session.run(None, {"image": x.transpose(2, 0, 1)[None]})
        return regions_from_outputs(logits[0], boxes[0], self.labels, width, height, self.threshold)


def regions_from_outputs(
    logits: np.ndarray, boxes: np.ndarray, labels: list[str], width: int, height: int, threshold: float
) -> list[Region]:
    """RT-DETR post-processing: logits [queries, classes], boxes [queries, (cx, cy, w, h) relative] -> regions."""
    n_queries, n_classes = logits.shape
    scores = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
    top = np.argsort(-scores, kind="stable")[:n_queries]
    cx, cy, w, h = boxes[top // n_classes].T
    corners = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * [width, height, width, height]
    return [
        Region(labels[int(k % n_classes)], (float(c[0]), float(c[1]), float(c[2]), float(c[3])), float(s))
        for k, c, s in zip(top, corners, scores[top])
        if s > threshold
    ]
