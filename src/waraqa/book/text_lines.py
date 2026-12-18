"""Text line finder: PaddleOCR's PP-OCRv5 mobile detector (DBNet, Apache-2.0) run with ONNX Runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyclipper

from .._onnx import session
from .geometry import Box

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SMALL = 160
MAX_ZOOM = 4.0
MARGIN = 8


@dataclass(frozen=True)
class DBSettings:
    long_side: int = 960
    threshold: float = 0.3
    box_threshold: float = 0.6
    unclip_ratio: float = 1.5
    max_candidates: int = 1000
    min_size: int = 3
    recovery_threshold: float = 0.45


@dataclass
class PageLines:
    boxes: list[Box]
    weak: list[Box]
    quads: list[np.ndarray] = field(default_factory=list, compare=False)


class TextLineDetector:
    """Finds every text line on a page and returns its axis-aligned box in page pixels."""

    def __init__(self, model_path: str | Path, settings: DBSettings = DBSettings(), threads: int | None = None):
        self.session = session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.settings = settings

    def detect(self, gray: np.ndarray) -> list[Box]:
        height, width = gray.shape
        if height >= SMALL:
            return self._detect(gray)
        padded = cv2.copyMakeBorder(gray, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_REPLICATE)
        scale = max(1.0, min(MAX_ZOOM, SMALL / padded.shape[0]))
        big = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.0 else padded
        sx = big.shape[1] / padded.shape[1]
        sy = big.shape[0] / padded.shape[0]
        boxes = []
        for b in self._detect(big):
            x0, y0 = max(0.0, b[0] / sx - MARGIN), max(0.0, b[1] / sy - MARGIN)
            x1, y1 = min(float(width), b[2] / sx - MARGIN), min(float(height), b[3] / sy - MARGIN)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes.append((x0, y0, x1, y1))
        return boxes

    def detect_page(self, gray: np.ndarray, *, recover: bool = True) -> PageLines:
        """Keep primary quadrilaterals and optional recovery proposals from one contour pass."""
        cutoff = self.settings.box_threshold
        floor = self.settings.recovery_threshold
        if recover and not 0 < floor <= 1:
            raise ValueError("recovery_threshold must be in (0, 1]")
        if gray.shape[0] < SMALL:
            return PageLines(self.detect(gray), [])
        height, width = gray.shape
        reliable, weak, quads = [], [], []
        threshold = min(floor, cutoff) if recover else cutoff
        for quad, score in _scored_boxes(self._map(gray), width, height, self.settings, threshold):
            if score >= cutoff:
                reliable.append(axis_box(quad))
                quads.append(quad)
            else:
                weak.append(axis_box(quad))
        return PageLines(reliable, weak, quads)

    def _map(self, gray: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: preprocess(gray, self.settings.long_side)})[0][0, 0]

    def _detect(self, gray: np.ndarray) -> list[Box]:
        height, width = gray.shape
        prob = self._map(gray)
        return [axis_box(q) for q in boxes_from_map(prob, width, height, self.settings)]


def preprocess(gray: np.ndarray, long_side: int) -> np.ndarray:
    h, w = gray.shape
    ratio = long_side / max(h, w) if max(h, w) > long_side else 1.0
    rh = max(int(round(int(h * ratio) / 32) * 32), 32)
    rw = max(int(round(int(w * ratio) / 32) * 32), 32)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if (rh, rw) != (h, w):
        img = cv2.resize(img, (rw, rh))
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return img.transpose(2, 0, 1)[None].astype(np.float32)


def boxes_from_map(prob: np.ndarray, width: int, height: int, settings: DBSettings = DBSettings()) -> list[np.ndarray]:
    return [quad for quad, _ in _scored_boxes(prob, width, height, settings, settings.box_threshold)]


def _scored_boxes(prob: np.ndarray, width: int, height: int, settings: DBSettings, floor: float):
    mask = (prob > settings.threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = width / prob.shape[1], height / prob.shape[0]
    for contour in contours[: settings.max_candidates]:
        points, short_side = _mini_box(contour)
        if short_side < settings.min_size:
            continue
        score = _mean_score(prob, points)
        if score < floor:
            continue
        points, short_side = _mini_box(_unclip(points, settings.unclip_ratio).reshape(-1, 1, 2))
        if short_side < settings.min_size + 2:
            continue
        points[:, 0] = np.clip(np.round(points[:, 0] * sx), 0, width)
        points[:, 1] = np.clip(np.round(points[:, 1] * sy), 0, height)
        yield points.astype(np.int32), score


def axis_box(quad: np.ndarray) -> Box:
    xs, ys = quad[:, 0].astype(float), quad[:, 1].astype(float)
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def _mini_box(contour: np.ndarray) -> tuple[np.ndarray, float]:
    rect = cv2.minAreaRect(contour)
    p = sorted(cv2.boxPoints(rect).tolist(), key=lambda q: q[0])
    left = (p[0], p[1]) if p[1][1] > p[0][1] else (p[1], p[0])
    right = (p[2], p[3]) if p[3][1] > p[2][1] else (p[3], p[2])
    return np.array([left[0], right[0], right[1], left[1]], np.float32), min(rect[1])


def _mean_score(prob: np.ndarray, box: np.ndarray) -> float:
    h, w = prob.shape
    x0 = max(0, min(math.floor(box[:, 0].min()), w - 1))
    x1 = max(0, min(math.ceil(box[:, 0].max()), w - 1))
    y0 = max(0, min(math.floor(box[:, 1].min()), h - 1))
    y1 = max(0, min(math.ceil(box[:, 1].max()), h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, (box - [x0, y0]).reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(prob[y0 : y1 + 1, x0 : x1 + 1], mask)[0]


def _unclip(box: np.ndarray, ratio: float) -> np.ndarray:
    distance = cv2.contourArea(box) * ratio / cv2.arcLength(box, True)
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return np.array(offset.Execute(distance)[0], np.float32)
