"""English lines: a second reader for lines that Waraqa read as (mostly) Latin.

Uses PaddleOCR's English PP-OCRv5 mobile recognizer (Apache-2.0) and keeps its text only when its
confidence beats the primary Arabic reader.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from .._onnx import Device, session
from ..ocr import normalize_contrast

ARABIC_LETTER = "[ء-يپچژکگیٱ]"
LATIN_LETTER = "[A-Za-zÀ-ÖØ-öø-ÿ]"
LINE_HEIGHT = 48
MIN_WIDTH = 320
MAX_WIDTH = 3200


def looks_english(text: str) -> bool:
    """At least 3 Latin letters, Latin >= 70% of letters, and no Arabic word (3+ Arabic letters in a row)."""
    latin = len(re.findall(LATIN_LETTER, text))
    arabic = len(re.findall(ARABIC_LETTER, text))
    return latin >= 3 and latin >= 0.7 * (latin + arabic) and not re.search(ARABIC_LETTER + "{3}", text)


def maybe_english(visual: str, confidence: float) -> bool:
    """Whether a line should also be checked with the Latin fallback reader.

    Fires on lines already looking Latin, or on low-confidence Arabic reads that may be noisy/italic
    French or English misread as mixed Arabic+Latin gibberish.
    """
    if looks_english(visual):
        return True
    if confidence >= 0.78 or len(visual.strip()) < 4:
        return False
    latin = len(re.findall(LATIN_LETTER, visual))
    return latin >= 2 or confidence < 0.62


class EnglishReader:
    def __init__(self, model_path: str | Path, threads: int | None = None, *, device: Device = "cpu"):
        self.session = session(model_path, threads, device=device)
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.characters = ["", *json.loads(meta["characters"]), " "]

    def read(self, gray: np.ndarray) -> tuple[str, float]:
        norm = normalize_contrast(gray, gentle=True)
        probs = self.session.run(None, {self.input_name: _preprocess(norm)})[0][0]
        best, conf = probs.argmax(-1), probs.max(-1)
        keep = np.ones(len(best), bool)
        keep[1:] = best[1:] != best[:-1]
        keep &= best != 0
        text = "".join(self.characters[k] for k in best[keep])
        return text.strip(), float(conf[keep].mean()) if keep.any() else 0.0


def _preprocess(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    width = max(MIN_WIDTH, min(MAX_WIDTH, int(LINE_HEIGHT * w / h)))
    resized_w = min(width, int(math.ceil(LINE_HEIGHT * w / h)))
    img = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (resized_w, LINE_HEIGHT)).astype(np.float32)
    out = np.zeros((3, LINE_HEIGHT, width), np.float32)
    out[:, :, :resized_w] = (img.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    return out[None]
