"""Numbers: a small second reader for the numbers in a line that Waraqa has already read.

The line reader is made for running text, and a lone number gives it no context: ``٠`` can come out as ``.`` and
``٣٣٧٬٤٦٥٫٨٢`` as ``٣٣٧٤٦٥٫٢``. Here each number is cut out of the line and read again by a CTC model that knows only
digits and the signs between them. Its reading is used only when it is sure of every character.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from ._onnx import session
from .ocr import line_crops

MODEL = Path(__file__).with_name("numbers.onnx")
NOT_A_NUMBER = "?"  # the model's answer to a picture of anything else
ALPHABET = f"0123456789٠١٢٣٤٥٦٧٨٩.,٫٬،%٪/:-+() {NOT_A_NUMBER}"  # in the order of the model's classes
LINE_HEIGHT = 40
MAX_WIDTH = 512
PAD_RIGHT = 8  # blank columns after the number, matching training
MIN_CONFIDENCE = 0.9
SHORT = 3  # a line of so few characters without a digit may be a digit that was read as a letter or a dot

# Whole words of characters that the model knows. It would read 12×5 as 125, and has no Persian digits.
_KNOWN = f"[{re.escape(ALPHABET.removesuffix(f' {NOT_A_NUMBER}'))}]+"
NUMBERS = re.compile(rf"(?<!\S){_KNOWN}(?: +{_KNOWN})*(?!\S)")
LEADER = re.compile(r"(?:\. *){3}")  # the dots of a table of contents would be read as zeros


class NumberReader:
    def __init__(self, threads: int | None = None):
        self.session = session(MODEL, threads)

    def read(self, ink: np.ndarray) -> tuple[str, float]:
        """The number in an image (ink 1, paper 0), left to right as printed, and the probability of its least certain
        character. An empty string when the image shows no number."""
        x = np.pad(prepare(ink), ((0, 0), (0, PAD_RIGHT)))
        logprobs = self.session.run(None, {"pictures": x[None, None]})[0][0]
        steps = _first_steps(logprobs)
        text = "".join(ALPHABET[k - 1] for k in logprobs[steps].argmax(-1))
        if NOT_A_NUMBER in text or not re.search(r"\d", text):
            return "", 0.0
        # Paper beside the number may be read as a space.
        steps = steps[len(text) - len(text.lstrip()) : len(text.rstrip())]
        return text.strip(), float(np.exp(logprobs[steps].max(-1).min()))

    def read_line(self, ink: np.ndarray) -> tuple[str, float]:
        """Like ``read``, for a whole line. It is read as it is and cut close to its ink, and only the same answer
        counts: with wide margins a point can be missed, and without them the rule of a table cell can look like a
        one."""
        gray = np.rint(255 * (1 - ink)).astype(np.uint8)
        close = 1 - line_crops(gray, split=False)[0].astype(np.float32) / 255
        (text, confidence), (again, confidence_again) = self.read(ink), self.read(close)
        return (text, max(confidence, confidence_again)) if text == again else ("", 0.0)

    def correct(self, ink: np.ndarray, visual: str, logprobs: np.ndarray, stride: float) -> str:
        """``visual``, the line reader's text for the line ``ink``, with its numbers read again.

        ``logprobs`` are the CTC steps that ``visual`` was decoded from, each ``stride`` columns wide. They tell where
        in the line each character stands."""
        line = visual.strip()
        only_number = re.search(r"\d", line) and NUMBERS.fullmatch(line) and not LEADER.search(line)
        # Empty brackets look like a zero.
        maybe_number = 0 < len(line) <= SHORT and not re.search(r"[\d()]", line)
        if only_number or maybe_number:
            text, confidence = self.read_line(ink)
            return text if confidence >= MIN_CONFIDENCE else visual
        centers = (_first_steps(logprobs) + 0.5) * stride

        def cut(k: int) -> int:
            """The column between characters ``k - 1`` and ``k``: the middle of a space, or half-way. A full stop left
            beside a number would be read as a zero."""
            if k in (0, len(visual)):
                return ink.shape[1] if k else 0
            sides = [centers[i] for i in (k - 1, k) if visual[i] == " "] or centers[k - 1 : k + 1]
            return int(np.mean(sides))

        for words in reversed(list(NUMBERS.finditer(visual))):
            number = re.search(r"\d(?:.*\d)?", words[0])
            if number and not LEADER.search(number[0]):
                start, end = words.start() + number.start(), words.start() + number.end()
                text, confidence = self.read(ink[:, cut(start) : cut(end)])
                if confidence >= MIN_CONFIDENCE:
                    visual = visual[:start] + text + visual[end:]
        return visual


def _first_steps(logprobs: np.ndarray) -> np.ndarray:
    """The step at which each character of the greedy CTC reading begins (class 0 is the blank)."""
    best = logprobs.argmax(-1)
    return np.flatnonzero((best != 0) & (best != np.concatenate(([0], best[:-1]))))


def prepare(ink: np.ndarray) -> np.ndarray:
    """One number as the model takes it: scaled to ``LINE_HEIGHT``, its paper near 0 and its darkest ink near 1."""
    height, width = ink.shape
    new_width = max(8, min(MAX_WIDTH, round(width * LINE_HEIGHT / height)))
    small = cv2.resize(ink, (new_width, LINE_HEIGHT), interpolation=cv2.INTER_AREA)
    paper, darkest = (float(v) for v in np.percentile(small, (15, 99)))
    return np.clip((small - paper) / max(darkest - paper, 24 / 255), -0.5, 1.2)
