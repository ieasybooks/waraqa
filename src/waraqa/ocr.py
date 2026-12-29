"""Line recognizer: image of one printed Arabic text line in, Unicode text out.

Adapted from Ketab OCR (Apache-2.0) for Arabic and classical turath print.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from PIL import Image

from ._onnx import session
from .bidi import logical_from_visual

# Default Hugging Face Hub repository for Waraqa models; falls back to upstream Apache-2.0
# auxiliary book models when an auxiliary file is not mirrored in HUB_REPO.
AUX_HUB_REPO = "iw4p/ketab-ocr"
HUB_REPO = os.environ.get("WARAQA_HUB_REPO", "ieasybooks-org/waraqa")
DEFAULT_VERSION = os.environ.get("WARAQA_VERSION", "v1")
LINE_HEIGHT = 64  # used when a model does not declare its trained line height
LINE_FINDER = "book/lines.onnx"
FINDER_INK = 0.6  # the finder's lines are used only when they hold this much of the ink
MAX_WIDTH = 2048  # allows 512 CTC steps for long, heavily vocalized classical Arabic lines
BATCH_PIXELS = 64 * 1024
MAX_BATCH_SIZE = 32
RECOGNIZE_WINDOW = 64
PAD_RIGHT = 16  # blank columns after each line, matching training
FLATTEN = os.environ.get("WARAQA_FLATTEN", "1") == "1"
UNEVEN = float(os.environ.get("WARAQA_UNEVEN", 40))  # paper brightness range that counts as uneven lighting
INK_LEVEL = float(os.environ.get("WARAQA_INK_LEVEL", 0.5))
GROW = float(os.environ.get("WARAQA_GROW", 0.35))  # slightly generous vertical growth for tall Arabic tashkeel
GAP = float(os.environ.get("WARAQA_GAP", 0.18))  # allows slightly larger gap between base stroke and floating harakat
FAINT = float(os.environ.get("WARAQA_FAINT", 100))
THIN = os.environ.get("WARAQA_THIN", "1") == "1"

ImageLike: TypeAlias = str | Path | Image.Image | np.ndarray


@dataclass(frozen=True)
class Recognition:
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed
    confidence: float  # mean over characters of each character's peak probability (0 when empty)


def hub_config(repo_id: str = HUB_REPO) -> dict:
    """The repo's config.json. Never fails: offline or without the file, an empty dict."""
    try:
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(repo_id, "config.json")).read_text(encoding="utf-8"))
    except Exception:
        return {}


class Waraqa:
    """Arabic OCR for printed text lines (modern and classical turath).

    >>> ocr = Waraqa("models/v1.onnx")
    >>> ocr.read("line.png")
    """

    def __init__(
        self,
        model_path: str | Path,
        threads: int | None = None,
        lines: str | Path | None = None,
        numbers: bool = False,
    ):
        """``lines``: the line finder (``book/lines.onnx``), used to tell apart lines that touch in an image of several
        lines; without it lines are told apart by the blank rows between them only.

        ``numbers``: read each number in a line again with the small number model that comes with the package. The
        confidence of a line stays that of the first reading."""
        self.session = session(model_path, threads)
        self.finder = None
        if lines is not None:
            from .book.text_lines import TextLineDetector

            self.finder = TextLineDetector(lines, threads=threads)
        self.numbers = None
        if numbers:
            from .numbers import NumberReader

            self.numbers = NumberReader(threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.alphabet = json.loads(meta["alphabet"])
        self.version = meta.get("version", "unknown")
        self.line_height = int(meta.get("line_height", LINE_HEIGHT))
        self.max_width = int(meta.get("max_width", MAX_WIDTH))

    @classmethod
    def from_hub(
        cls,
        version: str = DEFAULT_VERSION,
        repo_id: str = HUB_REPO,
        aux_repo_id: str = AUX_HUB_REPO,
        **kwargs,
    ) -> Waraqa:
        """Load a model version from a Hugging Face Hub repo."""
        from huggingface_hub import hf_hub_download

        hub_config(repo_id)
        if "lines" not in kwargs:
            try:
                kwargs["lines"] = hf_hub_download(repo_id, LINE_FINDER)
            except Exception:
                try:
                    kwargs["lines"] = hf_hub_download(aux_repo_id, LINE_FINDER)
                except Exception:
                    kwargs["lines"] = None
        return cls(hf_hub_download(repo_id, f"models/{version}.onnx"), **kwargs)

    def read(self, image: ImageLike, crop: bool = True, split: bool = True) -> str:
        """Read the text in an image of a text line (or a short multi-line crop)."""
        return self.read_many([image], crop=crop, split=split)[0]

    def read_many(self, images: Iterable[ImageLike], crop: bool = True, split: bool = True) -> list[str]:
        """Read many images; lines of similar width are batched together."""
        return [r.text for r in self.recognize(images, crop=crop, split=split)]

    def recognize(self, images: Iterable[ImageLike], crop: bool = True, split: bool = True) -> list[Recognition]:
        """Like ``read_many``, with the left-to-right visual string and a confidence for each image."""
        results: list[Recognition] = []
        pending_owners: list[int] = []
        inputs: list[np.ndarray] = []
        per_image_crops: dict[int, list[Recognition]] = {}
        open_images: list[int] = []
        buffered_cols = 0

        def _flush_window() -> None:
            nonlocal buffered_cols
            if not inputs:
                return
            lines = self._recognize_lines(inputs)
            for owner_idx, rec in zip(pending_owners, lines):
                per_image_crops[owner_idx].append(rec)
            pending_owners.clear()
            inputs.clear()
            buffered_cols = 0

        def _finalize_image(owner_idx: int) -> None:
            raw_parts = per_image_crops.pop(owner_idx)
            parts = [r for r in raw_parts if r.text]
            if len(raw_parts) == 1 or not parts:
                results[owner_idx] = raw_parts[0] if len(raw_parts) == 1 else Recognition("", "", 0.0)
            else:
                results[owner_idx] = Recognition(
                    "\n".join(r.text for r in parts),
                    "\n".join(r.visual for r in parts),
                    float(np.mean([r.confidence for r in parts])),
                )

        for image in images:
            owner_idx = len(results)
            results.append(Recognition("", "", 0.0))
            per_image_crops[owner_idx] = []
            open_images.append(owner_idx)
            gray = to_gray(image)
            crops = (
                line_crops(gray, split, self.finder.detect if self.finder and split else None)
                if crop
                else [normalize_contrast(gray, gentle=True)]
            )
            for c in crops:
                arr = scale_to_height(c, self.line_height, self.max_width)
                pending_owners.append(owner_idx)
                inputs.append(arr)
                buffered_cols += arr.shape[1] + PAD_RIGHT
                if len(inputs) >= RECOGNIZE_WINDOW or buffered_cols >= 4 * BATCH_PIXELS:
                    _flush_window()
                    while len(open_images) > 1:
                        _finalize_image(open_images.pop(0))
        _flush_window()
        while open_images:
            _finalize_image(open_images.pop(0))
        return results

    def _recognize_lines(self, inputs: list[np.ndarray]) -> list[Recognition]:
        results: list[Recognition] = [Recognition("", "", 0.0)] * len(inputs)
        for batch in _batches(inputs):
            width = _round_up(max(inputs[i].shape[1] for i in batch) + PAD_RIGHT, 4)
            x = np.zeros((len(batch), 1, self.line_height, width), np.float32)
            for row, i in enumerate(batch):
                x[row, 0, :, : inputs[i].shape[1]] = inputs[i]
            widths = np.array([inputs[i].shape[1] for i in batch], np.int64)
            logprobs, lengths = self.session.run(None, {"image": x, "widths": widths})
            for row, i in enumerate(batch):
                steps = logprobs[row, : lengths[row]]
                visual, confidences = self._decode(steps)
                if self.numbers:
                    visual = self.numbers.correct(inputs[i], visual, steps, width / logprobs.shape[1])
                visual = visual.strip()
                confidence = float(np.mean(confidences)) if confidences else 0.0
                results[i] = Recognition(logical_from_visual(visual).strip(), visual, confidence)
        return results

    def _decode(self, logprobs: np.ndarray) -> tuple[str, list[float]]:
        """Greedy CTC decoding (class 0 is the blank) -> left-to-right string and peak probability per char."""
        best = logprobs.argmax(-1)
        probs = np.exp(logprobs.max(-1))
        chars: list[str] = []
        confidences: list[float] = []
        previous = 0
        for k, p in zip(best, probs):
            if k != 0 and k != previous:
                chars.append(self.alphabet[k - 1])
                confidences.append(float(p))
            elif k != 0:
                confidences[-1] = max(confidences[-1], float(p))
            previous = k
        return "".join(chars), confidences


def preprocess(
    image: ImageLike, crop: bool = True, line_height: int = LINE_HEIGHT, max_width: int = MAX_WIDTH
) -> np.ndarray:
    """One line: grayscale, dark text on light paper, cropped like training lines, scaled to ``line_height``;
    ink is 1, paper is 0."""
    gray = to_gray(image)
    gray = line_crops(gray, split=False)[0] if crop else normalize_contrast(gray, gentle=True)
    return scale_to_height(gray, line_height, max_width)


def scale_to_height(gray: np.ndarray, line_height: int = LINE_HEIGHT, max_width: int = MAX_WIDTH) -> np.ndarray:
    h, w = gray.shape
    new_width = max(8, min(max_width, round(w * line_height / h)))
    interp = cv2.INTER_CUBIC if h < line_height else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_width, line_height), interpolation=interp)
    return 1.0 - resized.astype(np.float32) / 255.0


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent images (RGBA, LA, PA, RGBa, or transparent palette/key) onto white."""
    has_alpha = image.mode in ("RGBA", "LA", "PA", "RGBa") or (
        image.mode in ("P", "RGB", "L") and "transparency" in image.info
    )
    if not has_alpha:
        return image
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(bg, rgba)
    return composited.convert("L") if image.mode == "LA" else composited.convert("RGB")


def to_luma_image(image: Image.Image) -> Image.Image:
    """Convert any PIL image (including 16-bit grayscale and transparent images) cleanly to 8-bit ``L``."""
    image = flatten_alpha(image)
    if image.mode.startswith("I;16"):
        arr = np.asarray(image, dtype=np.float32)
        return Image.fromarray(np.clip(np.rint(arr / 257.0), 0, 255).astype(np.uint8), mode="L")
    if image.mode == "I":
        arr = np.asarray(image, dtype=np.float32)
        hi = float(arr.max()) if arr.size else 0.0
        lo = float(arr.min()) if arr.size else 0.0
        if hi > 255.0:
            arr = arr / 257.0 if lo >= 0.0 and hi <= 65535.0 else (arr - lo) * (255.0 / max(1.0, hi - lo))
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    if image.mode == "F":
        arr = np.asarray(image, dtype=np.float32)
        if arr.size:
            lo, hi = float(arr.min()), float(arr.max())
            if lo >= 0.0 and hi <= 1.0:
                arr = arr * 255.0
            elif hi > 255.0 or lo < 0.0:
                arr = (arr - lo) * (255.0 / max(1e-6, hi - lo))
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    return image.convert("L")


def to_gray(image: ImageLike) -> np.ndarray:
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        if np.issubdtype(image.dtype, np.unsignedinteger) and image.dtype.itemsize == 2:
            scaled = np.clip(np.rint(image.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
        else:
            scaled = image.astype(np.uint8)
        if scaled.ndim == 2:
            return scaled
        image = Image.fromarray(scaled[..., :4])
    return np.asarray(to_luma_image(image))


def _paper(gray: np.ndarray) -> np.ndarray:
    """The paper without text: wide morphological closing and blur."""
    k = max(3, (min(gray.shape) // 3) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.blur(paper, (k, k))


def _stretch(gray: np.ndarray) -> np.ndarray:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if hi - lo < 25:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _is_dark(gray: np.ndarray) -> bool:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    return hi - lo >= 25 and (gray > (lo + hi) / 2).mean() < 0.5


def normalize_contrast(gray: np.ndarray, gentle: bool = False) -> np.ndarray:
    """Dark text on light paper: invert dark mode, flatten uneven paper, stretch faint print."""
    if min(gray.shape) < 4:
        return gray
    if _is_dark(gray):
        gray = 255 - gray
    if min(gray.shape) >= 8:
        paper = _paper(gray)
        p_lo, p_hi = (float(v) for v in np.percentile(paper, (5, 95)))
        if FLATTEN and (not gentle or p_hi - p_lo > UNEVEN):
            flat = gray.astype(np.float32) / np.maximum(paper.astype(np.float32), 1) * 255
            gray = np.clip(flat, 0, 255).astype(np.uint8)
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if not gentle or hi - lo < FAINT:
        gray = _stretch(gray)
    return gray


def _preserve_thin_strokes(raw_ink: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Keep components of ``raw_ink`` connected to ``seeds`` plus thin isolated strokes (not 1–3px speckles)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw_ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return seeds
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds & raw_ink])] = True
    for comp_id in range(1, n):
        if keep[comp_id]:
            continue
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area >= 4 and (w >= 4 or h >= 4):
            keep[comp_id] = True
    keep[0] = False
    out = keep[labels] | seeds
    if out.mean() > 0.3 and out.sum() > 3 * max(1, int(seeds.sum())):
        return _joined(raw_ink, seeds) if seeds.any() else out
    return out


def _joined(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Parts of ``mask`` connected to a seed pixel; falls back to ``seeds`` if it would flood the image."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return seeds
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds & mask])] = True
    keep[0] = False
    out = keep[labels] | seeds
    if out.mean() > 0.3 and out.sum() > 3 * max(1, seeds.sum()):
        return seeds
    return out


def text_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """Row ranges [top, bottom) holding text lines, attaching nearby dots and Arabic harakat to their line."""
    h, w = ink.shape
    rows = ink.sum(axis=1) > max(1, 0.003 * w)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return []
    tallest = max(b - a for a, b in runs)
    joined = [list(runs[0])]
    for a, b in runs[1:]:
        if a - joined[-1][1] <= max(1, GAP * tallest):
            joined[-1][1] = b
        else:
            joined.append([a, b])
    runs = [(a, b) for a, b in joined]
    tallest = max(b - a for a, b in runs)
    bands = [[a, b] for a, b in runs if b - a >= 0.4 * tallest]
    lines = []
    for a, b in sorted((r for r in runs if r[1] - r[0] < 0.4 * tallest), key=lambda r: r[0] - r[1]):
        near = min(bands, key=lambda r: max(a - r[1], r[0] - b))
        if max(a - near[1], near[0] - b) <= 0.55 * (near[1] - near[0]):  # dots, shadda, stacked harakat
            near[0], near[1] = min(near[0], a), max(near[1], b)
        elif b - a >= 0.25 * tallest:
            lines.append([a, b])
    bands += lines
    bands.sort()
    full = [r for r in bands if not ((r[0] == 0 or r[1] == h) and r[1] - r[0] < 0.75 * tallest)]
    return [(a, b) for a, b in (full or bands)]


def _ink_in(boxes: list, ink: np.ndarray) -> float:
    inside = np.zeros_like(ink)
    for b in boxes:
        inside[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True
    total = int(ink.sum())
    return float((ink & inside).sum()) / total if total else 0.0


def finder_rows(boxes: list, ink: np.ndarray) -> list[tuple[int, int]]:
    h = ink.shape[0]
    rows: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: b[1] - b[3]):
        for r in rows:
            if min(r[1], b[3]) - max(r[0], b[1]) >= 0.5 * min(r[1] - r[0], b[3] - b[1]):
                r[0], r[1] = min(r[0], b[1]), max(r[1], b[3])
                break
        else:
            rows.append([float(b[1]), float(b[3])])
    if not rows:
        return []
    tallest = max(b - a for a, b in rows)
    rows = [r for r in rows if r[1] - r[0] >= 0.4 * tallest]
    rows.sort()
    rows = [r for r in rows if not ((r[0] <= 1 or r[1] >= h - 1) and r[1] - r[0] < 0.75 * tallest)] or rows
    cuts = [0] + [round((a[1] + b[0]) / 2) for a, b in zip(rows, rows[1:])] + [h]
    out = []
    for (top, bottom), r in zip(zip(cuts, cuts[1:]), rows):
        margin = 0.2 * (r[1] - r[0])  # keep floating Arabic harakat just outside the detector's box
        top, bottom = max(top, int(r[0] - margin)), min(bottom, int(np.ceil(r[1] + margin)))
        has = np.flatnonzero(ink[top:bottom].any(axis=1))
        if len(has):
            out.append((top + int(has[0]), top + int(has[-1]) + 1))
    return out


def line_crops(
    gray: np.ndarray, split: bool = True, finder: Callable[[np.ndarray], list] | None = None
) -> list[np.ndarray]:
    """Cut each text line out of an image the way training lines are framed (margins ~20% of line height)."""
    g, read = normalize_contrast(gray), normalize_contrast(gray, gentle=True)
    if min(g.shape) < 4 or int(g.max()) - int(g.min()) < 25:
        return [read]
    blurred = g if min(g.shape) < 36 else cv2.medianBlur(g, 3)
    if int(blurred.max()) - int(blurred.min()) < 25:
        blurred = g
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    lo, hi = float(blurred.min()), float(np.percentile(blurred, 99))
    strict, loose = min(otsu, lo + INK_LEVEL * (hi - lo)), min(otsu, lo + 0.8 * (hi - lo))
    ink = blurred <= strict
    if THIN:
        ink = _preserve_thin_strokes(g <= strict, ink)
    soft = _joined(g <= loose, ink) if THIN else blurred <= loose
    bands = text_bands(ink)
    if finder is not None and split:
        boxes = finder(g)
        rows = finder_rows(boxes, ink)
        if len(rows) > len(bands) and _ink_in(boxes, ink) >= FINDER_INK:
            bands = rows
    if not bands:
        return [read]
    if not split or len(bands) == 1:
        bands = [max(bands, key=lambda r: r[1] - r[0])]
    height, width = g.shape
    crops = []
    for i, (top, bottom) in enumerate(bands):
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        if len(cols) == 0:
            continue
        th = bottom - top
        up = (bands[i - 1][1] + top) // 2 if i > 0 else 0
        down = (bottom + bands[i + 1][0]) // 2 if i + 1 < len(bands) else height
        grow = max(1, round(GROW * th))
        left, right = cols[0], cols[-1] + 1
        need = max(1, 0.003 * (right - left))
        t, b = top, bottom
        while t > max(up, top - grow) and soft[t - 1, left:right].sum() >= need:
            t -= 1
        while b < min(down, bottom + grow) and soft[b, left:right].sum() >= need:
            b += 1
        while left > max(0, cols[0] - grow) and soft[t:b, left - 1].any():
            left -= 1
        while right < min(width, cols[-1] + 1 + grow) and soft[t:b, right].any():
            right += 1
        th = b - t
        pv, ph = max(2, round(0.2 * th)), max(2, round(0.4 * th))
        y0_want, y1_want = t - pv, b + pv
        x0_want, x1_want = left - ph, right + ph
        y0, y1 = max(up, y0_want), min(down, y1_want)
        x0, x1 = max(0, x0_want), min(width, x1_want)
        crop = read[y0:y1, x0:x1]
        # Pad with paper color if ink sits right against the image edge (matches training margins)
        pad_t = max(0, y0 - y0_want) if i == 0 else 0
        pad_b = max(0, y1_want - y1) if i == len(bands) - 1 else 0
        pad_l = max(0, x0 - x0_want)
        pad_r = max(0, x1_want - x1)
        if crop.size and (pad_t or pad_b or pad_l or pad_r):
            paper = int(np.percentile(crop, 90))
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=paper)
        crops.append(crop)
    return crops or [read]


def trim_margins(gray: np.ndarray, vertical: float = 0.6, horizontal: float = 1.5) -> np.ndarray:
    lo, hi = int(gray.min()), int(gray.max())
    if hi - lo < 40:
        return gray
    ink = gray < (lo + hi) / 2
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    text_height = bottom - top
    pad_v = max(2, int(round(vertical * text_height)))
    pad_h = max(2, int(round(horizontal * text_height)))
    return gray[max(0, top - pad_v) : bottom + pad_v, max(0, left - pad_h) : right + pad_h]


def _batches(inputs: list[np.ndarray]) -> Iterable[list[int]]:
    order = sorted(range(len(inputs)), key=lambda i: inputs[i].shape[1])
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order):
            count = end - start + 1
            padded_w = _round_up(inputs[order[end]].shape[1] + PAD_RIGHT, 4)
            if count > MAX_BATCH_SIZE or count * padded_w > BATCH_PIXELS:
                break
            end += 1
        yield order[start:end]
        start = end


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple
