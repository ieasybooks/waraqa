"""Page images from a PDF (any pages) or from image files."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from ..ocr import flatten_alpha
from .page import Source

DPI = 200
MAX_SIDE = 2200  # pixels: enough for small print and diacritics, keeps big pages fast
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PageImage:
    name: str
    image: Image.Image
    source: Source | None
    source_path: str | None = None


def iter_pages(path: str | Path, pages: Sequence[int] | None = None) -> Iterator[PageImage]:
    """``pages``: 1-based page numbers of a PDF to convert (all when None)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        yield from _pdf_pages(path, pages)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        yield PageImage(path.stem, colour_or_gray(Image.open(path)), None, str(path))
    else:
        raise ValueError(f"not a PDF or an image: {path}")


def _pdf_pages(path: Path, pages: Sequence[int] | None) -> Iterator[PageImage]:
    pdf = pdfium.PdfDocument(path)
    try:
        numbers = pages or range(1, len(pdf) + 1)
        for number in numbers:
            if not 1 <= number <= len(pdf):
                raise ValueError(f"{path.name} has {len(pdf)} pages, no page {number}")
            page = pdf[number - 1]
            width, height = page.get_size()
            scale = min(DPI / 72, MAX_SIDE / max(width, height))
            scan = _is_scan(page, width * height)
            has_text = not scan and page.get_textpage().count_chars() > 20
            image = colour_or_gray(page.render(scale=scale).to_pil())
            yield PageImage(
                f"{path.stem[:30]}_p{number:04d}",
                image,
                Source(str(path), number - 1, scale, has_text, scan),
                str(path),
            )
    finally:
        pdf.close()


def colour_or_gray(image: Image.Image) -> Image.Image:
    """RGB when the page has colour, else grayscale (compositing transparency onto white first)."""
    image = flatten_alpha(image)
    if image.mode in ("1", "L", "I", "I;16", "F"):
        return image.convert("L")
    rgb = image.convert("RGB")
    small = np.asarray(rgb.reduce(4) if min(rgb.size) >= 64 else rgb, dtype=np.int16)
    spread = small.max(axis=2) - small.min(axis=2)
    return rgb if np.percentile(spread, 99.5) >= 16 else rgb.convert("L")


def _is_scan(page: pdfium.PdfPage, page_area: float) -> bool:
    """A scanned page is one image covering (nearly) all of it."""
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
        x0, y0, x1, y1 = obj.get_bounds()
        if (x1 - x0) * (y1 - y0) >= 0.8 * page_area:
            return True
    return False


def parse_page_range(spec: str) -> list[int]:
    """'1-5,8,10-12' -> [1, 2, 3, 4, 5, 8, 10, 11, 12]"""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        first, _, last = part.partition("-")
        a, b = int(first), int(last or first)
        if a < 1 or b < a:
            raise ValueError(f"bad page range: {part}")
        out.extend(range(a, b + 1))
    return out
