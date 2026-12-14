"""Page images from a PDF (any pages) or from image files."""

from __future__ import annotations

import ctypes
import math
import tempfile
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from ..ocr import flatten_alpha, to_luma_image
from ._paths import _check_regular_read_target, _copy_and_hash_regular_file
from .page import Source, _GlyphSlot

DPI = 200
MAX_SIDE = 2200  # pixels: enough for small print and diacritics, keeps big pages fast
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PageImage:
    name: str
    image: Image.Image
    source: Source | None
    image_path: str | None = None

    @property
    def source_path(self) -> str | None:
        return self.source.pdf if self.source is not None else self.image_path


def iter_pages(
    path: str | Path,
    pages: Sequence[int] | None = None,
    *,
    _snapshot_path: Path | None = None,
    _pdf_sha256: str | None = None,
    _canonical_pdf: str | None = None,
    _display_stem: str | None = None,
) -> Iterator[PageImage]:
    """``pages``: 1-based page numbers of a PDF to convert (all when None)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        yield from _pdf_pages(
            path,
            pages,
            snapshot_path=_snapshot_path,
            pdf_sha256=_pdf_sha256,
            canonical_pdf=_canonical_pdf,
            display_stem=_display_stem,
        )
    elif suffix in IMAGE_SUFFIXES:
        _check_regular_read_target(path)
        canonical_img = str(path.resolve(strict=False))
        with Image.open(path) as opened:
            img = colour_or_gray(opened)
        yield PageImage(_display_stem or path.stem, img, None, image_path=canonical_img)
    else:
        raise ValueError(f"not a PDF or an image: {path}")


def _yield_pdf_pages(
    pdf_path: Path,
    display_name: str,
    display_stem: str,
    canonical_pdf: str,
    pdf_sha256: str | None,
    pages: Sequence[int] | None,
) -> Iterator[PageImage]:
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        numbers = range(1, len(pdf) + 1) if pages is None else pages
        for number in numbers:
            if not 1 <= number <= len(pdf):
                raise ValueError(f"{display_name} has {len(pdf)} pages, no page {number}")
            page = pdf[number - 1]
            width, height = page.get_size()
            scale = min(DPI / 72, MAX_SIDE / max(width, height))
            scan = _is_scan(page, width * height)
            has_text = not scan and _visible_text_char_count(page) > 20
            image = colour_or_gray(page.render(scale=scale).to_pil())
            yield PageImage(
                f"{display_stem[:30]}_p{number:04d}",
                image,
                Source(canonical_pdf, number - 1, scale, has_text, scan, sha256=pdf_sha256),
            )
    finally:
        pdf.close()


def _pdf_pages(
    path: Path,
    pages: Sequence[int] | None,
    *,
    snapshot_path: Path | None = None,
    pdf_sha256: str | None = None,
    canonical_pdf: str | None = None,
    display_stem: str | None = None,
) -> Iterator[PageImage]:
    if pages is not None and len(pages) == 0:
        raise ValueError("page selection must not be empty")
    stem = display_stem or path.stem
    resolved_pdf = canonical_pdf or str(path.resolve(strict=False))
    if snapshot_path is not None:
        yield from _yield_pdf_pages(snapshot_path, path.name, stem, resolved_pdf, pdf_sha256, pages)
        return
    with tempfile.TemporaryDirectory(prefix=".waraqa-pdfsnap-") as snap_dir:
        snap_file = Path(snap_dir) / "source.pdf"
        digest = _copy_and_hash_regular_file(path, snap_file)
        yield from _yield_pdf_pages(snap_file, path.name, stem, resolved_pdf, digest, pages)


def colour_or_gray(image: Image.Image) -> Image.Image:
    """RGB when the page has colour, else grayscale (compositing transparency and scaling 16-bit gray first)."""
    image = flatten_alpha(image)
    if image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16"):
        return to_luma_image(image)
    rgb = image.convert("RGB")
    small = np.asarray(rgb.reduce(4) if min(rgb.size) >= 64 else rgb, dtype=np.int16)
    spread = small.max(axis=2) - small.min(axis=2)
    return rgb if np.percentile(spread, 99.5) >= 16 else rgb.convert("L")


def _rect_union_area(rects: list[tuple[float, float, float, float]]) -> float:
    """Exact area of the union of axis-aligned rectangles ``(x0, y0, x1, y1)``."""
    if not rects:
        return 0.0
    xs = sorted({x for r in rects for x in (r[0], r[2])})
    area = 0.0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        if xb <= xa:
            continue
        intervals = sorted((r[1], r[3]) for r in rects if r[0] <= xa and r[2] >= xb)
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        area += (xb - xa) * covered_y
    return area


def _transform_point(m: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _intersect_rects(
    a: tuple[float, float, float, float] | None,
    b: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _is_empty_rect(r: tuple[float, float, float, float] | None) -> bool:
    return r is not None and (r[2] <= r[0] or r[3] <= r[1])


def _clip_path_bounds(
    obj, transform: tuple[float, float, float, float, float, float]
) -> tuple[float, float, float, float] | None:
    """Return the page-space AABB intersection of ``obj``'s PDFium clip paths, or ``None`` if unclipped."""
    cp = pdfium_c.FPDFPageObj_GetClipPath(obj)
    if not cp:
        return None
    n_paths = int(pdfium_c.FPDFClipPath_CountPaths(cp))
    if n_paths <= 0:
        return None
    acc: tuple[float, float, float, float] | None = None
    x = ctypes.c_float()
    y = ctypes.c_float()
    for pi in range(n_paths):
        n_segs = int(pdfium_c.FPDFClipPath_CountPathSegments(cp, pi))
        if n_segs <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        xs: list[float] = []
        ys: list[float] = []
        for si in range(n_segs):
            seg = pdfium_c.FPDFClipPath_GetPathSegment(cp, pi, si)
            if seg and pdfium_c.FPDFPathSegment_GetPoint(seg, ctypes.byref(x), ctypes.byref(y)):
                px, py = _transform_point(transform, x.value, y.value)
                xs.append(px)
                ys.append(py)
        if not xs:
            return (0.0, 0.0, 0.0, 0.0)
        acc = _intersect_rects(acc, (min(xs), min(ys), max(xs), max(ys)))
        if _is_empty_rect(acc):
            return acc
    return acc


def _has_clip_path(obj) -> bool:
    """Return True when ``obj`` carries a PDFium path or text clip (unclipped objects report count -1)."""
    cp = pdfium_c.FPDFPageObj_GetClipPath(obj)
    return bool(cp) and int(pdfium_c.FPDFClipPath_CountPaths(cp)) >= 0


def _form_has_zero_fill_alpha(obj) -> bool:
    """Return True when a Form XObject is entered with zero non-stroking alpha (``ca == 0``)."""
    fr, fg, fb, fa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    ok_f = bool(
        pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa))
    )
    return ok_f and fa.value == 0


def _iter_page_objects_entries(
    page: pdfium.PdfPage,
    obj_types: frozenset[int],
    *,
    max_depth: int = 8,
    include_clipped_out_types: frozenset[int] = frozenset(),
) -> Iterator[
    tuple[
        int,
        object,
        tuple[float, float, float, float] | None,
        bool,
        bool,
        tuple[float, float, float, float, float, float],
    ]
]:
    """Yield ``(obj_type, raw_pageobj, clipped_rect, in_zero_alpha_form, has_clip, parent_matrix)`` in paint order."""
    identity = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    bx0, by0, bx1, by1 = page.get_bbox()
    page_clip: tuple[float, float, float, float] = (min(bx0, bx1), min(by0, by1), max(bx0, bx1), max(by0, by1))

    def _walk(
        obj,
        parent_m: tuple[float, float, float, float, float, float],
        parent_clip: tuple[float, float, float, float] | None,
        in_zero_alpha_form: bool,
        parent_has_clip: bool,
        depth: int,
    ):
        otype = int(pdfium_c.FPDFPageObj_GetType(obj))
        if otype == int(pdfium_c.FPDF_PAGEOBJ_FORM):
            if depth >= max_depth:
                return
            form_clip = _intersect_rects(parent_clip, _clip_path_bounds(obj, parent_m))
            if not include_clipped_out_types and _is_empty_rect(form_clip):
                return
            child_zero_alpha = in_zero_alpha_form or _form_has_zero_fill_alpha(obj)
            child_has_clip = parent_has_clip or _has_clip_path(obj)
            m = pdfium_c.FS_MATRIX()
            if not pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)):
                return
            pa, pb, pc, pd, pe, pf = parent_m
            composed = (
                pa * m.a + pc * m.b,
                pb * m.a + pd * m.b,
                pa * m.c + pc * m.d,
                pb * m.c + pd * m.d,
                pa * m.e + pc * m.f + pe,
                pb * m.e + pd * m.f + pf,
            )
            n_sub = int(pdfium_c.FPDFFormObj_CountObjects(obj))
            for idx in range(n_sub):
                sub = pdfium_c.FPDFFormObj_GetObject(obj, idx)
                if sub:
                    yield from _walk(sub, composed, form_clip, child_zero_alpha, child_has_clip, depth + 1)
        elif otype in obj_types:
            left = ctypes.c_float()
            bottom = ctypes.c_float()
            right = ctypes.c_float()
            top = ctypes.c_float()
            if not pdfium_c.FPDFPageObj_GetBounds(
                obj, ctypes.byref(left), ctypes.byref(bottom), ctypes.byref(right), ctypes.byref(top)
            ):
                return
            pts = (
                _transform_point(parent_m, left.value, bottom.value),
                _transform_point(parent_m, left.value, top.value),
                _transform_point(parent_m, right.value, bottom.value),
                _transform_point(parent_m, right.value, top.value),
            )
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            obj_rect: tuple[float, float, float, float] = (min(xs), min(ys), max(xs), max(ys))
            effective_clip = _intersect_rects(parent_clip, _clip_path_bounds(obj, parent_m))
            clipped = _intersect_rects(obj_rect, effective_clip)
            if clipped is None or _is_empty_rect(clipped):
                if otype in include_clipped_out_types:
                    yield otype, obj, None, in_zero_alpha_form, True, parent_m
                return
            partially_cropped = (
                clipped[0] > obj_rect[0] + 1e-3
                or clipped[1] > obj_rect[1] + 1e-3
                or clipped[2] < obj_rect[2] - 1e-3
                or clipped[3] < obj_rect[3] - 1e-3
            )
            has_clip = parent_has_clip or _has_clip_path(obj) or partially_cropped
            yield otype, obj, clipped, in_zero_alpha_form, has_clip, parent_m

    n_objs = int(pdfium_c.FPDFPage_CountObjects(page))
    for i in range(n_objs):
        obj = pdfium_c.FPDFPage_GetObject(page, i)
        if obj:
            yield from _walk(obj, identity, page_clip, False, False, 0)


def _iter_page_objects_multi(
    page: pdfium.PdfPage,
    obj_types: frozenset[int],
    *,
    max_depth: int = 8,
    include_clipped_out_types: frozenset[int] = frozenset(),
) -> Iterator[tuple[int, object, tuple[float, float, float, float] | None, bool, bool]]:
    """Yield ``(obj_type, raw_pageobj, clipped_rect, in_zero_alpha_form, has_clip)`` in paint order."""
    for otype, obj, rect, in_zero_alpha_form, has_clip, _ in _iter_page_objects_entries(
        page, obj_types, max_depth=max_depth, include_clipped_out_types=include_clipped_out_types
    ):
        yield otype, obj, rect, in_zero_alpha_form, has_clip


def _text_obj_user_basis(
    obj,
    parent_m: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return unit ``(bx, by, ux, uy)`` baseline and ascent vectors of ``obj`` in source page user space."""
    m = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)):
        pa, pb, pc, pd, _, _ = parent_m
        bx = pa * m.a + pc * m.b
        by = pb * m.a + pd * m.b
        ux = pa * m.c + pc * m.d
        uy = pb * m.c + pd * m.d
    else:
        bx, by, ux, uy = parent_m[0], parent_m[1], parent_m[2], parent_m[3]
    bn = math.hypot(bx, by)
    nbx, nby = (bx / bn, by / bn) if bn > 1e-9 else (1.0, 0.0)
    un = math.hypot(ux, uy)
    nux, nuy = (ux / un, uy / un) if un > 1e-9 else (-nby, nbx)
    return nbx, nby, nux, nuy


def _text_obj_effective_scales(
    obj,
    parent_m: tuple[float, float, float, float, float, float],
) -> tuple[float, float]:
    """Return effective ``(x_scale, y_scale)`` EM extents of ``obj`` in source page user space."""
    fs = ctypes.c_float()
    if not pdfium_c.FPDFTextObj_GetFontSize(obj, ctypes.byref(fs)) or fs.value <= 0.0:
        return 0.0, 0.0
    m = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)):
        pa, pb, pc, pd, _, _ = parent_m
        bx = pa * m.a + pc * m.b
        by = pb * m.a + pd * m.b
        ux = pa * m.c + pc * m.d
        uy = pb * m.c + pd * m.d
    else:
        bx, by, ux, uy = parent_m[0], parent_m[1], parent_m[2], parent_m[3]
    sx = max(abs(bx), abs(ux))
    sy = max(abs(by), abs(uy))
    return float(fs.value) * (sx if sx > 1e-9 else 1.0), float(fs.value) * (sy if sy > 1e-9 else 1.0)


def _text_obj_effective_font_size(
    obj,
    parent_m: tuple[float, float, float, float, float, float],
) -> float:
    """Return effective rendered font size of ``obj`` in source page user space, or 0.0 if unavailable."""
    fs = ctypes.c_float()
    if not pdfium_c.FPDFTextObj_GetFontSize(obj, ctypes.byref(fs)) or fs.value <= 0.0:
        return 0.0
    m = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m)):
        pa, pb, pc, pd, _, _ = parent_m
        ux = pa * m.c + pc * m.d
        uy = pb * m.c + pd * m.d
    else:
        ux, uy = parent_m[2], parent_m[3]
    un = math.hypot(ux, uy)
    return float(fs.value) * (un if un > 1e-9 else 1.0)


def _page_basis_to_dst(
    page: pdfium.PdfPage,
    user_rect: tuple[float, float, float, float],
    user_basis: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Map source user-space ``(bx, by, ux, uy)`` into destination raster user-space unit vectors."""
    w, h = page.get_size()
    scale = 1000.0
    iw, ih = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    ox = 0.5 * (user_rect[0] + user_rect[2])
    oy = 0.5 * (user_rect[1] + user_rect[3])
    step = 10.0
    dx0, dy0 = ctypes.c_int(), ctypes.c_int()
    pdfium_c.FPDF_PageToDevice(page, 0, 0, iw, ih, 0, ox, oy, ctypes.byref(dx0), ctypes.byref(dy0))

    def _map_vec(vx: float, vy: float, fallback: tuple[float, float]) -> tuple[float, float]:
        dx1, dy1 = ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDF_PageToDevice(
            page, 0, 0, iw, ih, 0, ox + vx * step, oy + vy * step, ctypes.byref(dx1), ctypes.byref(dy1)
        )
        rx = (dx1.value - dx0.value) / scale
        ry = -(dy1.value - dy0.value) / scale
        norm = math.hypot(rx, ry)
        if norm < 1e-6:
            return fallback
        nx, ny = rx / norm, ry / norm
        if abs(nx) < 1e-4:
            return 0.0, (1.0 if ny >= 0.0 else -1.0)
        if abs(ny) < 1e-4:
            return (1.0 if nx >= 0.0 else -1.0), 0.0
        return nx, ny

    bx, by, ux, uy = user_basis
    dbx, dby = _map_vec(bx, by, (1.0, 0.0))
    dux, duy = _map_vec(ux, uy, (-dby, dbx))
    return dbx, dby, dux, duy


def _iter_page_objects_info(
    page: pdfium.PdfPage,
    obj_type: int,
    *,
    max_depth: int = 8,
    include_clipped_out: bool = False,
) -> Iterator[tuple[object, tuple[float, float, float, float] | None, bool, bool]]:
    """Yield ``(raw_pageobj, clipped_rect, in_zero_alpha_form, has_clip)`` in page user space."""
    include_types = frozenset({obj_type}) if include_clipped_out else frozenset()
    for _, obj, rect, in_zero_alpha_form, has_clip in _iter_page_objects_multi(
        page, frozenset({obj_type}), max_depth=max_depth, include_clipped_out_types=include_types
    ):
        yield obj, rect, in_zero_alpha_form, has_clip


def _iter_page_objects_with_bounds(
    page: pdfium.PdfPage,
    obj_type: int,
    *,
    max_depth: int = 8,
) -> Iterator[tuple[object, tuple[float, float, float, float]]]:
    """Yield ``(raw_pageobj, (x0, y0, x1, y1))`` in page user space, composing Form CTMs and clips."""
    for obj, rect, _, _ in _iter_page_objects_info(page, obj_type, max_depth=max_depth):
        if rect is not None:
            yield obj, rect


def _is_text_obj_visible(obj) -> bool:
    """Return True when a PDFium text object is actually painted (non-invisible mode and non-zero opacity)."""
    mode = int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))
    if mode in (
        int(pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE),
        int(pdfium_c.FPDF_TEXTRENDERMODE_CLIP),
    ):
        return False
    fr, fg, fb, fa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    sr, sg, sb, sa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    ok_f = bool(
        pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa))
    )
    ok_s = bool(
        pdfium_c.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(sr), ctypes.byref(sg), ctypes.byref(sb), ctypes.byref(sa))
    )
    fill_hidden = ok_f and fa.value == 0
    stroke_hidden = ok_s and sa.value == 0
    if mode in (int(pdfium_c.FPDF_TEXTRENDERMODE_FILL), int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_CLIP)):
        return not fill_hidden
    if mode in (int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE), int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP)):
        return not stroke_hidden
    if mode in (
        int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE),
        int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE_CLIP),
    ):
        return not (fill_hidden and stroke_hidden)
    return True


def _text_needs_render_check(obj) -> bool:
    """Return True when painted text uses near-white, translucent, or non-RGB fill/stroke that may blend into paper."""
    mode = int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))
    fr, fg, fb, fa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    sr, sg, sb, sa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    ok_f = bool(
        pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa))
    )
    ok_s = bool(
        pdfium_c.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(sr), ctypes.byref(sg), ctypes.byref(sb), ctypes.byref(sa))
    )
    fill_uncertain = (not ok_f) or fa.value < 255 or min(fr.value, fg.value, fb.value) >= 240
    stroke_uncertain = (not ok_s) or sa.value < 255 or min(sr.value, sg.value, sb.value) >= 240
    if mode in (int(pdfium_c.FPDF_TEXTRENDERMODE_FILL), int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_CLIP)):
        return fill_uncertain
    if mode in (int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE), int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP)):
        return stroke_uncertain
    if mode in (
        int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE),
        int(pdfium_c.FPDF_TEXTRENDERMODE_FILL_STROKE_CLIP),
    ):
        return fill_uncertain and stroke_uncertain
    return False


def _text_obj_raw_text(obj, tp) -> str:
    n_bytes = int(pdfium_c.FPDFTextObj_GetText(obj, tp, None, 0))
    if n_bytes <= 2:
        return ""
    buf = (ctypes.c_ushort * (n_bytes // 2))()
    written = int(pdfium_c.FPDFTextObj_GetText(obj, tp, buf, n_bytes))
    if written <= 2:
        return ""
    return ctypes.string_at(buf, written - 2).decode("utf-16-le", errors="ignore")


def _text_obj_nonws_text(obj, tp) -> str:
    return "".join(ch for ch in _text_obj_raw_text(obj, tp) if not ch.isspace())


def _text_obj_nonws_count(obj, tp) -> int:
    return len(_text_obj_nonws_text(obj, tp))


def _page_rect_to_device_box(
    page: pdfium.PdfPage,
    img_w: int,
    img_h: int,
    rect: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    dxs: list[int] = []
    dys: list[int] = []
    dx, dy = ctypes.c_int(), ctypes.c_int()
    for px, py in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
        pdfium_c.FPDF_PageToDevice(page, 0, 0, img_w, img_h, 0, px, py, ctypes.byref(dx), ctypes.byref(dy))
        dxs.append(dx.value)
        dys.append(dy.value)
    return (
        max(0, min(dxs)),
        max(0, min(dys)),
        min(img_w, max(dxs) + 1),
        min(img_h, max(dys) + 1),
    )


def _page_rect_to_view_box(
    page: pdfium.PdfPage,
    rect: tuple[float, float, float, float],
) -> list[float]:
    """Map a PDF user-space rect into top-down rendered view coordinates matching ``page.get_size()``."""
    w, h = page.get_size()
    scale = 100.0
    iw, ih = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    dx, dy = ctypes.c_int(), ctypes.c_int()
    xs: list[float] = []
    ys: list[float] = []
    x0, y0, x1, y1 = rect
    for px, py in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
        pdfium_c.FPDF_PageToDevice(page, 0, 0, iw, ih, 0, px, py, ctypes.byref(dx), ctypes.byref(dy))
        xs.append(dx.value / scale)
        ys.append(dy.value / scale)
    vx0 = max(0.0, min(w, min(xs)))
    vy0 = max(0.0, min(h, min(ys)))
    vx1 = max(vx0, min(w, max(xs)))
    vy1 = max(vy0, min(h, max(ys)))
    return [vx0, vy0, vx1, vy1]


def _obj_ptr(obj) -> int | None:
    return ctypes.cast(obj, ctypes.c_void_p).value if obj else None


_GlyphItem = tuple[str, tuple[float, float, float, float], int]


def _nonws_char_boxes(
    tp,
) -> tuple[
    dict[int, list[_GlyphItem]] | None,
    list[_GlyphItem],
]:
    """Return ``(by_obj, all_chars)`` of ``(char, rect, char_index)`` for non-whitespace glyphs on ``tp``.

    Uses ``FPDFText_GetTextObject`` when available (PDFium 5.x+) for exact per-object ownership,
    falling back to bounded ``(char, rect, char_index)`` tuples on older PDFium 4.x builds.
    """
    get_text_obj = getattr(pdfium_c, "FPDFText_GetTextObject", None)
    by_obj: dict[int, list[_GlyphItem]] | None = {} if get_text_obj is not None else None
    all_chars: list[_GlyphItem] = []
    left, right, bottom, top = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    for ci in range(tp.count_chars()):
        ucode = int(pdfium_c.FPDFText_GetUnicode(tp, ci))
        if ucode == 0 or chr(ucode).isspace():
            continue
        if not pdfium_c.FPDFText_GetCharBox(
            tp, ci, ctypes.byref(left), ctypes.byref(right), ctypes.byref(bottom), ctypes.byref(top)
        ):
            continue
        rect = (
            min(left.value, right.value),
            min(bottom.value, top.value),
            max(left.value, right.value),
            max(bottom.value, top.value),
        )
        item: _GlyphItem = (chr(ucode), rect, ci)
        if by_obj is not None:
            owner = get_text_obj(tp, ci)
            ptr = _obj_ptr(owner)
            if ptr is None:
                continue
            by_obj.setdefault(ptr, []).append(item)
        else:
            all_chars.append(item)
    return by_obj, all_chars


def _fallback_own_char_boxes(
    obj_text: str,
    obj_rect: tuple[float, float, float, float],
    all_chars: Sequence[_GlyphItem],
    *,
    page_text: str | None = None,
    char_index: _RectSpatialIndex | None = None,
) -> list[_GlyphItem]:
    """Match an object's glyphs within ``obj_rect`` when ``FPDFText_GetTextObject`` is absent."""
    if not obj_text:
        return []
    n = len(obj_text)
    if page_text is None:
        page_text = "".join(ch for ch, _, _ in all_chars)

    if char_index is not None:
        cand_indices = char_index.query(obj_rect)
        if not cand_indices:
            return []
        cand_set = set(cand_indices)
        best_slice: list[_GlyphItem] | None = None
        best_hits = 0
        checked_starts: set[int] = set()
        first_ch = obj_text[0]
        # Fast path: check candidate starts directly matching the first character inside ``obj_rect``.
        for ci in cand_indices:
            if ci + n <= len(all_chars) and page_text[ci] == first_ch and ci not in checked_starts:
                checked_starts.add(ci)
                if page_text[ci : ci + n] == obj_text:
                    hits = sum(1 for j in range(ci, ci + n) if j in cand_set)
                    if hits > best_hits:
                        best_hits = hits
                        best_slice = list(all_chars[ci : ci + n])
                        if best_hits == n:
                            return best_slice
        # Secondary path for clipped prefixes where char 0 falls outside ``obj_rect``.
        if best_hits < n:
            char_offsets: dict[str, list[int]] = {}
            for k, ch in enumerate(obj_text):
                char_offsets.setdefault(ch, []).append(k)
            for ci in cand_indices:
                for k in char_offsets.get(page_text[ci], ()):
                    start = ci - k
                    if start < 0 or start + n > len(all_chars) or start in checked_starts:
                        continue
                    checked_starts.add(start)
                    if page_text[start : start + n] == obj_text:
                        hits = sum(1 for j in range(start, start + n) if j in cand_set)
                        if hits > best_hits:
                            best_hits = hits
                            best_slice = list(all_chars[start : start + n])
                            if best_hits == n:
                                return best_slice
        if best_slice is not None:
            return best_slice
        return [all_chars[ci] for ci in cand_indices]

    best_slice = None
    best_hits = 0
    start = 0
    while True:
        idx = page_text.find(obj_text, start)
        if idx < 0:
            break
        items = list(all_chars[idx : idx + n])
        hits = sum(
            1 for _, r, _ in items if (hit := _intersect_rects(r, obj_rect)) is not None and not _is_empty_rect(hit)
        )
        if hits > best_hits:
            best_hits = hits
            best_slice = items
        start = idx + 1
    if best_slice is not None:
        return best_slice
    return [
        item
        for item in all_chars
        if (hit := _intersect_rects(item[1], obj_rect)) is not None and not _is_empty_rect(hit)
    ]


def _rendered_text_diff_mask(
    page: pdfium.PdfPage,
    candidate_objs: Sequence[object],
    *,
    before: np.ndarray | None = None,
    probe_scale: float | None = None,
) -> np.ndarray:
    """Render ``page`` with and without ``candidate_objs`` painted, returning a boolean mask of changed pixels."""
    if probe_scale is None:
        w, h = page.get_size()
        probe_scale = min(2.0, 1600.0 / max(1.0, max(w, h)))
    if before is None:
        before = np.asarray(page.render(scale=probe_scale).to_pil().convert("RGB"))
    saved: list[tuple[object, int]] = []
    try:
        for obj in candidate_objs:
            tr = int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))
            saved.append((obj, tr))
            if tr in (0, 1, 2):
                pdfium_c.FPDFTextObj_SetTextRenderMode(obj, int(pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE))
            elif tr in (4, 5, 6):
                pdfium_c.FPDFTextObj_SetTextRenderMode(obj, int(pdfium_c.FPDF_TEXTRENDERMODE_CLIP))
        after = np.asarray(page.render(scale=probe_scale).to_pil().convert("RGB"))
    finally:
        for obj, tr in saved:
            pdfium_c.FPDFTextObj_SetTextRenderMode(obj, tr)
    return np.any(before != after, axis=-1)


def _split_glyph_spans(
    glyph_rects: Sequence[tuple[float, float, float, float]],
    *,
    gap_factor: float = 1.5,
    max_gap: float | None = None,
) -> list[tuple[float, float, float, float]]:
    """Merge adjacent glyph boxes into tight spans, splitting across large empty gaps."""
    spans: list[tuple[float, float, float, float]] = []
    cur: tuple[float, float, float, float] | None = None
    prev: tuple[float, float, float, float] | None = None
    for rect in glyph_rects:
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        if cur is None or prev is None:
            cur = rect
            prev = rect
            continue
        dx = max(0.0, max(prev[0], rect[0]) - min(prev[2], rect[2]))
        dy = max(0.0, max(prev[1], rect[1]) - min(prev[3], rect[3]))
        unit = max(prev[3] - prev[1], rect[3] - rect[1], prev[2] - prev[0], rect[2] - rect[0], 1.0)
        limit = gap_factor * unit if max_gap is None else min(gap_factor * unit, max_gap)
        if dx > limit or dy > limit:
            spans.append(cur)
            cur = rect
        else:
            cur = (
                min(cur[0], rect[0]),
                min(cur[1], rect[1]),
                max(cur[2], rect[2]),
                max(cur[3], rect[3]),
            )
        prev = rect
    if cur is not None:
        spans.append(cur)
    return spans


def _suppression_glyph_boxes(
    glyph_rects: Sequence[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Group occupied glyph boxes into tight intra-word suppression boxes that never span blank gaps."""
    return _split_glyph_spans(glyph_rects, gap_factor=0.25, max_gap=8.0)


def _group_glyph_spans(
    glyphs: Sequence[_GlyphItem],
    *,
    gap_factor: float = 1.5,
) -> list[list[_GlyphItem]]:
    """Partition ``(char, rect, char_index)`` glyphs into spatially contiguous spans."""
    groups: list[list[_GlyphItem]] = []
    cur: list[_GlyphItem] = []
    prev_rect: tuple[float, float, float, float] | None = None
    for ch, rect, ci in glyphs:
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        if not cur or prev_rect is None:
            cur = [(ch, rect, ci)]
            prev_rect = rect
            continue
        dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
        dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
        unit = max(prev_rect[3] - prev_rect[1], rect[3] - rect[1], prev_rect[2] - prev_rect[0], rect[2] - rect[0], 1.0)
        if dx > gap_factor * unit or dy > gap_factor * unit:
            groups.append(cur)
            cur = [(ch, rect, ci)]
        else:
            cur.append((ch, rect, ci))
        prev_rect = rect
    if cur:
        groups.append(cur)
    return groups


def _text_obj_painted_rgb(obj) -> np.ndarray | None:
    """Return the painted RGB color of ``obj`` as an int16 array, or None if unavailable."""
    mode = int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))
    r, g, b, a = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    if mode in (int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE), int(pdfium_c.FPDF_TEXTRENDERMODE_STROKE_CLIP)):
        ok = bool(
            pdfium_c.FPDFPageObj_GetStrokeColor(obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a))
        )
    else:
        ok = bool(
            pdfium_c.FPDFPageObj_GetFillColor(obj, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a))
        )
    if not ok or a.value == 0:
        return None
    return np.array([r.value, g.value, b.value], dtype=np.int16)


def _glyph_on_matching_solid_backdrop(
    before: np.ndarray,
    dev_box: tuple[int, int, int, int],
    text_rgb: np.ndarray | None,
) -> bool:
    """Return True when ``dev_box`` lies on a uniform solid backdrop matching ``text_rgb``."""
    dx0, dy0, dx1, dy1 = dev_box
    if dx1 <= dx0 or dy1 <= dy0:
        return False
    patch = before[dy0:dy1, dx0:dx1]
    if patch.size == 0:
        return False
    if text_rgb is not None:
        return float(np.mean(np.all(np.abs(patch.astype(np.int16) - text_rgb) <= 6, axis=-1))) >= 0.9
    spread = patch.max(axis=(0, 1)).astype(np.int16) - patch.min(axis=(0, 1)).astype(np.int16)
    return int(spread.max()) <= 4


def _filter_opaque_backdrop_span(
    span_items: Sequence[_GlyphItem],
    flags: Sequence[bool],
    tp,
    *,
    solid_match_flags: Sequence[bool] | None = None,
) -> tuple[list[list[_GlyphItem]], bool]:
    """Filter non-contributing tokens (and adjacent hidden tails) out of an opaque-backdrop span."""
    n = len(span_items)
    if n == 0 or not any(flags):
        return [], False
    if all(flags):
        return [list(span_items)], True

    tokens: list[list[int]] = [[0]]
    for idx in range(1, n):
        _, prev_rect, prev_ci = span_items[idx - 1]
        _, rect, ci = span_items[idx]
        dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
        dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
        unit = max(
            prev_rect[3] - prev_rect[1],
            rect[3] - rect[1],
            prev_rect[2] - prev_rect[0],
            rect[2] - rect[0],
            1.0,
        )
        has_ws = False
        if prev_ci >= 0 and ci >= 0 and 1 < abs(ci - prev_ci) <= 8:
            lo, hi = (prev_ci, ci) if prev_ci < ci else (ci, prev_ci)
            for k in range(lo + 1, hi):
                uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                if uc != 0 and chr(uc).isspace():
                    has_ws = True
                    break
        if has_ws or dx > 0.25 * unit or dy > 0.5 * unit:
            tokens.append([idx])
        else:
            tokens[-1].append(idx)

    # First identify tokens that have zero changed pixels.
    tok_has_vis = [any(flags[i] for i in tok) for tok in tokens]
    kept_per_tok: list[list[int]] = [list(tok) if vis else [] for tok, vis in zip(tokens, tok_has_vis)]

    # Preserve an isolated 1-glyph smudge sandwiched strictly between two visible glyphs in adjacent tokens.
    for t_idx, tok in enumerate(tokens):
        if (
            not kept_per_tok[t_idx]
            and len(tok) == 1
            and 0 < t_idx < len(tokens) - 1
            and kept_per_tok[t_idx - 1]
            and kept_per_tok[t_idx + 1]
            and flags[kept_per_tok[t_idx - 1][-1]]
            and flags[kept_per_tok[t_idx + 1][0]]
        ):
            kept_per_tok[t_idx] = list(tok)

    # When a contributing token sits directly next to a dropped non-contributing token, trim any
    # non-contributing boundary glyphs on the side facing the dropped hidden run.
    for t_idx, tok_k in enumerate(kept_per_tok):
        if not tok_k:
            continue
        start, end = 0, len(tok_k)
        if t_idx > 0 and not kept_per_tok[t_idx - 1]:
            while start < end and not flags[tok_k[start]]:
                start += 1
        if t_idx + 1 < len(kept_per_tok) and not kept_per_tok[t_idx + 1]:
            while end > start and not flags[tok_k[end - 1]]:
                end -= 1
        if solid_match_flags is not None:
            while start < end and not flags[tok_k[start]] and solid_match_flags[tok_k[start]]:
                start += 1
            while end > start and not flags[tok_k[end - 1]] and solid_match_flags[tok_k[end - 1]]:
                end -= 1
        kept_per_tok[t_idx] = tok_k[start:end]

    # Also drop any contiguous run of >= 6 non-contributing glyphs within a single surviving token,
    # or any contiguous interior run of >= 3 non-contributing glyphs lying on a uniform painted-color-matching
    # solid backdrop (e.g. 'VOL2024X' or 'THEOLDX' crossing a solid bar), while preserving isolated 1–2 glyph
    # smudges and short textured-scan obscurations.
    min_hidden_run = 6
    min_solid_interior_run = 3
    for t_idx, tok_k in enumerate(kept_per_tok):
        if not tok_k:
            continue
        filtered: list[int] = []
        pos = 0
        m = len(tok_k)
        while pos < m:
            if flags[tok_k[pos]]:
                filtered.append(tok_k[pos])
                pos += 1
            else:
                run_end = pos + 1
                while run_end < m and not flags[tok_k[run_end]]:
                    run_end += 1
                if run_end - pos < min_hidden_run:
                    if solid_match_flags is None:
                        filtered.extend(tok_k[pos:run_end])
                    else:
                        sub_pos = pos
                        while sub_pos < run_end:
                            if not solid_match_flags[tok_k[sub_pos]]:
                                filtered.append(tok_k[sub_pos])
                                sub_pos += 1
                            else:
                                sub_end = sub_pos + 1
                                while sub_end < run_end and solid_match_flags[tok_k[sub_end]]:
                                    sub_end += 1
                                if sub_end - sub_pos < min_solid_interior_run:
                                    filtered.extend(tok_k[sub_pos:sub_end])
                                sub_pos = sub_end
                pos = run_end
        kept_per_tok[t_idx] = filtered

    kept_set = {i for tok_k in kept_per_tok for i in tok_k}
    if not kept_set:
        return [], False
    if len(kept_set) == n:
        return [list(span_items)], True
    subspans: list[list[_GlyphItem]] = []
    cur: list[_GlyphItem] = []
    for idx, item in enumerate(span_items):
        if idx in kept_set:
            cur.append(item)
        elif cur:
            subspans.append(cur)
            cur = []
    if cur:
        subspans.append(cur)
    return subspans, False


def _split_glyph_spans_with_glyphs(
    glyphs: Sequence[_GlyphItem],
    tp,
    *,
    full_raw_text: str | None = None,
    gap_factor: float = 1.5,
    scale_xy: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[tuple[float, float, float, float], str, int, int, tuple[_GlyphItem, ...]]]:
    """Group ``(char, rect, char_index)`` glyphs into ``(rect, logical_text, ci_min, ci_max, items)`` spans."""
    spans: list[tuple[tuple[float, float, float, float], list[str], int, int, list[_GlyphItem]]] = []
    cur_rect: tuple[float, float, float, float] | None = None
    cur_chars: list[str] = []
    cur_items: list[_GlyphItem] = []
    cur_ci_min = -1
    cur_ci_max = -1
    prev_rect: tuple[float, float, float, float] | None = None
    prev_ci = -1
    scale_x, scale_y = scale_xy
    for ch, rect, ci in glyphs:
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        item: _GlyphItem = (ch, rect, ci)
        if cur_rect is None or prev_rect is None:
            cur_rect = rect
            cur_chars = [ch]
            cur_items = [item]
            cur_ci_min = ci
            cur_ci_max = ci
            prev_rect = rect
            prev_ci = ci
            continue
        dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
        dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
        unit = max(prev_rect[3] - prev_rect[1], rect[3] - rect[1], prev_rect[2] - prev_rect[0], rect[2] - rect[0], 1.0)
        unit_x = max(unit, scale_x)
        unit_y = max(unit, scale_y)
        has_ws = False
        consecutive = prev_ci >= 0 and ci == prev_ci + 1
        all_real_ws = False
        if prev_ci >= 0 and ci > prev_ci + 1:
            all_real_ws = (ci - prev_ci) <= 4
            for k in range(prev_ci + 1, min(ci, prev_ci + 8)):
                uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                if uc != 0 and chr(uc).isspace():
                    has_ws = True
                    if pdfium_c.FPDFText_IsGenerated(tp, k):
                        all_real_ws = False
                elif uc != 0:
                    all_real_ws = False
                    break
            if not has_ws:
                all_real_ws = False
        aligned_axis = min(dx, dy) <= 0.5 * min(unit_x, unit_y)
        run_factor = max(gap_factor, 3.0) if (aligned_axis and (consecutive or all_real_ws)) else gap_factor
        if dx > run_factor * unit_x or dy > run_factor * unit_y:
            spans.append((cur_rect, cur_chars, cur_ci_min, cur_ci_max, cur_items))
            cur_rect = rect
            cur_chars = [ch]
            cur_items = [item]
            cur_ci_min = ci
            cur_ci_max = ci
        else:
            if has_ws or (not consecutive and dx > 0.25 * unit_x):
                cur_chars.append(" ")
            cur_chars.append(ch)
            cur_items.append(item)
            cur_ci_min = min(cur_ci_min, ci)
            cur_ci_max = max(cur_ci_max, ci)
            cur_rect = (
                min(cur_rect[0], rect[0]),
                min(cur_rect[1], rect[1]),
                max(cur_rect[2], rect[2]),
                max(cur_rect[3], rect[3]),
            )
        prev_rect = rect
        prev_ci = ci
    if cur_rect is not None and cur_chars:
        spans.append((cur_rect, cur_chars, cur_ci_min, cur_ci_max, cur_items))
    if len(spans) == 1 and full_raw_text is not None:
        normalized = " ".join(full_raw_text.split())
        if normalized:
            return [(spans[0][0], normalized, spans[0][2], spans[0][3], tuple(spans[0][4]))]
    return [
        (rect, text, ci_min, ci_max, tuple(items))
        for rect, chars, ci_min, ci_max, items in spans
        if (text := "".join(chars).strip())
    ]


def _split_glyph_spans_with_ranges(
    glyphs: Sequence[_GlyphItem],
    tp,
    *,
    full_raw_text: str | None = None,
    gap_factor: float = 1.5,
) -> list[tuple[tuple[float, float, float, float], str, int, int]]:
    """Group ``(char, rect, char_index)`` glyphs into tight ``(rect, logical_text, ci_min, ci_max)`` spans."""
    return [
        (rect, text, ci_min, ci_max)
        for rect, text, ci_min, ci_max, _ in _split_glyph_spans_with_glyphs(
            glyphs, tp, full_raw_text=full_raw_text, gap_factor=gap_factor
        )
    ]


def _split_glyph_spans_with_text(
    glyphs: Sequence[_GlyphItem],
    tp,
    *,
    full_raw_text: str | None = None,
    gap_factor: float = 1.5,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Group ``(char, rect, char_index)`` glyphs into tight ``(rect, logical_text)`` spans."""
    return [
        (rect, text)
        for rect, text, _, _ in _split_glyph_spans_with_ranges(
            glyphs, tp, full_raw_text=full_raw_text, gap_factor=gap_factor
        )
    ]


class _RectSpatialIndex:
    """Fast 2D spatial index partitioning page rectangles into fine cells, 1D strips, and coarse cells."""

    __slots__ = (
        "_px0",
        "_py0",
        "_inv_cw",
        "_inv_ch",
        "_grid_n",
        "_coarse_n",
        "_cells",
        "_v_strips",
        "_h_strips",
        "_coarse",
    )

    def __init__(self, bbox: tuple[float, float, float, float], *, grid_n: int = 32, coarse_n: int = 8) -> None:
        bx0, by0, bx1, by1 = bbox
        px0, px1 = min(bx0, bx1), max(bx0, bx1)
        py0, py1 = min(by0, by1), max(by0, by1)
        self._px0 = px0
        self._py0 = py0
        self._grid_n = grid_n
        self._coarse_n = coarse_n
        self._inv_cw = grid_n / max(1e-3, px1 - px0)
        self._inv_ch = grid_n / max(1e-3, py1 - py0)
        self._cells: dict[tuple[int, int], list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._v_strips: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._h_strips: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._coarse: dict[tuple[int, int], list[tuple[int, tuple[float, float, float, float]]]] = {}

    def _span(self, rect: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        n = self._grid_n - 1
        gx0 = max(0, min(n, int((rect[0] - self._px0) * self._inv_cw)))
        gx1 = max(0, min(n, int((rect[2] - self._px0) * self._inv_cw)))
        gy0 = max(0, min(n, int((rect[1] - self._py0) * self._inv_ch)))
        gy1 = max(0, min(n, int((rect[3] - self._py0) * self._inv_ch)))
        return gx0, gx1, gy0, gy1

    def add(self, rect: tuple[float, float, float, float], tag: int = -1) -> None:
        gx0, gx1, gy0, gy1 = self._span(rect)
        nx = gx1 - gx0 + 1
        ny = gy1 - gy0 + 1
        item = (tag, rect)
        if nx * ny <= 16:
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self._cells.setdefault((gx, gy), []).append(item)
        elif nx <= 4:
            for gx in range(gx0, gx1 + 1):
                self._v_strips.setdefault(gx, []).append(item)
        elif ny <= 4:
            for gy in range(gy0, gy1 + 1):
                self._h_strips.setdefault(gy, []).append(item)
        else:
            step = max(1, self._grid_n // self._coarse_n)
            for cx in range(gx0 // step, gx1 // step + 1):
                for cy in range(gy0 // step, gy1 // step + 1):
                    self._coarse.setdefault((cx, cy), []).append(item)

    def has_overlap(self, rect: tuple[float, float, float, float], *, exclude_tag: int | None = None) -> bool:
        if not (self._cells or self._v_strips or self._h_strips or self._coarse):
            return False
        gx0, gx1, gy0, gy1 = self._span(rect)
        if self._coarse:
            step = max(1, self._grid_n // self._coarse_n)
            for cx in range(gx0 // step, gx1 // step + 1):
                for cy in range(gy0 // step, gy1 // step + 1):
                    bucket = self._coarse.get((cx, cy))
                    if bucket and any(
                        tag != exclude_tag and not _is_empty_rect(_intersect_rects(rect, cr)) for tag, cr in bucket
                    ):
                        return True
        if self._v_strips:
            for gx in range(gx0, gx1 + 1):
                bucket = self._v_strips.get(gx)
                if bucket and any(
                    tag != exclude_tag and not _is_empty_rect(_intersect_rects(rect, cr)) for tag, cr in bucket
                ):
                    return True
        if self._h_strips:
            for gy in range(gy0, gy1 + 1):
                bucket = self._h_strips.get(gy)
                if bucket and any(
                    tag != exclude_tag and not _is_empty_rect(_intersect_rects(rect, cr)) for tag, cr in bucket
                ):
                    return True
        if self._cells:
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bucket = self._cells.get((gx, gy))
                    if bucket and any(
                        tag != exclude_tag and not _is_empty_rect(_intersect_rects(rect, cr)) for tag, cr in bucket
                    ):
                        return True
        return False

    def query(self, rect: tuple[float, float, float, float]) -> list[int]:
        """Return sorted unique tags of indexed rectangles intersecting ``rect``."""
        if not (self._cells or self._v_strips or self._h_strips or self._coarse):
            return []
        gx0, gx1, gy0, gy1 = self._span(rect)
        hits: set[int] = set()
        if self._coarse:
            step = max(1, self._grid_n // self._coarse_n)
            for cx in range(gx0 // step, gx1 // step + 1):
                for cy in range(gy0 // step, gy1 // step + 1):
                    for tag, cr in self._coarse.get((cx, cy), ()):
                        if tag not in hits and not _is_empty_rect(_intersect_rects(rect, cr)):
                            hits.add(tag)
        if self._v_strips:
            for gx in range(gx0, gx1 + 1):
                for tag, cr in self._v_strips.get(gx, ()):
                    if tag not in hits and not _is_empty_rect(_intersect_rects(rect, cr)):
                        hits.add(tag)
        if self._h_strips:
            for gy in range(gy0, gy1 + 1):
                for tag, cr in self._h_strips.get(gy, ()):
                    if tag not in hits and not _is_empty_rect(_intersect_rects(rect, cr)):
                        hits.add(tag)
        if self._cells:
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for tag, cr in self._cells.get((gx, gy), ()):
                        if tag not in hits and not _is_empty_rect(_intersect_rects(rect, cr)):
                            hits.add(tag)
        return sorted(hits)


def _analyze_visible_text_full(
    page: pdfium.PdfPage,
    *,
    need_boxes: bool = True,
    need_runs: bool = False,
) -> tuple[
    int,
    list[tuple[float, float, float, float]],
    bool,
    list[
        tuple[
            tuple[float, float, float, float],
            str,
            tuple[float, float, float, float],
            int,
            int,
            float,
            tuple[_GlyphItem, ...],
        ]
    ],
]:
    """Return ``(visible_nonws_chars, visible_text_boxes, has_unstripped_nonclip_invisible, visible_runs)``."""
    tp = page.get_textpage()
    if tp.count_chars() == 0:
        return 0, [], False, []
    text_type = int(pdfium_c.FPDF_PAGEOBJ_TEXT)
    cover_types = frozenset(
        {
            int(pdfium_c.FPDF_PAGEOBJ_IMAGE),
            int(pdfium_c.FPDF_PAGEOBJ_PATH),
            int(pdfium_c.FPDF_PAGEOBJ_SHADING),
        }
    )
    entries = list(
        _iter_page_objects_entries(
            page,
            cover_types | {text_type},
            max_depth=8,
            include_clipped_out_types=frozenset({text_type}),
        )
    )
    # Mark text objects overlapped by any earlier (backdrop) or later (occluding) non-text artwork in paint order
    # using 2D spatial indices so foreground color alone never assumes visibility over a painted background.
    page_bbox = page.get_bbox()
    backdrop_indices: set[int] = set()
    backdrop_index = _RectSpatialIndex(page_bbox)
    for idx, (otype, _, rect, _, _, _) in enumerate(entries):
        if rect is None or _is_empty_rect(rect):
            continue
        if otype in cover_types:
            backdrop_index.add(rect, idx)
        elif backdrop_index.has_overlap(rect):
            backdrop_indices.add(idx)

    covered_indices: set[int] = set()
    cover_index = _RectSpatialIndex(page_bbox)
    for idx in range(len(entries) - 1, -1, -1):
        otype, _, rect, _, _, _ = entries[idx]
        if rect is None or _is_empty_rect(rect):
            continue
        if otype in cover_types:
            cover_index.add(rect, idx)
        elif cover_index.has_overlap(rect):
            covered_indices.add(idx)

    count = 0
    boxes: list[tuple[float, float, float, float]] = []
    indexed_runs: list[
        tuple[
            int,
            int,
            tuple[float, float, float, float],
            str,
            tuple[float, float, float, float],
            int,
            int,
            float,
            tuple[_GlyphItem, ...],
        ]
    ] = []
    has_unstripped_nonclip = False
    ambiguous: list[
        tuple[
            int, object, tuple[float, float, float, float], bool, bool, tuple[float, float, float, float, float, float]
        ]
    ] = []
    direct_objs: list[
        tuple[int, object, tuple[float, float, float, float], str, str, tuple[float, float, float, float, float, float]]
    ] = []
    for idx, (otype, obj, rect, in_zero_alpha_form, has_clip, parent_m) in enumerate(entries):
        if otype != text_type:
            continue
        tr = int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj))
        is_nonclip = tr in (0, 1, 2, 3)
        if rect is None or not _is_text_obj_visible(obj):
            if is_nonclip and _text_obj_nonws_count(obj, tp) > 0:
                has_unstripped_nonclip = True
            continue
        needs_color_check = _text_needs_render_check(obj)
        occluded_or_clipped = in_zero_alpha_form or has_clip or idx in covered_indices
        if occluded_or_clipped or needs_color_check or idx in backdrop_indices:
            opaque_backdrop_only = (idx in backdrop_indices) and not (occluded_or_clipped or needs_color_check)
            ambiguous.append((idx, obj, rect, is_nonclip, opaque_backdrop_only, parent_m))
            continue
        raw_text = _text_obj_raw_text(obj, tp)
        obj_text = "".join(ch for ch in raw_text if not ch.isspace())
        if obj_text:
            count += len(obj_text)
            if (need_boxes or need_runs) and rect[2] > rect[0] and rect[3] > rect[1]:
                direct_objs.append((idx, obj, rect, obj_text, raw_text, parent_m))

    char_cache: (
        tuple[
            dict[int, list[_GlyphItem]] | None,
            list[_GlyphItem],
            str,
            _RectSpatialIndex | None,
        ]
        | None
    ) = None

    def _own_char_boxes(obj, obj_text: str, obj_rect: tuple[float, float, float, float]) -> Sequence[_GlyphItem]:
        nonlocal char_cache
        if char_cache is None:
            chars_by_obj, all_chars = _nonws_char_boxes(tp)
            if chars_by_obj is None:
                page_text = "".join(ch for ch, _, _ in all_chars)
                char_index = _RectSpatialIndex(page_bbox)
                for ci, (_, crect, _) in enumerate(all_chars):
                    if not _is_empty_rect(crect):
                        char_index.add(crect, ci)
                char_cache = (None, all_chars, page_text, char_index)
            else:
                char_cache = (chars_by_obj, all_chars, "", None)
        chars_by_obj, all_chars, page_text, char_index = char_cache
        if chars_by_obj is not None:
            ptr = _obj_ptr(obj)
            return chars_by_obj.get(ptr, ()) if ptr is not None else ()
        return _fallback_own_char_boxes(obj_text, obj_rect, all_chars, page_text=page_text, char_index=char_index)

    if (need_boxes or need_runs) and direct_objs:
        for entry_idx, obj, obj_rect, obj_text, raw_text, parent_m in direct_objs:
            own_chars = _own_char_boxes(obj, obj_text, obj_rect)
            clipped_items: list[_GlyphItem] = [
                (ch, hit, ci)
                for ch, cr, ci in own_chars
                if (hit := _intersect_rects(cr, obj_rect)) is not None and not _is_empty_rect(hit)
            ]
            if need_runs:
                basis = _text_obj_user_basis(obj, parent_m)
                font_size = _text_obj_effective_font_size(obj, parent_m)
                scale_xy = _text_obj_effective_scales(obj, parent_m)
                if clipped_items:
                    span_runs = _split_glyph_spans_with_glyphs(
                        clipped_items, tp, full_raw_text=raw_text, scale_xy=scale_xy
                    )
                else:
                    norm = " ".join(raw_text.split())
                    span_runs = [(obj_rect, norm, -1, -1, ())] if norm else []
                for sub_idx, (sr, st, ci_min, ci_max, s_glyphs) in enumerate(span_runs):
                    indexed_runs.append((entry_idx, sub_idx, sr, st, basis, ci_min, ci_max, font_size, s_glyphs))
                if need_boxes:
                    boxes.extend(
                        _suppression_glyph_boxes([r for _, r, _ in clipped_items]) if clipped_items else [obj_rect]
                    )
            else:
                spans = _suppression_glyph_boxes([r for _, r, _ in clipped_items]) if clipped_items else [obj_rect]
                boxes.extend(spans)

    if ambiguous:
        # Clipped paths (triangles, holes, disjoint rects, text clips, leading whitespace) and zero-alpha
        # forms (plain vs transparency groups) require per-object glyph verification against PDFium's renderer.
        w, h = page.get_size()
        probe_scale = min(2.0, 1600.0 / max(1.0, max(w, h)))
        before = np.asarray(page.render(scale=probe_scale).to_pil().convert("RGB"))
        batch_mask = _rendered_text_diff_mask(
            page, [obj for _, obj, _, _, _, _ in ambiguous], before=before, probe_scale=probe_scale
        )
        if not batch_mask.any():
            for _, obj, _, is_nonclip, _, _ in ambiguous:
                if is_nonclip and _text_obj_nonws_count(obj, tp) > 0:
                    has_unstripped_nonclip = True
        else:
            ih, iw = batch_mask.shape
            pad = 0.5 / max(probe_scale, 1e-6)
            padded_rects = [(r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad) for _, _, r, _, _, _ in ambiguous]
            ambiguous_index = _RectSpatialIndex(page_bbox)
            for other_idx, padded in enumerate(padded_rects):
                ambiguous_index.add(padded, other_idx)
            # Greedy graph coloring over overlapping ambiguous objects: each color class holds mutually
            # disjoint (padded) objects so one render pass isolates every member's pixel diff exactly.
            color_of: dict[int, int] = {}
            color_batches: list[list[int]] = []
            isolated_indices: list[int] = []
            for amb_idx, padded in enumerate(padded_rects):
                neighbors = [n for n in ambiguous_index.query(padded) if n != amb_idx]
                if not neighbors:
                    isolated_indices.append(amb_idx)
                    continue
                used = {color_of[n] for n in neighbors if n in color_of}
                c = 0
                while c in used:
                    c += 1
                color_of[amb_idx] = c
                if c == len(color_batches):
                    color_batches.append([])
                color_batches[c].append(amb_idx)

            amb_results: list[
                tuple[
                    int,
                    bool,
                    list[tuple[float, float, float, float]],
                    list[
                        tuple[
                            int,
                            int,
                            tuple[float, float, float, float],
                            str,
                            tuple[float, float, float, float],
                            int,
                            int,
                            float,
                            tuple[_GlyphItem, ...],
                        ]
                    ],
                ]
                | None
            ] = [None] * len(ambiguous)

            def _score_ambiguous(amb_idx: int, obj_mask: np.ndarray) -> None:
                entry_idx, obj, obj_rect, is_nonclip, opaque_backdrop_only, parent_m = ambiguous[amb_idx]
                raw_text = _text_obj_raw_text(obj, tp)
                obj_text = "".join(ch for ch in raw_text if not ch.isspace())
                raw_chars = len(obj_text)
                own_chars = _own_char_boxes(obj, obj_text, obj_rect)
                obj_visible = 0
                obj_boxes: list[tuple[float, float, float, float]] = []
                obj_runs: list[
                    tuple[
                        int,
                        int,
                        tuple[float, float, float, float],
                        str,
                        tuple[float, float, float, float],
                        int,
                        int,
                        float,
                        tuple[_GlyphItem, ...],
                    ]
                ] = []
                if own_chars and obj_mask.any():
                    all_clipped_items: list[_GlyphItem] = [
                        (ch, hit, ci)
                        for ch, char_rect, ci in own_chars
                        if (hit := _intersect_rects(char_rect, obj_rect)) is not None and not _is_empty_rect(hit)
                    ]
                    all_spans = _group_glyph_spans(all_clipped_items)
                    if opaque_backdrop_only:
                        contributing_spans: list[list[_GlyphItem]] = []
                        all_contributed = bool(all_spans)
                        text_rgb = _text_obj_painted_rgb(obj)
                        for span_items in all_spans:
                            dev_boxes = [_page_rect_to_device_box(page, iw, ih, hit) for _, hit, _ in span_items]
                            flags = [
                                dx1 > dx0 and dy1 > dy0 and bool(obj_mask[dy0:dy1, dx0:dx1].any())
                                for dx0, dy0, dx1, dy1 in dev_boxes
                            ]
                            solid_flags = [
                                (not vis) and _glyph_on_matching_solid_backdrop(before, dev_box, text_rgb)
                                for vis, dev_box in zip(flags, dev_boxes)
                            ]
                            kept_subspans, intact = _filter_opaque_backdrop_span(
                                span_items, flags, tp, solid_match_flags=solid_flags
                            )
                            if not intact:
                                all_contributed = False
                            contributing_spans.extend(kept_subspans)
                        if contributing_spans:
                            obj_visible = (
                                raw_chars
                                if all_contributed
                                else min(raw_chars, sum(len(s) for s in contributing_spans))
                            )
                            if need_runs:
                                basis = _text_obj_user_basis(obj, parent_m)
                                font_size = _text_obj_effective_font_size(obj, parent_m)
                                scale_xy = _text_obj_effective_scales(obj, parent_m)
                                sub_idx = 0
                                for span_items in contributing_spans:
                                    full_text = raw_text if (all_contributed and len(contributing_spans) == 1) else None
                                    for sr, st, ci_min, ci_max, s_glyphs in _split_glyph_spans_with_glyphs(
                                        span_items, tp, full_raw_text=full_text, scale_xy=scale_xy
                                    ):
                                        obj_runs.append(
                                            (entry_idx, sub_idx, sr, st, basis, ci_min, ci_max, font_size, s_glyphs)
                                        )
                                        sub_idx += 1
                                    if need_boxes:
                                        obj_boxes.extend(_suppression_glyph_boxes([r for _, r, _ in span_items]))
                            elif need_boxes:
                                for span_items in contributing_spans:
                                    obj_boxes.extend(_suppression_glyph_boxes([r for _, r, _ in span_items]))
                    else:
                        visible_items: list[_GlyphItem] = []
                        intact_spans: list[list[_GlyphItem]] = []
                        unclipped = sum(len(s) for s in all_spans) >= raw_chars
                        for span_items in all_spans:
                            span_vis: list[_GlyphItem] = []
                            for ch, hit, ci in span_items:
                                dx0, dy0, dx1, dy1 = _page_rect_to_device_box(page, iw, ih, hit)
                                if dx1 <= dx0 or dy1 <= dy0 or not obj_mask[dy0:dy1, dx0:dx1].any():
                                    continue
                                span_vis.append((ch, hit, ci))
                            if span_vis:
                                obj_visible += len(span_vis)
                                visible_items.extend(span_vis)
                                if unclipped and len(span_vis) == len(span_items):
                                    intact_spans.append(span_vis)
                        obj_visible = min(obj_visible, raw_chars)
                        if need_runs and intact_spans:
                            basis = _text_obj_user_basis(obj, parent_m)
                            font_size = _text_obj_effective_font_size(obj, parent_m)
                            scale_xy = _text_obj_effective_scales(obj, parent_m)
                            all_intact = len(intact_spans) == len(all_spans) and obj_visible == raw_chars
                            sub_idx = 0
                            for span_items in intact_spans:
                                full_text = raw_text if (all_intact and len(intact_spans) == 1) else None
                                for sr, st, ci_min, ci_max, s_glyphs in _split_glyph_spans_with_glyphs(
                                    span_items, tp, full_raw_text=full_text, scale_xy=scale_xy
                                ):
                                    obj_runs.append(
                                        (entry_idx, sub_idx, sr, st, basis, ci_min, ci_max, font_size, s_glyphs)
                                    )
                                    sub_idx += 1
                                if need_boxes:
                                    obj_boxes.extend(_suppression_glyph_boxes([r for _, r, _ in span_items]))
                        elif not need_runs and need_boxes and visible_items:
                            obj_boxes.extend(_suppression_glyph_boxes([r for _, r, _ in visible_items]))
                amb_results[amb_idx] = (obj_visible, is_nonclip and raw_chars > obj_visible, obj_boxes, obj_runs)

            for amb_idx in isolated_indices:
                _score_ambiguous(amb_idx, batch_mask)
            del batch_mask
            for batch in color_batches:
                color_mask = _rendered_text_diff_mask(
                    page, [ambiguous[i][1] for i in batch], before=before, probe_scale=probe_scale
                )
                for amb_idx in batch:
                    _score_ambiguous(amb_idx, color_mask)
                del color_mask

            for result in amb_results:
                if result is None:
                    continue
                obj_visible, unstripped, obj_boxes, obj_runs = result
                count += obj_visible
                if unstripped:
                    has_unstripped_nonclip = True
                if obj_boxes:
                    boxes.extend(obj_boxes)
                if obj_runs:
                    indexed_runs.extend(obj_runs)
    indexed_runs.sort(key=lambda item: (item[0], item[1]))
    runs = [
        (sr, st, basis, ci_min, ci_max, font_size, s_glyphs)
        for _, _, sr, st, basis, ci_min, ci_max, font_size, s_glyphs in indexed_runs
    ]
    return count, boxes, has_unstripped_nonclip, runs


def _analyze_visible_text(
    page: pdfium.PdfPage,
    *,
    need_boxes: bool = True,
) -> tuple[int, list[tuple[float, float, float, float]], bool]:
    """Return ``(visible_nonws_chars, visible_text_boxes, has_unstripped_nonclip_invisible)``."""
    count, boxes, has_unstripped, _ = _analyze_visible_text_full(page, need_boxes=need_boxes, need_runs=False)
    return count, boxes, has_unstripped


def _span_is_rtl_visual(
    page: pdfium.PdfPage,
    tp,
    ci_min: int,
    ci_max: int,
    dst_basis: tuple[float, float, float, float],
    page_height: float,
) -> bool:
    """Return True when logical char indices ``ci_min..ci_max`` advance opposite to ``dst_basis``."""
    if ci_min < 0 or ci_max <= ci_min:
        return False
    try:
        r0 = _page_rect_to_view_box(page, tp.get_charbox(ci_min))
        r1 = _page_rect_to_view_box(page, tp.get_charbox(ci_max))
    except Exception:
        return False
    dbx, dby, _, _ = dst_basis
    t0 = 0.5 * (r0[0] + r0[2]) * dbx + (page_height - 0.5 * (r0[1] + r0[3])) * dby
    t1 = 0.5 * (r1[0] + r1[2]) * dbx + (page_height - 0.5 * (r1[1] + r1[3])) * dby
    return t0 > t1 + 1e-3


def _is_punct_or_mark_text(text: str) -> bool:
    nonws = [ch for ch in text if not ch.isspace()]
    return bool(nonws) and all(unicodedata.category(ch)[0] in ("P", "S", "M") for ch in nonws)


def _has_rtl_or_indic(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in ("R", "AL", "AN") for ch in text)


def _span_separator(prev, cur, tp, unit: float) -> str:
    gap_t = cur[6] - prev[7]
    p_min, p_max = prev[4], prev[5]
    c_min, c_max = cur[4], cur[5]
    if p_min >= 0 and c_min >= 0:
        lo, hi = (p_max, c_min) if p_max < c_min else ((c_max, p_min) if c_max < p_min else (-1, -1))
        if lo >= 0 and hi - lo <= 8:
            if hi > lo + 1:
                for k in range(lo + 1, hi):
                    uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                    if uc != 0 and chr(uc).isspace():
                        return " "
            return ""
        return " " if gap_t > 0.35 * unit else ""
    return " " if gap_t > 0.35 * unit else ""


_PDFIUM_NUM_BIDI_CLASSES = frozenset(("EN", "AN", "ES", "CS", "ET"))
_PDFIUM_MIRROR_TABLE = str.maketrans("()[]{}<>«»‹›﴿﴾", ")(][}{><»«›‹﴾﴿")


def _bidi_tokens(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into PDFium ``CFX_BidiString`` directional tokens."""
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        bc = unicodedata.bidirectional(text[i])
        if bc in _PDFIUM_NUM_BIDI_CLASSES:
            j = i
            has_digit = False
            while j < n and unicodedata.bidirectional(text[j]) in _PDFIUM_NUM_BIDI_CLASSES:
                if unicodedata.bidirectional(text[j]) in ("EN", "AN"):
                    has_digit = True
                j += 1
            if has_digit:
                tokens.append(("N", text[i:j]))
                i = j
                continue
        if bc == "L":
            j = i + 1
            while j < n and unicodedata.bidirectional(text[j]) in ("L", "NSM"):
                j += 1
            tokens.append(("L", text[i:j]))
            i = j
        elif bc in ("R", "AL"):
            j = i + 1
            while j < n and unicodedata.bidirectional(text[j]) in ("R", "AL", "NSM"):
                j += 1
            tokens.append(("R", text[i:j]))
            i = j
        else:
            tokens.append(("O", text[i]))
            i += 1
    return tokens


def _unmirror_visual_rtl_chars(text: str, *, next_kind: str | None = None) -> str:
    """Undo PDFium's RTL-line neutral mirroring for visual left-to-right text."""
    tokens = _bidi_tokens(text)
    out: list[str] = [""] * len(tokens)
    following = next_kind
    for idx in range(len(tokens) - 1, -1, -1):
        kind, tok = tokens[idx]
        if kind == "O":
            out[idx] = tok if following == "L" else tok.translate(_PDFIUM_MIRROR_TABLE)
        else:
            out[idx] = tok
            following = kind
    return "".join(out)


def _encode_rtl_for_pdfium_with_slots(
    logical: str,
    slots: Sequence[_GlyphSlot] | None,
    *,
    overall_rtl: bool | None = None,
    seg_h: float = 12.0,
) -> tuple[str, tuple[_GlyphSlot, ...] | None]:
    """Invert PDFium's ``CFX_BidiString`` reversal while keeping per-glyph baseline slots aligned."""
    use_slots = slots is not None and len(slots) == len(logical) and len(slots) >= 2
    if not any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in logical):
        return logical, (tuple(slots) if use_slots and slots is not None else None)
    tokens = _bidi_tokens(logical)
    if overall_rtl is None:
        r_count = sum(1 for kind, _ in tokens if kind == "R")
        l_count = sum(1 for kind, _ in tokens if kind == "L")
        # PDFium 5.x picks overall RTL strictly when r_count > l_count; PDFium 4.x picks RTL when r_count >= l_count.
        is_rtl = (r_count > l_count) if hasattr(pdfium_c, "FPDFText_GetTextObject") else (r_count >= l_count)
    else:
        is_rtl = overall_rtl

    tok_slices: list[tuple[str, str, list[_GlyphSlot]]] = []
    pos = 0
    for kind, tok in tokens:
        sl = list(slots[pos : pos + len(tok)]) if (use_slots and slots is not None) else []
        tok_slices.append((kind, tok, sl))
        pos += len(tok)

    out_text: list[str]
    out_slots: list[_GlyphSlot] = []
    if is_rtl:
        vis_slices = list(reversed(tok_slices))
        out_text = [""] * len(vis_slices)
        out_slot_groups: list[list[_GlyphSlot]] = [[] for _ in vis_slices]
        following: str | None = None
        for idx in range(len(vis_slices) - 1, -1, -1):
            kind, tok, sl = vis_slices[idx]
            if kind == "R":
                out_text[idx] = tok[::-1]
                if use_slots:
                    out_slot_groups[idx] = list(reversed(sl))
                following = "R"
            elif kind == "O":
                if following == "L":
                    out_text[idx] = tok
                    if use_slots:
                        out_slot_groups[idx] = sl
                else:
                    out_text[idx] = tok.translate(_PDFIUM_MIRROR_TABLE)
                    if use_slots:
                        out_slot_groups[idx] = [
                            (ch.translate(_PDFIUM_MIRROR_TABLE), gt0, gt1, gs0, gs1) for ch, gt0, gt1, gs0, gs1 in sl
                        ]
            else:
                out_text[idx] = tok
                if use_slots:
                    out_slot_groups[idx] = sl
                following = kind
        if use_slots:
            for grp_sl in out_slot_groups:
                out_slots.extend(grp_sl)
    else:
        out_text = []
        for kind, tok, sl in tok_slices:
            if kind == "R":
                out_text.append(tok[::-1])
                if use_slots:
                    out_slots.extend(reversed(sl))
            else:
                out_text.append(tok)
                if use_slots:
                    out_slots.extend(sl)

    if use_slots:
        resolved_slots: list[_GlyphSlot] = []
        for idx, (ch, gt0, gt1, gs0, gs1) in enumerate(out_slots):
            if ch.isspace():
                if (
                    0 < idx < len(out_slots) - 1
                    and not out_slots[idx - 1][0].isspace()
                    and not out_slots[idx + 1][0].isspace()
                    and out_slots[idx + 1][1] > out_slots[idx - 1][2] + 0.1
                    and out_slots[idx + 1][1] - out_slots[idx - 1][2] <= 2.5 * max(seg_h, 1.0)
                ):
                    resolved_slots.append((" ", out_slots[idx - 1][2], out_slots[idx + 1][1], math.nan, math.nan))
                else:
                    resolved_slots.append((" ", math.nan, math.nan, math.nan, math.nan))
            else:
                resolved_slots.append((ch, gt0, gt1, gs0, gs1))
        return "".join(out_text), tuple(resolved_slots)
    return "".join(out_text), None


def _encode_rtl_for_pdfium(logical: str, *, overall_rtl: bool | None = None) -> str:
    """Invert PDFium's ``CFX_BidiString`` segment reversal so a single ``Tj`` re-extracts ``logical`` identically."""
    return _encode_rtl_for_pdfium_with_slots(logical, None, overall_rtl=overall_rtl)[0]


def _reconstruct_segment_logical_with_slots(
    page: pdfium.PdfPage,
    seg_entries: Sequence[tuple],
    tp,
    basis: tuple[float, float, float, float],
    page_height: float,
    unit: float,
) -> tuple[str, tuple[_GlyphSlot, ...] | None] | None:
    """Reconstruct a merged segment's logical text and exact per-glyph baseline intervals from its own glyphs."""
    glyph_by_ci: dict[int, tuple[str, tuple[float, float, float, float]]] = {}
    for entry in seg_entries:
        glyphs: tuple[_GlyphItem, ...] = entry[12]
        if not glyphs:
            return None
        for ch, rect, ci in glyphs:
            if ci < 0:
                return None
            glyph_by_ci[ci] = (ch, rect)
    if not glyph_by_ci:
        return None
    dbx, dby, dux, duy = basis
    perp_sign = 1.0 if (-dby * dux + dbx * duy) >= 0.0 else -1.0
    pux, puy = -dby * perp_sign, dbx * perp_sign
    ordered_cis = sorted(glyph_by_ci)
    chars: list[str] = []
    raw_slots: list[_GlyphSlot] = []
    slots_ok = True
    prev_ci = -1
    prev_rect: tuple[float, float, float, float] | None = None
    for ci in ordered_cis:
        ch, rect = glyph_by_ci[ci]
        if prev_ci >= 0 and prev_rect is not None:
            gap_ci = ci - prev_ci
            if gap_ci > 1:
                need_space = False
                if gap_ci <= 8:
                    all_ws = True
                    any_ws = False
                    for k in range(prev_ci + 1, ci):
                        uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                        if uc != 0 and chr(uc).isspace():
                            any_ws = True
                        elif uc != 0:
                            all_ws = False
                            break
                    if all_ws and any_ws:
                        need_space = True
                    elif not all_ws:
                        dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
                        dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
                        need_space = max(dx, dy) > 0.35 * unit
                else:
                    dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
                    dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
                    need_space = max(dx, dy) > 0.35 * unit
                if need_space:
                    chars.append(" ")
                    if slots_ok:
                        raw_slots.append((" ", math.nan, math.nan, math.nan, math.nan))
        chars.append(ch)
        if slots_ok:
            gvb = _page_rect_to_view_box(page, rect)
            if gvb[2] <= gvb[0] or gvb[3] <= gvb[1]:
                slots_ok = False
            else:
                corners = (
                    (gvb[0], page_height - gvb[1]),
                    (gvb[2], page_height - gvb[1]),
                    (gvb[2], page_height - gvb[3]),
                    (gvb[0], page_height - gvb[3]),
                )
                ts = [px * dbx + py * dby for px, py in corners]
                ss = [px * pux + py * puy for px, py in corners]
                raw_slots.append((ch, min(ts), max(ts), min(ss), max(ss)))
        prev_ci = ci
        prev_rect = rect
    text = "".join(chars)
    if slots_ok and len(raw_slots) == len(text) and len(raw_slots) >= 2:
        # Subdivide multi-character ToUnicode expansions (e.g. '…' -> '...') that share identical charboxes
        # so PDFium's duplicate-glyph filter does not collapse repeated characters placed at the exact same x.
        i = 0
        while i < len(raw_slots):
            ch_i, a_i, b_i, s0_i, s1_i = raw_slots[i]
            if ch_i.isspace() or math.isnan(a_i):
                i += 1
                continue
            j = i + 1
            while (
                j < len(raw_slots)
                and not raw_slots[j][0].isspace()
                and not math.isnan(raw_slots[j][1])
                and abs(raw_slots[j][1] - a_i) < 1e-3
                and abs(raw_slots[j][2] - b_i) < 1e-3
            ):
                j += 1
            count = j - i
            if count >= 2:
                span = max(b_i - a_i, 0.5 * count)
                step = span / count
                for offset in range(count):
                    c_k = raw_slots[i + offset][0]
                    raw_slots[i + offset] = (c_k, a_i + offset * step, a_i + (offset + 1) * step, s0_i, s1_i)
            i = j
        return text, tuple(raw_slots)
    return text, None


def _reconstruct_segment_logical(
    seg_entries: Sequence[tuple],
    tp,
    unit: float,
) -> str | None:
    """Reconstruct a merged segment's logical text strictly from its own visible ``(ch, rect, ci)`` glyphs."""
    glyph_by_ci: dict[int, tuple[str, tuple[float, float, float, float]]] = {}
    for entry in seg_entries:
        glyphs: tuple[_GlyphItem, ...] = entry[12]
        if not glyphs:
            return None
        for ch, rect, ci in glyphs:
            if ci < 0:
                return None
            glyph_by_ci[ci] = (ch, rect)
    if not glyph_by_ci:
        return None
    ordered_cis = sorted(glyph_by_ci)
    chars: list[str] = []
    prev_ci = -1
    prev_rect: tuple[float, float, float, float] | None = None
    for ci in ordered_cis:
        ch, rect = glyph_by_ci[ci]
        if prev_ci >= 0 and prev_rect is not None:
            gap_ci = ci - prev_ci
            if gap_ci > 1:
                need_space = False
                if gap_ci <= 8:
                    all_ws = True
                    any_ws = False
                    for k in range(prev_ci + 1, ci):
                        uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                        if uc != 0 and chr(uc).isspace():
                            any_ws = True
                        elif uc != 0:
                            all_ws = False
                            break
                    if all_ws and any_ws:
                        need_space = True
                    elif not all_ws:
                        dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
                        dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
                        need_space = max(dx, dy) > 0.35 * unit
                else:
                    dx = max(0.0, max(prev_rect[0], rect[0]) - min(prev_rect[2], rect[2]))
                    dy = max(0.0, max(prev_rect[1], rect[1]) - min(prev_rect[3], rect[3]))
                    need_space = max(dx, dy) > 0.35 * unit
                if need_space:
                    chars.append(" ")
        chars.append(ch)
        prev_ci = ci
        prev_rect = rect
    return "".join(chars)


def _build_non_rtl_glyph_slots(
    page: pdfium.PdfPage,
    seg_entries: Sequence[tuple],
    merged_text: str,
    basis: tuple[float, float, float, float],
    page_height: float,
) -> tuple[_GlyphSlot, ...] | None:
    """Build per-glyph ``(char, t0, t1, s0, s1)`` boxes for an LTR oriented run, or None to use uniform spacing."""
    if len(merged_text) < 2:
        return None
    if any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in merged_text):
        return None
    if any(entry[10] for entry in seg_entries):
        return None
    raw_glyphs: list[_GlyphItem] = []
    for entry in seg_entries:
        glyphs: tuple[_GlyphItem, ...] = entry[12]
        if not glyphs:
            return None
        raw_glyphs.extend(glyphs)
    nonws_chars = [ch for ch in merged_text if not ch.isspace()]
    if len(raw_glyphs) != len(nonws_chars) or any(ch != g[0] for ch, g in zip(nonws_chars, raw_glyphs)):
        return None
    dbx, dby, dux, duy = basis
    perp_sign = 1.0 if (-dby * dux + dbx * duy) >= 0.0 else -1.0
    pux, puy = -dby * perp_sign, dbx * perp_sign
    nonws_slots: list[_GlyphSlot] = []
    prev_center: float | None = None
    for ch, rect, _ in raw_glyphs:
        gvb = _page_rect_to_view_box(page, rect)
        if gvb[2] <= gvb[0] or gvb[3] <= gvb[1]:
            return None
        corners = (
            (gvb[0], page_height - gvb[1]),
            (gvb[2], page_height - gvb[1]),
            (gvb[2], page_height - gvb[3]),
            (gvb[0], page_height - gvb[3]),
        )
        ts = [px * dbx + py * dby for px, py in corners]
        ss = [px * pux + py * puy for px, py in corners]
        gt0, gt1 = min(ts), max(ts)
        gs0, gs1 = min(ss), max(ss)
        center = 0.5 * (gt0 + gt1)
        if prev_center is not None and center < prev_center - 0.5:
            return None
        prev_center = center
        nonws_slots.append((ch, gt0, gt1, gs0, gs1))
    slots: list[_GlyphSlot] = []
    ni = 0
    for ch in merged_text:
        if ch.isspace():
            if slots and ni < len(nonws_slots):
                sp0, sp1 = slots[-1][2], nonws_slots[ni][1]
                if sp1 > sp0 + 0.1:
                    slots.append((" ", sp0, sp1, math.nan, math.nan))
                else:
                    mid = 0.5 * (sp0 + sp1)
                    slots.append((" ", mid, mid, math.nan, math.nan))
        else:
            slots.append(nonws_slots[ni])
            ni += 1
    return tuple(slots) if len(slots) >= 2 else None


def _reconstruct_non_rtl_visual_ltr(
    page: pdfium.PdfPage,
    seg_entries: Sequence[tuple],
    tp,
    basis: tuple[float, float, float, float],
    page_height: float,
) -> tuple[str, tuple[_GlyphSlot, ...] | None] | None:
    """Order an ``rtl_visual`` non-RTL segment's glyphs visually along ``basis`` and return ``(text, slots)``."""
    dbx, dby, dux, duy = basis
    perp_sign = 1.0 if (-dby * dux + dbx * duy) >= 0.0 else -1.0
    pux, puy = -dby * perp_sign, dbx * perp_sign
    groups: list[tuple[float, float, float, list[tuple[str, float, float, float, float, int]]]] = []
    for entry in seg_entries:
        glyphs: tuple[_GlyphItem, ...] = entry[12]
        if not glyphs:
            return None
        for ch, rect, ci in glyphs:
            gvb = _page_rect_to_view_box(page, rect)
            if gvb[2] <= gvb[0] or gvb[3] <= gvb[1]:
                return None
            corners = (
                (gvb[0], page_height - gvb[1]),
                (gvb[2], page_height - gvb[1]),
                (gvb[2], page_height - gvb[3]),
                (gvb[0], page_height - gvb[3]),
            )
            ts = [px * dbx + py * dby for px, py in corners]
            ss = [px * pux + py * puy for px, py in corners]
            gt0, gt1 = min(ts), max(ts)
            gs0, gs1 = min(ss), max(ss)
            if unicodedata.category(ch) == "Mn" and groups:
                groups[-1][3].append((ch, gt0, gt1, gs0, gs1, ci))
            else:
                groups.append((0.5 * (gt0 + gt1), gt0, gt1, [(ch, gt0, gt1, gs0, gs1, ci)]))
    if not groups:
        return None
    groups.sort(key=lambda g: (g[0], g[1], g[2]))
    ordered = [item for _, _, _, items in groups for item in items]
    seg_h = max(max(e[9] for e in seg_entries) - min(e[8] for e in seg_entries), 1.0)
    parts: list[str] = []
    slots: list[_GlyphSlot] = []
    prev_gt1: float | None = None
    prev_ci = -1
    for ch, gt0, gt1, gs0, gs1, ci in ordered:
        if prev_gt1 is not None:
            need_space = False
            if prev_ci >= 0 and ci >= 0:
                lo, hi = (prev_ci, ci) if prev_ci < ci else (ci, prev_ci)
                if hi > lo + 1:
                    if hi - lo <= 8:
                        all_ws = True
                        any_ws = False
                        for k in range(lo + 1, hi):
                            uc = int(pdfium_c.FPDFText_GetUnicode(tp, k))
                            if uc != 0 and chr(uc).isspace():
                                any_ws = True
                            elif uc != 0:
                                all_ws = False
                                break
                        if all_ws and any_ws:
                            need_space = True
                        elif not all_ws:
                            need_space = (gt0 - prev_gt1) > 0.35 * seg_h
                    else:
                        need_space = (gt0 - prev_gt1) > 0.35 * seg_h
            else:
                need_space = (gt0 - prev_gt1) > 0.35 * seg_h
            if need_space:
                parts.append(" ")
                if gt0 > prev_gt1 + 0.1:
                    slots.append((" ", prev_gt1, gt0, math.nan, math.nan))
                else:
                    mid = 0.5 * (prev_gt1 + gt0)
                    slots.append((" ", mid, mid, math.nan, math.nan))
        parts.append(ch)
        slots.append((ch, gt0, gt1, gs0, gs1))
        prev_gt1 = gt1
        prev_ci = ci
    text = "".join(parts)
    if not text:
        return None
    return text, (tuple(slots) if len(slots) >= 2 else None)


def _merge_oriented_line_runs_positioned(
    items: Sequence[
        tuple[int, list[float], str, tuple[float, float, float, float], int, int, bool, float, tuple[_GlyphItem, ...]]
    ],
    page: pdfium.PdfPage,
    tp,
    page_height: float,
) -> list[tuple[list[float], str, tuple[float, float, float, float], tuple[_GlyphSlot, ...] | None]]:
    """Merge adjacent same-baseline native spans along their visual advance direction while preserving glyph slots."""
    if not items:
        return []

    from ..bidi import visual_label

    projected: list[
        tuple[
            int,
            list[float],
            str,
            tuple[float, float, float, float],
            int,
            int,
            float,
            float,
            float,
            float,
            bool,
            float,
            tuple[_GlyphItem, ...],
        ]
    ] = []
    by_basis: dict[tuple[float, float, float, float], list[int]] = {}
    for idx, (order_idx, vb, text, basis, ci_min, ci_max, rtl_visual, font_size, glyphs) in enumerate(items):
        dbx, dby, dux, duy = basis
        perp_sign = 1.0 if (-dby * dux + dbx * duy) >= 0.0 else -1.0
        pux, puy = -dby * perp_sign, dbx * perp_sign
        corners = (
            (vb[0], page_height - vb[1]),
            (vb[2], page_height - vb[1]),
            (vb[2], page_height - vb[3]),
            (vb[0], page_height - vb[3]),
        )
        t_vals = [px * dbx + py * dby for px, py in corners]
        s_vals = [px * pux + py * puy for px, py in corners]
        projected.append(
            (
                order_idx,
                vb,
                text,
                basis,
                ci_min,
                ci_max,
                min(t_vals),
                max(t_vals),
                min(s_vals),
                max(s_vals),
                rtl_visual,
                font_size,
                glyphs,
            )
        )
        key = (round(dbx, 3), round(dby, 3), round(dux, 3), round(duy, 3))
        by_basis.setdefault(key, []).append(idx)

    merged_ordered: list[
        tuple[int, list[float], str, tuple[float, float, float, float], tuple[_GlyphSlot, ...] | None]
    ] = []
    for group_indices in by_basis.values():
        clusters: list[list] = []
        for pi in sorted(group_indices, key=lambda k: -(projected[k][9] - projected[k][8])):
            s0, s1 = projected[pi][8], projected[pi][9]
            h_i = s1 - s0
            mid_i = 0.5 * (s0 + s1)
            best_c = -1
            best_dist = float("inf")
            for ci, (cs0, cs1, c_max_h, _) in enumerate(clusters):
                ref_h = max(h_i, c_max_h, 1.0)
                if min(s1, cs1) < max(s0, cs0) - 0.35 * ref_h:
                    continue
                dist = abs(mid_i - 0.5 * (cs0 + cs1))
                if dist <= 0.75 * ref_h and dist < best_dist:
                    best_dist = dist
                    best_c = ci
            if best_c >= 0:
                cl = clusters[best_c]
                cl[0] = min(cl[0], s0)
                cl[1] = max(cl[1], s1)
                cl[2] = max(cl[2], h_i)
                cl[3].append(pi)
            else:
                clusters.append([s0, s1, h_i, [pi]])

        for _, _, line_h, member_indices in clusters:
            unit = max(line_h, 1.0)
            ordered = sorted(member_indices, key=lambda k: (projected[k][6], projected[k][7], projected[k][0]))
            # Detect RTL/Arabic-Indic presence per gap-connected run ahead of time so left-hand numeric/punctuation
            # fragments preceding an Arabic word on the right are not prematurely split off as separate LTR words.
            gap_groups: list[list[int]] = [[ordered[0]]]
            group_max_t1 = projected[ordered[0]][7]
            for pi in ordered[1:]:
                if projected[pi][6] - group_max_t1 <= 1.5 * unit:
                    gap_groups[-1].append(pi)
                    group_max_t1 = max(group_max_t1, projected[pi][7])
                else:
                    gap_groups.append([pi])
                    group_max_t1 = projected[pi][7]
            segments: list[list[int]] = []
            for grp in gap_groups:
                # Restrict RTL/numeric lookahead to contiguous non-LTR sub-runs so separately positioned
                # Latin words (e.g. 'W', 'Appendix' followed by 'ص') stay separate with exact per-glyph slots.
                non_ltr_rtl_run = [False] * len(grp)
                sub_start = 0
                while sub_start < len(grp):
                    if any(unicodedata.bidirectional(ch) == "L" for ch in projected[grp[sub_start]][2]):
                        sub_start += 1
                        continue
                    sub_end = sub_start + 1
                    while sub_end < len(grp) and not any(
                        unicodedata.bidirectional(ch) == "L" for ch in projected[grp[sub_end]][2]
                    ):
                        sub_end += 1
                    if any(_has_rtl_or_indic(projected[grp[idx]][2]) for idx in range(sub_start, sub_end)):
                        for idx in range(sub_start, sub_end):
                            non_ltr_rtl_run[idx] = True
                    sub_start = sub_end
                # Keep all gap-connected spans on an RTL-framed mixed line (at least two RTL spans) inside
                # the same baseline segment while letting leading Latin words before a single trailing RTL
                # word stay separate.
                rtl_positions = [
                    idx
                    for idx, pi in enumerate(grp)
                    if any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in projected[pi][2])
                ]
                if len(rtl_positions) >= 2:
                    for idx in range(len(grp)):
                        non_ltr_rtl_run[idx] = True
                segments.append([grp[0]])
                first0 = projected[grp[0]]
                seg_punct0 = _is_punct_or_mark_text(first0[2])
                h0 = first0[11] if first0[11] > 0.0 else max(first0[9] - first0[8], 1.0)
                adv0 = max(first0[7] - first0[6], 1.0) / max(len(first0[2]), 1)
                seg_min_h: float | None = None if seg_punct0 else h0
                seg_max_h: float | None = None if seg_punct0 else h0
                seg_min_adv: float | None = None if (seg_punct0 or len(first0[2]) < 2) else adv0
                seg_max_adv: float | None = None if (seg_punct0 or len(first0[2]) < 2) else adv0
                for pos in range(1, len(grp)):
                    pi = grp[pos]
                    prev = projected[segments[-1][-1]]
                    cur = projected[pi]
                    sep = _span_separator(prev, cur, tp, unit)
                    prev_punct = _is_punct_or_mark_text(prev[2])
                    cur_punct = _is_punct_or_mark_text(cur[2])
                    both_rtl_frag = non_ltr_rtl_run[pos - 1] and non_ltr_rtl_run[pos]
                    h_cur = cur[11] if cur[11] > 0.0 else max(cur[9] - cur[8], 1.0)
                    adv_cur = max(cur[7] - cur[6], 1.0) / max(len(cur[2]), 1)

                    can_merge = True
                    if (
                        not cur_punct
                        and seg_min_h is not None
                        and seg_max_h is not None
                        and max(seg_max_h, h_cur) > 1.6 * min(seg_min_h, h_cur)
                    ):
                        can_merge = False
                    if (
                        can_merge
                        and not cur_punct
                        and not both_rtl_frag
                        and len(cur[2]) >= 2
                        and seg_min_adv is not None
                        and seg_max_adv is not None
                        and max(seg_max_adv, adv_cur) > 1.5 * min(seg_min_adv, adv_cur)
                    ):
                        can_merge = False
                    if can_merge and sep and not (both_rtl_frag or prev_punct or cur_punct):
                        can_merge = False

                    if can_merge:
                        segments[-1].append(pi)
                        if not cur_punct:
                            seg_min_h = h_cur if seg_min_h is None else min(seg_min_h, h_cur)
                            seg_max_h = h_cur if seg_max_h is None else max(seg_max_h, h_cur)
                            if len(cur[2]) >= 2:
                                seg_min_adv = adv_cur if seg_min_adv is None else min(seg_min_adv, adv_cur)
                                seg_max_adv = adv_cur if seg_max_adv is None else max(seg_max_adv, adv_cur)
                    else:
                        segments.append([pi])
                        seg_min_h = None if cur_punct else h_cur
                        seg_max_h = None if cur_punct else h_cur
                        seg_min_adv = None if (cur_punct or len(cur[2]) < 2) else adv_cur
                        seg_max_adv = None if (cur_punct or len(cur[2]) < 2) else adv_cur

            line_prepared: list[
                tuple[
                    int,
                    list[float],
                    tuple[float, float, float, float],
                    str | None,
                    str,
                    tuple[_GlyphSlot, ...] | None,
                    bool,
                    float,
                ]
            ] = []
            for seg in segments:
                seg_entries = [projected[pi] for pi in seg]
                seg_has_rtl = any(
                    any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in entry[2]) for entry in seg_entries
                )
                first = seg_entries[0]
                vb = list(first[1])
                min_order = first[0]
                basis = first[3]
                for cur in seg_entries[1:]:
                    vb[0] = min(vb[0], cur[1][0])
                    vb[1] = min(vb[1], cur[1][1])
                    vb[2] = max(vb[2], cur[1][2])
                    vb[3] = max(vb[3], cur[1][3])
                    min_order = min(min_order, cur[0])
                seg_h = max(max(e[9] for e in seg_entries) - min(e[8] for e in seg_entries), 1.0)

                logical_seg: str | None = None
                logical_slots: tuple[_GlyphSlot, ...] | None = None
                if seg_has_rtl:
                    rec = _reconstruct_segment_logical_with_slots(page, seg_entries, tp, basis, page_height, unit)
                    if rec is not None:
                        logical_seg, logical_slots = rec
                visual_ltr_slots: tuple[_GlyphSlot, ...] | None = None
                plain_text = ""
                if not logical_seg:
                    if not seg_has_rtl and any(entry[10] for entry in seg_entries):
                        vis_result = _reconstruct_non_rtl_visual_ltr(page, seg_entries, tp, basis, page_height)
                        if vis_result is not None:
                            plain_text, visual_ltr_slots = vis_result
                        else:
                            parts = [visual_label(first[2], 1) if first[10] else first[2]]
                            prev = first
                            for cur in seg_entries[1:]:
                                sep = _span_separator(prev, cur, tp, unit)
                                if sep:
                                    parts.append(sep)
                                parts.append(visual_label(cur[2], 1) if cur[10] else cur[2])
                                prev = cur
                            plain_text = "".join(parts)
                    else:

                        def _seg_text(entry, use_rtl: bool) -> str:
                            txt = entry[2]
                            if (
                                use_rtl
                                and entry[10]
                                and not any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in txt)
                            ):
                                return visual_label(txt, 1)
                            return txt

                        parts = [_seg_text(first, seg_has_rtl)]
                        prev = first
                        for cur in seg_entries[1:]:
                            sep = _span_separator(prev, cur, tp, unit)
                            if sep:
                                parts.append(sep)
                            parts.append(_seg_text(cur, seg_has_rtl))
                            prev = cur
                        plain_text = "".join(parts)
                glyph_slots = (
                    logical_slots
                    if seg_has_rtl
                    else (
                        visual_ltr_slots
                        if visual_ltr_slots is not None
                        else _build_non_rtl_glyph_slots(page, seg_entries, plain_text, basis, page_height)
                    )
                )
                is_rtl_visual_non_rtl = not seg_has_rtl and any(entry[10] for entry in seg_entries)
                line_prepared.append(
                    (min_order, vb, basis, logical_seg, plain_text, glyph_slots, is_rtl_visual_non_rtl, seg_h)
                )

            line_r_count = 0
            line_l_count = 0
            seg_first_non_o: list[str | None] = []
            for _, _, _, logical_seg, plain_text, _, _, _ in line_prepared:
                toks = _bidi_tokens(logical_seg or plain_text)
                first_kind: str | None = None
                for kind, _ in toks:
                    if kind == "R":
                        line_r_count += 1
                    elif kind == "L":
                        line_l_count += 1
                    if first_kind is None and kind != "O":
                        first_kind = kind
                seg_first_non_o.append(first_kind)
            line_is_rtl = (
                (line_r_count > line_l_count)
                if hasattr(pdfium_c, "FPDFText_GetTextObject")
                else (line_r_count >= line_l_count)
            )
            for seg_idx, (
                min_order,
                vb,
                basis,
                logical_seg,
                plain_text,
                glyph_slots,
                is_rtl_visual_non_rtl,
                seg_h,
            ) in enumerate(line_prepared):
                if logical_seg:
                    merged_text, glyph_slots = _encode_rtl_for_pdfium_with_slots(
                        logical_seg, glyph_slots, overall_rtl=line_is_rtl, seg_h=seg_h
                    )
                elif is_rtl_visual_non_rtl and line_is_rtl:
                    next_kind = next((k for k in seg_first_non_o[seg_idx + 1 :] if k is not None), None)
                    merged_text = _unmirror_visual_rtl_chars(plain_text, next_kind=next_kind)
                    if glyph_slots is not None and len(glyph_slots) == len(merged_text):
                        glyph_slots = tuple(
                            (ch, gt0, gt1, gs0, gs1) for ch, (_, gt0, gt1, gs0, gs1) in zip(merged_text, glyph_slots)
                        )
                else:
                    merged_text = plain_text
                merged_ordered.append((min_order, vb, merged_text, basis, glyph_slots))

    merged_ordered.sort(key=lambda item: item[0])
    return [(vb, text, basis, slots) for _, vb, text, basis, slots in merged_ordered]


def _visible_text_runs_positioned(
    page: pdfium.PdfPage,
) -> tuple[
    list[tuple[list[float], str, tuple[float, float, float, float], tuple[_GlyphSlot, ...] | None]],
    list[tuple[float, float, float, float]],
]:
    """Return ``(positioned_view_runs, dst_user_boxes)`` carrying destination basis vectors and optional glyph slots."""
    _, raw_boxes, _, raw_runs = _analyze_visible_text_full(page, need_boxes=True, need_runs=True)
    if not raw_runs:
        return [], []
    _, h = page.get_size()
    tp = page.get_textpage()
    span_items: list[
        tuple[int, list[float], str, tuple[float, float, float, float], int, int, bool, float, tuple[_GlyphItem, ...]]
    ] = []
    for order_idx, (user_rect, text, user_basis, ci_min, ci_max, font_size, glyphs) in enumerate(raw_runs):
        vb = _page_rect_to_view_box(page, user_rect)
        if vb[2] <= vb[0] or vb[3] <= vb[1]:
            continue
        has_strong_rtl = any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)
        stream_text = _encode_rtl_for_pdfium(text) if has_strong_rtl else text
        if not stream_text:
            continue
        dst_basis = _page_basis_to_dst(page, user_rect, user_basis)
        rtl_visual = not has_strong_rtl and _span_is_rtl_visual(page, tp, ci_min, ci_max, dst_basis, h)
        span_items.append((order_idx, vb, stream_text, dst_basis, ci_min, ci_max, rtl_visual, font_size, glyphs))
    dst_boxes: list[tuple[float, float, float, float]] = []
    for rect in raw_boxes:
        vb = _page_rect_to_view_box(page, rect)
        if vb[2] > vb[0] and vb[3] > vb[1]:
            dst_boxes.append((vb[0], h - vb[3], vb[2], h - vb[1]))
    merged = _merge_oriented_line_runs_positioned(span_items, page, tp, h)
    return merged, dst_boxes


def _visible_text_runs_oriented(
    page: pdfium.PdfPage,
) -> tuple[
    list[tuple[list[float], str, tuple[float, float, float, float]]],
    list[tuple[float, float, float, float]],
]:
    """Return ``(oriented_view_runs, dst_user_boxes)`` carrying destination ``(dbx, dby, dux, duy)`` basis vectors."""
    positioned, dst_boxes = _visible_text_runs_positioned(page)
    return [(vb, text, basis) for vb, text, basis, _ in positioned], dst_boxes


def _visible_text_runs_view(
    page: pdfium.PdfPage,
) -> tuple[list[tuple[list[float], str]], list[tuple[float, float, float, float]]]:
    """Return ``(view_runs, dst_user_boxes)`` for verified visible native text mapped onto a rasterized view."""
    oriented, dst_boxes = _visible_text_runs_oriented(page)
    return [(vb, text) for vb, text, _ in oriented], dst_boxes


def _visible_text_stats(page: pdfium.PdfPage) -> tuple[int, list[tuple[float, float, float, float]]]:
    """Return ``(visible_nonws_chars, visible_text_boxes)`` with per-object glyph verification."""
    count, boxes, _ = _analyze_visible_text(page, need_boxes=True)
    return count, boxes


def _has_unstripped_invisible_text(page: pdfium.PdfPage) -> bool:
    """Return True when non-clipping text objects on ``page`` still contain clipped/invisible non-whitespace chars."""
    _, _, has_unstripped_nonclip = _analyze_visible_text(page, need_boxes=False)
    return has_unstripped_nonclip


def _visible_text_char_count(page: pdfium.PdfPage) -> int:
    """Count non-whitespace characters belonging to visible (painted, non-zero-opacity) text objects."""
    count, _, _ = _analyze_visible_text(page, need_boxes=False)
    return count


def _is_scan(page: pdfium.PdfPage, page_area: float) -> bool:
    """A scanned page has one or more images covering at least 80% of its visible area."""
    if page_area <= 0:
        return False
    bx0, by0, bx1, by1 = page.get_bbox()
    bx0, bx1 = min(bx0, bx1), max(bx0, bx1)
    by0, by1 = min(by0, by1), max(by0, by1)
    rects: list[tuple[float, float, float, float]] = []
    for _, (x0, y0, x1, y1) in _iter_page_objects_with_bounds(page, int(pdfium_c.FPDF_PAGEOBJ_IMAGE), max_depth=8):
        cx0, cy0 = max(bx0, x0), max(by0, y0)
        cx1, cy1 = min(bx1, x1), min(by1, y1)
        if cx1 > cx0 and cy1 > cy0:
            rects.append((cx0, cy0, cx1, cy1))
    return _rect_union_area(rects) >= 0.8 * page_area


def _parse_page_num(token: str, raw: str) -> int:
    tok = token.strip()
    if not tok.isdecimal():
        raise ValueError(f"bad page range: {raw!r}")
    return int(tok)


def parse_page_range(spec: str) -> list[int]:
    """'1-5,8,10-12' -> [1, 2, 3, 4, 5, 8, 10, 11, 12]"""
    if not spec or not spec.strip():
        raise ValueError(f"empty page range: {spec!r}")
    out: list[int] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"bad page range: {spec!r}")
        if "-" in part:
            first, _, last = part.partition("-")
            if "-" in last:
                raise ValueError(f"bad page range: {part!r}")
            a, b = _parse_page_num(first, part), _parse_page_num(last, part)
        else:
            a = b = _parse_page_num(part, part)
        if a < 1 or b < a:
            raise ValueError(f"bad page range: {part!r}")
        out.extend(range(a, b + 1))
    return out
