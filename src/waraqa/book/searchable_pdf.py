"""Searchable PDF: original scanned pages with an invisible Unicode text layer in reading order."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import io
import math
import os
import re
import struct
import sys
import tempfile
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import pikepdf
from pikepdf import Array, ContentStreamInstruction, Dictionary, Name, Operator, Stream
from PIL import Image

from ._paths import (
    _check_destination_file_type,
    _check_regular_read_target,
    _cleanup_empty_dirs,
    _copy_and_hash_regular_file,
    _InputProtectionIndex,
    _missing_ancestors,
    _mkdir_tracked,
    _protected_input_paths,
    _validate_dir_ancestors,
)
from .page import Page, Source, _GlyphSlot
from .render import BookRenderer, Heading
from .roles import Role
from .toc import table_of_contents

_GlyphSlotInput = _GlyphSlot | tuple[str, float, float]

FONT_KEY = "FGL"
MAX_OPEN_SOURCE_PDFS = 8
TEXT_SHOW_OPS = {"Tj", "TJ", "'", '"'}
TEXT_RESET_OPS = {"Td", "TD", "Tm", "T*"}
PERSISTENT_STATE_OPS = {
    "q",
    "Q",
    "cm",
    "w",
    "J",
    "j",
    "M",
    "d",
    "ri",
    "i",
    "gs",
    "CS",
    "cs",
    "SC",
    "SCN",
    "sc",
    "scn",
    "G",
    "g",
    "RG",
    "rg",
    "K",
    "k",
    "Tc",
    "Tw",
    "Tz",
    "TL",
    "Tf",
    "Tr",
    "Ts",
}
MARKED_CONTENT_OPS = {"MP", "DP", "BMC", "BDC", "EMC"}


class _UnsafeMixedTextBlock(Exception):
    """Raised when stripping invisible text would shift a subsequent visible text-showing op."""


def _rename_noreplace(src: Path, dst: Path) -> bool:
    """Atomically rename ``src`` to ``dst`` without overwriting on Linux (returns False if unsupported)."""
    if sys.platform != "linux":
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.renameat2
    except (OSError, AttributeError):
        return False
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    if fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1) == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise FileExistsError(err, os.strerror(err), str(dst))
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
        return False
    raise OSError(err, os.strerror(err), str(dst))


def _publish_exclusive(tmp_path: Path, out_path: Path) -> None:
    """Publish ``tmp_path`` to ``out_path`` atomically without overwriting existing files."""
    try:
        os.link(tmp_path, out_path)
    except FileExistsError:
        raise
    except OSError as exc:
        if _rename_noreplace(tmp_path, out_path):
            return
        raise OSError(
            exc.errno,
            f"cannot atomically publish {out_path} with overwrite=False on this filesystem "
            f"(pass overwrite=True to allow replacement): {exc.strerror}",
            str(out_path),
        ) from exc
    with contextlib.suppress(OSError):
        tmp_path.unlink()


def write_searchable_pdf(
    pages: Sequence[Page],
    image_dir: str | Path,
    path: str | Path,
    *,
    overwrite: bool = False,
    title: str | None = None,
    _verified_snapshots: Mapping[str, tuple[Path, str]] | None = None,
) -> int:
    """Build a searchable PDF preserving every PDF page in order.

    - Pages with ``source.has_text == True`` are copied unchanged (never omitted).
    - Scanned pages strip only prior invisible OCR text (``3 Tr``), preserving visible text overlays.
    - Auto-rotated pages (``page.rotation in (90, 270)``) transform OCR boxes and text orientation
      back into the original PDF page's coordinate system.
    - Refuses to overwrite existing files unless ``overwrite=True`` (and never overwrites current inputs,
      symlinks, directories, or special files).
    """
    if not any(p.source is not None and not p.source.has_text for p in pages):
        return 0

    raw_out = Path(path)
    parent = _validate_dir_ancestors(raw_out.parent)
    if raw_out.name in ("", ".", ".."):
        raise ValueError(f"invalid output PDF path: {raw_out}")
    out_path = parent / raw_out.name
    existing = _check_destination_file_type(out_path)

    input_paths = _protected_input_paths(pages)
    if input_paths:
        protected_index = _InputProtectionIndex(input_paths)
        if (colliding := protected_index.colliding_source(out_path)) is not None:
            raise ValueError(f"refusing to overwrite input source {colliding}: {raw_out}")
        for ancestor in _missing_ancestors(parent):
            if (colliding := protected_index.colliding_source(ancestor)) is not None:
                raise ValueError(f"refusing to create directory colliding with input {colliding}: {ancestor}")

    if existing is not None and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing file {out_path}; pass overwrite=True to replace it")

    out = pikepdf.Pdf.new()
    keep_open: list[pikepdf.Pdf] = []
    originals: dict[str, pikepdf.Pdf] = {}
    resolved_snaps: dict[str, tuple[str, str]] = {}
    snaps_by_file_id: dict[tuple[int, int], tuple[str, str]] = {}
    snap_dir: tempfile.TemporaryDirectory[str] | None = None
    ckpt_dir: tempfile.TemporaryDirectory[str] | None = None
    prev_ckpt: Path | None = None
    ckpt_seq = 0
    font = None
    written = 0
    written_pages: list[tuple[Page, int]] = []
    try:
        for page in pages:
            src = page.source
            if src is None:
                continue
            cached = resolved_snaps.get(src.pdf)
            if cached is None and _verified_snapshots is not None and src.pdf in _verified_snapshots:
                snap_p, actual_sha = _verified_snapshots[src.pdf]
                cached = (str(snap_p), actual_sha)
                resolved_snaps[src.pdf] = cached
            if cached is None:
                src_path = Path(src.pdf)
                st = _check_regular_read_target(src_path)
                pdf_key = str(src_path.resolve(strict=True))
                cached = resolved_snaps.get(pdf_key)
                if cached is None and _verified_snapshots is not None and pdf_key in _verified_snapshots:
                    snap_p, actual_sha = _verified_snapshots[pdf_key]
                    cached = (str(snap_p), actual_sha)
                if cached is None:
                    fid = (st.st_dev, st.st_ino)
                    cached = snaps_by_file_id.get(fid)
                    if cached is None:
                        if snap_dir is None:
                            snap_dir = tempfile.TemporaryDirectory(prefix=".waraqa-pdfsrc-")
                        snap_file = Path(snap_dir.name) / f"src_{len(snaps_by_file_id)}.pdf"
                        actual_sha = _copy_and_hash_regular_file(src_path, snap_file)
                        cached = (str(snap_file), actual_sha)
                        snaps_by_file_id[fid] = cached
                resolved_snaps[pdf_key] = cached
                resolved_snaps[src.pdf] = cached
            src_pdf, actual_sha = cached
            if src.sha256 is not None and actual_sha != src.sha256:
                raise ValueError(
                    f"PDF source {src.pdf!r} content changed (expected SHA-256 {src.sha256}, got {actual_sha})"
                )

            if src_pdf not in originals:
                if len(originals) >= MAX_OPEN_SOURCE_PDFS:
                    if ckpt_dir is None:
                        ckpt_dir = tempfile.TemporaryDirectory(prefix="waraqa-pdf-ckpt-")
                    ckpt_seq += 1
                    next_ckpt = Path(ckpt_dir.name) / f"ckpt_{ckpt_seq}.pdf"
                    out.save(next_ckpt)
                    out.close()
                    for doc in originals.values():
                        doc.close()
                    originals.clear()
                    for doc in keep_open:
                        doc.close()
                    keep_open.clear()
                    if prev_ckpt is not None:
                        with contextlib.suppress(OSError):
                            prev_ckpt.unlink()
                    prev_ckpt = next_ckpt
                    out = pikepdf.Pdf.open(next_ckpt)
                    font = None
                originals[src_pdf] = pikepdf.Pdf.open(src_pdf)
            if src.has_text:
                out.pages.append(originals[src_pdf].pages[src.index])
                written_pages.append((page, len(out.pages) - 1))
                written += 1
                continue

            rasterized = not _copy_without_invisible_text(out, originals[src_pdf].pages[src.index])
            if rasterized:
                _append_raster_page(out, page, image_dir, src, src_pdf=src_pdf)

            pdf_page = out.pages[-1]
            vb = _visible_box(pdf_page)
            pdf_rot = _page_rotation(pdf_page)
            runs_with_full = _runs_with_full_boxes(page, src.scale)
            runs = [(box, text) for box, _full, text in runs_with_full]
            native_runs: list[
                tuple[
                    list[float],
                    str,
                    tuple[float, float, float, float],
                    tuple[_GlyphSlot, ...] | None,
                ]
            ] = []
            if rasterized:
                native_runs, existing_visible = _visible_text_runs_for_raster(src_pdf, src.index)
            else:
                existing_visible = _visible_text_boxes(src_pdf, src.index)
            if existing_visible:
                gap_ink_checker = _make_gap_ink_checker(src_pdf, src.index, vb, pdf_rot)
                native_spans: list[tuple[tuple[float, float, float, float], str]] | None = None
                filtered_runs: list[tuple[list[float], str]] = []
                for box, full_box, text in runs_with_full:
                    if _overlaps_visible_text(
                        box,
                        vb,
                        page.rotation,
                        pdf_rot,
                        existing_visible,
                        gap_has_ink=gap_ink_checker,
                        full_box=full_box,
                    ):
                        continue
                    if native_spans is None:
                        src_native = native_runs if rasterized else _visible_text_runs_for_raster(src_pdf, src.index)[0]
                        native_spans = [
                            (_run_user_box(n_box, vb, 0, pdf_rot), n_text)
                            for n_box, n_text, _basis, _slots in src_native
                        ]
                    filtered_runs.extend(
                        _trim_covered_ocr_run(
                            box,
                            text,
                            vb,
                            page.rotation,
                            pdf_rot,
                            existing_visible,
                            native_spans,
                            gap_has_ink=gap_ink_checker,
                            full_box=full_box,
                        )
                    )
                runs = filtered_runs
            if native_runs or runs:
                font = _add_text_layer(
                    out,
                    pdf_page,
                    runs,
                    vb,
                    page.rotation,
                    font,
                    pdf_rotation=pdf_rot,
                    prefix_runs=native_runs,
                )
            written_pages.append((page, len(out.pages) - 1))
            written += 1

        if written:
            _apply_pdf_document_metadata(out, written_pages, title=title)
            created_dirs: list[Path] = []
            try:
                created_dirs.extend(_mkdir_tracked(parent))
                fd, tmp_name = tempfile.mkstemp(dir=parent, prefix=f".{out_path.name}.", suffix=".tmp")
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    out.save(tmp_path)
                    if overwrite:
                        os.replace(tmp_path, out_path)
                    else:
                        _publish_exclusive(tmp_path, out_path)
                except BaseException:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
                    raise
            except BaseException:
                _cleanup_empty_dirs(created_dirs)
                raise
    finally:
        for doc in originals.values():
            doc.close()
        for doc in keep_open:
            doc.close()
        out.close()
        if ckpt_dir is not None:
            ckpt_dir.cleanup()
        if snap_dir is not None:
            snap_dir.cleanup()
    return written


def _raster_page_image(page: Page, image_dir: str | Path, src: Source, *, src_pdf: str | None = None) -> Image.Image:
    """Render the current source PDF page directly so stale JPEGs in ``image_dir`` can never bleed across runs."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(src_pdf if src_pdf is not None else src.pdf)
    try:
        img = doc[src.index].render(scale=src.scale).to_pil()
    finally:
        doc.close()
    return img.convert("RGB") if img.mode == "RGBA" else img


STREAM_PRIVATE_KEYS = {
    Name.Length,
    Name.Filter,
    Name.DecodeParms,
    Name.F,
    Name.FFilter,
    Name.FDecodeParms,
    Name.DL,
}


def _append_raster_page(
    out: pikepdf.Pdf,
    page: Page,
    image_dir: str | Path,
    src: Source,
    *,
    src_pdf: str | None = None,
) -> None:
    """Embed a rasterized render of ``src`` onto a page with exact source view dimensions."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(src_pdf if src_pdf is not None else src.pdf)
    try:
        pdf_page = doc[src.index]
        width, height = pdf_page.get_size()
        img = pdf_page.render(scale=src.scale).to_pil()
    finally:
        doc.close()
    if img.mode == "RGBA" or img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    colorspace = Name.DeviceGray if img.mode == "L" else Name.DeviceRGB
    dst_page = out.add_blank_page(page_size=(width, height))
    im_stream = out.make_stream(
        img.tobytes(),
        Type=Name.XObject,
        Subtype=Name.Image,
        ColorSpace=colorspace,
        BitsPerComponent=8,
        Width=img.width,
        Height=img.height,
    )
    dst_page.Resources = Dictionary(XObject=Dictionary(Im=im_stream))
    dst_page.Contents = out.make_stream(f"q {width:g} 0 0 {height:g} 0 0 cm /Im Do Q\n".encode())


def _stripped_page_has_invisible_text(copy: pikepdf.Page) -> bool:
    """Return True when a stripped vector page still retains clipped/invisible non-clipping text."""
    import pypdfium2 as pdfium

    from .source import _has_unstripped_invisible_text

    probe = pikepdf.Pdf.new()
    try:
        probe.pages.append(copy)
        buf = io.BytesIO()
        probe.save(buf)
    finally:
        probe.close()
    doc = pdfium.PdfDocument(buf.getvalue())
    try:
        return _has_unstripped_invisible_text(doc[0])
    finally:
        doc.close()


def _copy_without_invisible_text(out: pikepdf.Pdf, page: pikepdf.Page) -> bool:
    out.pages.append(page)
    copy = out.pages[-1]
    try:
        raw_res = copy.obj.get(Name.Resources)
        if raw_res is None:
            raw_res = _inherited(copy.obj, Name.Resources)
        stripped, updated_res = _strip_stream_and_forms(
            out, copy, raw_res, initial_state=(0, 1.0, 1.0), depth=0, ancestors=frozenset()
        )
        copy.obj.Contents = out.make_stream(stripped)
        if updated_res is not None:
            copy.obj[Name.Resources] = updated_res
        if _stripped_page_has_invisible_text(copy):
            del out.pages[-1]
            return False
    except (pikepdf.PdfError, ValueError, TypeError, _UnsafeMixedTextBlock):
        del out.pages[-1]
        return False
    return True


def _visible_box(page: pikepdf.Page) -> list[float]:
    """Return normalized visible ``[x0, y0, x1, y1]`` (``CropBox`` intersected with ``MediaBox``)."""
    mx0, my0, mx1, my1 = (float(v) for v in page.mediabox)
    mx0, mx1 = min(mx0, mx1), max(mx0, mx1)
    my0, my1 = min(my0, my1), max(my0, my1)
    crop = _inherited(page.obj, Name.CropBox)
    if crop is not None and len(crop) == 4:
        cx0, cy0, cx1, cy1 = (float(v) for v in crop)
        cx0, cx1 = min(cx0, cx1), max(cx0, cx1)
        cy0, cy1 = min(cy0, cy1), max(cy0, cy1)
        vx0, vy0 = max(mx0, cx0), max(my0, cy0)
        vx1, vy1 = min(mx1, cx1), min(my1, cy1)
        if vx1 > vx0 and vy1 > vy0:
            return [vx0, vy0, vx1, vy1]
    return [mx0, my0, mx1, my1]


def _page_rotation(page: pikepdf.Page) -> int:
    """Return inherited PDF ``/Rotate`` normalized to ``0``, ``90``, ``180``, or ``270``."""
    rotate = _inherited(page.obj, Name.Rotate)
    if rotate is None:
        return 0
    with contextlib.suppress(TypeError, ValueError):
        rot = int(rotate) % 360
        if rot in (0, 90, 180, 270):
            return rot
    return 0


def _inherited(obj, key):
    for _ in range(32):
        if obj is None:
            return None
        if key in obj:
            return obj[key]
        obj = obj.get(Name.Parent)
    return None


def _is_invisible_paint_state(state: tuple[int, float, float]) -> bool:
    """Return True only for non-clipping text states that paint nothing (safe to strip without altering artwork).

    Rendering modes 4–7 add glyph outlines to the active clipping path, so removing them would alter
    subsequent filled or stroked artwork even when fill/stroke opacity is zero.
    """
    tr, fill_alpha, stroke_alpha = state
    if tr == 3:
        return True
    if tr == 0:
        return fill_alpha <= 0.0
    if tr == 1:
        return stroke_alpha <= 0.0
    if tr == 2:
        return fill_alpha <= 0.0 and stroke_alpha <= 0.0
    return False


def _apply_extgstate(state: tuple[int, float, float], gs_name: str, resources) -> tuple[int, float, float]:
    if resources is None or Name.ExtGState not in resources:
        return state
    gs = resources.ExtGState.get(Name("/" + gs_name))
    if gs is None:
        return state
    tr, fill_alpha, stroke_alpha = state
    if Name("/ca") in gs:
        with contextlib.suppress(TypeError, ValueError):
            fill_alpha = float(gs[Name("/ca")])
    if Name("/CA") in gs:
        with contextlib.suppress(TypeError, ValueError):
            stroke_alpha = float(gs[Name("/CA")])
    return (tr, fill_alpha, stroke_alpha)


def _strip_invisible_instructions(
    content,
    *,
    initial_state: tuple[int, float, float] = (0, 1.0, 1.0),
    resources=None,
) -> tuple[list, list[tuple[int, str, tuple[int, float, float]]]]:
    """Strip invisible OCR text (``3 Tr`` or zero-opacity ``gs``), returning instructions and ``Do`` call states."""
    kept: list = []
    do_calls: list[tuple[int, str, tuple[int, float, float]]] = []
    block: list = []
    inside = False
    has_visible = False
    has_invisible = False
    gs_stack: list[tuple[int, float, float]] = [initial_state]
    bt_gs_stack: list[tuple[int, float, float]] = [initial_state]

    for instruction in pikepdf.parse_content_stream(content):
        op = str(instruction.operator)
        if op == "q":
            gs_stack.append(gs_stack[-1])
            (block if inside else kept).append(instruction)
        elif op == "Q":
            if len(gs_stack) > 1:
                gs_stack.pop()
            (block if inside else kept).append(instruction)
        elif op == "Tr" and instruction.operands:
            with contextlib.suppress(TypeError, ValueError):
                _, fa, sa = gs_stack[-1]
                gs_stack[-1] = (int(instruction.operands[0]), fa, sa)
            (block if inside else kept).append(instruction)
        elif op == "gs" and instruction.operands:
            gs_name = str(instruction.operands[0]).lstrip("/")
            gs_stack[-1] = _apply_extgstate(gs_stack[-1], gs_name, resources)
            (block if inside else kept).append(instruction)
        elif op == "BT":
            inside = True
            has_visible = False
            has_invisible = False
            bt_gs_stack = list(gs_stack)
            block = [instruction]
        elif op == "ET" and inside:
            block.append(instruction)
            inside = False
            if has_visible and has_invisible:
                kept.extend(_filter_mixed_bt_block(block, bt_gs_stack, resources=resources))
            elif has_visible or not has_invisible:
                kept.extend(block)
            else:
                # Pure-invisible BT..ET dropped: preserve all persistent text/graphics state
                # operators (Tf, Tz, Tc, Tw, TL, Ts, Tr, colors, q/Q) that later blocks inherit.
                kept.extend(_extract_persistent_state(block))
            block = []
        elif inside:
            if op in TEXT_SHOW_OPS:
                if _is_invisible_paint_state(gs_stack[-1]):
                    has_invisible = True
                else:
                    has_visible = True
            block.append(instruction)
        else:
            if op == "Do" and instruction.operands:
                name = str(instruction.operands[0]).lstrip("/")
                do_calls.append((len(kept), name, gs_stack[-1]))
            kept.append(instruction)

    if block:
        kept.extend(block)
    return kept, do_calls


def _strip_invisible_text(content, *, initial_tr: int = 0, resources=None) -> bytes:
    """Remove only invisible OCR text (``3 Tr`` or zero-opacity ``gs``), preserving visible text overlays."""
    kept, _ = _strip_invisible_instructions(content, initial_state=(initial_tr, 1.0, 1.0), resources=resources)
    return pikepdf.unparse_content_stream(kept)


def _extract_persistent_state(block: list) -> list:
    """Keep graphics/text state changes from a dropped pure-invisible BT..ET block."""
    state: list = []
    for instruction in block:
        op = str(instruction.operator)
        if op in ("BT", "ET", "Td", "Tm", "T*", "Tj", "TJ", "'") or op in MARKED_CONTENT_OPS:
            continue
        if op == "TD":
            if len(instruction.operands) < 2:
                raise _UnsafeMixedTextBlock("malformed TD operator in invisible text block")
            state.append(ContentStreamInstruction([-instruction.operands[1]], Operator("TL")))
        elif op == '"':
            if len(instruction.operands) < 3:
                raise _UnsafeMixedTextBlock("malformed double-quote operator in invisible text block")
            state.append(ContentStreamInstruction([instruction.operands[0]], Operator("Tw")))
            state.append(ContentStreamInstruction([instruction.operands[1]], Operator("Tc")))
        elif op in PERSISTENT_STATE_OPS:
            state.append(instruction)
        else:
            raise _UnsafeMixedTextBlock(f"unsupported operator {op!r} inside dropped invisible text block")
    return state


def _filter_mixed_bt_block(block: list, initial_gs_stack: list[tuple[int, float, float]], resources=None) -> list:
    """Within a single BT..ET mixing visible and invisible text, drop invisible text-show ops safely.

    Replaces invisible ``'`` / ``"`` operators with their non-drawing state/line equivalents
    (``T*`` / ``Tw Tc T*``) so ``Tlm`` stays exact. If a dropped invisible text-show op leaves
    ``Tm`` advanced before a subsequent visible ``Tj``/``TJ`` without an intervening positioning
    reset (``Td``, ``TD``, ``Tm``, ``T*``), raises ``_UnsafeMixedTextBlock`` so the caller falls
    back to a rasterized page image instead of shifting visible text coordinates.
    """
    out: list = []
    gs_stack = list(initial_gs_stack)
    dirty_tm = False
    for instruction in block:
        op = str(instruction.operator)
        if op == "q":
            gs_stack.append(gs_stack[-1])
            out.append(instruction)
        elif op == "Q":
            if len(gs_stack) > 1:
                gs_stack.pop()
            out.append(instruction)
        elif op == "Tr" and instruction.operands:
            with contextlib.suppress(TypeError, ValueError):
                _, fa, sa = gs_stack[-1]
                gs_stack[-1] = (int(instruction.operands[0]), fa, sa)
            out.append(instruction)
        elif op == "gs" and instruction.operands:
            gs_name = str(instruction.operands[0]).lstrip("/")
            gs_stack[-1] = _apply_extgstate(gs_stack[-1], gs_name, resources)
            out.append(instruction)
        elif op in TEXT_RESET_OPS:
            dirty_tm = False
            out.append(instruction)
        elif op in TEXT_SHOW_OPS:
            if _is_invisible_paint_state(gs_stack[-1]):
                if op == "'":
                    out.append(ContentStreamInstruction([], Operator("T*")))
                elif op == '"':
                    if len(instruction.operands) < 3:
                        raise _UnsafeMixedTextBlock("malformed double-quote text operator")
                    out.append(ContentStreamInstruction([instruction.operands[0]], Operator("Tw")))
                    out.append(ContentStreamInstruction([instruction.operands[1]], Operator("Tc")))
                    out.append(ContentStreamInstruction([], Operator("T*")))
                dirty_tm = True
            else:
                if op in ("'", '"'):
                    # Both ' and " execute T* (resetting Tm = Tlm) before drawing text.
                    dirty_tm = False
                elif dirty_tm:
                    raise _UnsafeMixedTextBlock(
                        f"visible {op} follows stripped invisible text without a positioning reset"
                    )
                out.append(instruction)
        else:
            out.append(instruction)
    return out


def _clone_form_xobject(out: pikepdf.Pdf, xobject, stripped_bytes: bytes, updated_res) -> Stream:
    cloned = out.make_stream(stripped_bytes)
    for key, value in xobject.stream_dict.items():
        if key in STREAM_PRIVATE_KEYS:
            continue
        cloned[key] = value
    if updated_res is not None:
        cloned[Name.Resources] = updated_res
    return cloned


def _is_transparency_group(xobj) -> bool:
    """Return True when a Form XObject declares ``/Group << /S /Transparency >>``."""
    group = xobj.get(Name.Group)
    return group is not None and group.get(Name.S) == Name.Transparency


def _strip_stream_and_forms(
    out: pikepdf.Pdf,
    content,
    resources,
    *,
    initial_state: tuple[int, float, float],
    depth: int,
    ancestors: frozenset,
    inherited_resources=None,
) -> tuple[bytes, Dictionary | None]:
    """Strip invisible OCR text from ``content`` and clone any invoked Form XObjects per caller paint state."""
    effective_res = resources if resources is not None else inherited_resources
    kept, do_calls = _strip_invisible_instructions(content, initial_state=initial_state, resources=effective_res)
    if not do_calls or effective_res is None or Name.XObject not in effective_res:
        return pikepdf.unparse_content_stream(kept), None

    raw_xobjs = effective_res.XObject
    dropped_indices: set[int] = set()
    form_calls: list[tuple[int, str, tuple[int, float, float], object]] = []
    for instr_idx, name, caller_state in do_calls:
        xobj = raw_xobjs.get(Name("/" + name))
        if xobj is None or xobj.get(Name.Subtype) != Name.Form:
            continue
        if _is_transparency_group(xobj):
            caller_tr, caller_fill_alpha, _caller_stroke_alpha = caller_state
            if caller_fill_alpha <= 0.0:
                # Per ISO 32000-1 §11.6.6, a transparency group with 0 non-stroking alpha composites
                # completely invisibly regardless of internal /ca, /CA resets, or outer stroke alpha.
                dropped_indices.add(instr_idx)
                continue
            # Inside a transparency group, fill/stroke opacity starts fresh at (1.0, 1.0); outer CA
            # does not suppress stroked content inside the group.
            entry_state = (caller_tr, 1.0, 1.0)
        else:
            entry_state = caller_state
        form_calls.append((instr_idx, name, entry_state, xobj))

    if not form_calls:
        filtered = [ins for idx, ins in enumerate(kept) if idx not in dropped_indices] if dropped_indices else kept
        return pikepdf.unparse_content_stream(filtered), None
    if depth >= 8:
        raise _UnsafeMixedTextBlock("form XObject nesting exceeds maximum depth")

    new_res = Dictionary(effective_res)
    new_xobjs = Dictionary(raw_xobjs)
    used_keys = {str(k).lstrip("/") for k in new_xobjs}

    states_per_name: dict[str, set[tuple[int, float, float]]] = {}
    for _, name, entry_state, _ in form_calls:
        states_per_name.setdefault(name, set()).add(entry_state)

    cloned_cache: dict[tuple[str, tuple[int, float, float]], tuple[str, Stream]] = {}
    for instr_idx, name, entry_state, xobj in form_calls:
        cache_key = (name, entry_state)
        if cache_key not in cloned_cache:
            objgen = xobj.objgen
            if objgen != (0, 0) and objgen in ancestors:
                raise _UnsafeMixedTextBlock("cyclic form XObject reference")
            next_ancestors = ancestors | ({objgen} if objgen != (0, 0) else set())
            form_bytes, form_res = _strip_stream_and_forms(
                out,
                xobj,
                xobj.get(Name.Resources),
                initial_state=entry_state,
                depth=depth + 1,
                ancestors=next_ancestors,
                inherited_resources=effective_res,
            )
            cloned_stream = _clone_form_xobject(out, xobj, form_bytes, form_res)
            if len(states_per_name[name]) == 1:
                target_key = name
            else:
                target_key = f"{name}_gs{entry_state[0]}"
                suffix = 1
                while target_key in used_keys:
                    target_key = f"{name}_gs{entry_state[0]}_{suffix}"
                    suffix += 1
                used_keys.add(target_key)
            new_xobjs[Name("/" + target_key)] = cloned_stream
            cloned_cache[cache_key] = (target_key, cloned_stream)

        target_key, _ = cloned_cache[cache_key]
        if target_key != name:
            kept[instr_idx] = ContentStreamInstruction([Name("/" + target_key)], Operator("Do"))

    filtered = [ins for idx, ins in enumerate(kept) if idx not in dropped_indices] if dropped_indices else kept
    new_res[Name.XObject] = new_xobjs
    return pikepdf.unparse_content_stream(filtered), new_res


def _runs_with_full_boxes(page: Page, scale: float) -> list[tuple[list[float], list[float], str]]:
    """Return ``(placement_box, full_detected_box, text)`` runs in rotated-image PDF points."""
    order = list(page.order) + [i for i in range(len(page.lines)) if i not in set(page.order)]
    heights = sorted(x.box[3] - x.box[1] for x in page.lines) or [10]
    band = 0.5 * heights[len(heights) // 2]
    runs: list[tuple[list[float], list[float], str]] = []
    for line in (page.lines[i] for i in order):
        if not line.visual:
            continue
        x0, y0, x1, y1 = line.box
        middle = (y0 + y1) / 2
        box = [
            x0 / scale,
            (middle - band / 2) / scale,
            x1 / scale,
            (middle + band / 2) / scale,
        ]
        full_box = [x0 / scale, y0 / scale, x1 / scale, y1 / scale]
        text = line.visual
        if text.endswith("-"):
            text = text[:-1] + "‐"
        runs.append((box, full_box, text))
    return runs


def _runs(page: Page, scale: float) -> list[tuple[list[float], str]]:
    """Return text runs in rotated-image pixel coordinates scaled to PDF points."""
    return [(box, text) for box, _full, text in _runs_with_full_boxes(page, scale)]


def _q_stack_balance(page: pikepdf.Page) -> tuple[int, int]:
    """Return ``(prepend_q, append_Q)`` counts that isolate existing page state before appending OCR."""
    depth = 0
    min_depth = 0
    with contextlib.suppress(pikepdf.PdfError, ValueError, TypeError):
        for instruction in pikepdf.parse_content_stream(page):
            op = str(instruction.operator)
            if op == "q":
                depth += 1
            elif op == "Q":
                depth -= 1
                min_depth = min(min_depth, depth)
    prepend_q = 1 + max(0, -min_depth)
    append_Q = prepend_q + depth
    return prepend_q, append_Q


def _allocate_font_key(page: pikepdf.Page, font, *, prefix: str = FONT_KEY) -> str:
    """Attach ``font`` under an unused ``/{prefix}*`` key without mutating shared font dictionaries."""
    raw_res = page.obj.get(Name.Resources)
    if raw_res is None:
        inherited = _inherited(page.obj, Name.Resources)
        resources = Dictionary(inherited) if inherited is not None else Dictionary()
    else:
        resources = Dictionary(raw_res)
    raw_fonts = resources.get(Name.Font)
    fonts = Dictionary(raw_fonts) if raw_fonts is not None else Dictionary()

    existing = {str(k).lstrip("/") for k in fonts}
    key = prefix
    suffix = 1
    while key in existing:
        key = f"{prefix}{suffix}"
        suffix += 1
    fonts[Name("/" + key)] = font
    resources[Name.Font] = fonts
    page.obj[Name.Resources] = resources
    return key


def _existing_font_keys(page: pikepdf.Page) -> set[str]:
    raw_res = page.obj.get(Name.Resources)
    if raw_res is None:
        raw_res = _inherited(page.obj, Name.Resources)
    if raw_res is None:
        return set()
    raw_fonts = raw_res.get(Name.Font)
    if raw_fonts is None:
        return set()
    return {str(k).lstrip("/") for k in raw_fonts}


def _next_font_key(used: set[str], prefix: str) -> str:
    key = prefix
    suffix = 1
    while key in used:
        key = f"{prefix}{suffix}"
        suffix += 1
    used.add(key)
    return key


# Advances are in thousandths of an em. A positive mark width keeps PDFKit
# from dropping the next glyph at the same position.
_BASE_ADVANCE = 500
_MARK_ADVANCE = 140
_SPACE_ADVANCE = 330
_MARKED_SPACE_ADVANCE = 160


@dataclass(slots=True)
class _Cluster:
    text: str
    marks: str
    width: int
    padding: int = 0
    mark_advance: int = _MARK_ADVANCE

    @property
    def rewind(self) -> int:
        return self.mark_advance * len(self.marks)

    @property
    def advance(self) -> int:
        return self.width + self.padding + self.rewind


def _line_geometry(box: list[float]) -> tuple[float, float, float]:
    x0, y0, x1, y1 = box
    height = y1 - y0
    return max(1.0, x1 - x0), max(1.0, height * 0.85), y1 - 0.15 * height


def _arabic_run(text: str) -> bool:
    return any(unicodedata.bidirectional(c) in ("AL", "AN") for c in text) and not any(
        ord(c) > 0xFFFF or unicodedata.category(c) == "Cf" or unicodedata.bidirectional(c) in ("L", "EN") for c in text
    )


def _marked_clusters(text: str) -> list[_Cluster] | None:
    """Plan placement in visual order, where a mark appears before its logical base.

    A cluster reserves room for marks of the letter to its right on the page.
    """
    # Reserve up to one CID per character. A single Identity-H string can
    # hold at most 32,767 two-byte codes.
    if len(text) > 32767 or not any(
        unicodedata.category(c) == "Mn" and unicodedata.name(c, "").startswith("ARABIC ") for c in text
    ):
        return None
    # Poppler can join a hyphen to the next word across repeated spaces.
    # Longer gaps can also cost PDFKit a mark on compressed lines.
    if "  -" in text or "-  " in text or "   " in text:
        return None
    clusters = []
    i = 0
    while i < len(text):
        # A separate minus can reverse a heading in MuPDF.
        if text.startswith(" -", i):
            base = " -"
        elif unicodedata.category(text[i]) == "Mn":
            base = ""
        else:
            base = text[i]
        i += len(base)
        start = i
        while i < len(text) and unicodedata.category(text[i]) == "Mn":
            i += 1
        marks = text[start:i]
        if len(marks) > 7:
            return None
        width = _BASE_ADVANCE * len(base)
        if not clusters and marks and base in ("", " "):
            # At the left edge PDF.js moves bare marks to the previous
            # line. Reuse a trailing space if present. Inside the line
            # Foxit needs separate glyphs for spaces and final marks.
            clusters.append(_Cluster(" " + marks, "", width + _MARK_ADVANCE * len(marks)))
            continue
        if base == " " and not marks:
            # Prefer a symmetric separator for readers that reverse whole
            # glyphs. A mark needs its own space or MuPDF selects the
            # hyphen with the word. Each consecutive hyphen needs one too.
            if clusters and clusters[-1].text == " -" and not clusters[-1].marks:
                clusters[-1].text += " "
                clusters[-1].width += _SPACE_ADVANCE
                continue
            width = _SPACE_ADVANCE
        clusters.append(_Cluster(base, marks, width))
    return clusters


def _fit_marked_clusters(clusters: list[_Cluster], stretch: float) -> bool:
    # PDFKit loses marks after wide spaces. Move part of the space into
    # the preceding advance, keeping its outline and the mark origins fixed.
    # Poppler still needs a gap of just over 0.03 em on compressed lines.
    space = max(_MARKED_SPACE_ADVANCE, math.ceil(32 / stretch))
    transfer = max(0, _BASE_ADVANCE - space)
    for i, c in enumerate(clusters):
        if not c.marks:
            continue
        if c.text == " " and i and not clusters[i - 1].marks:
            clusters[i - 1].padding = transfer
            c.width -= transfer

        # A half-em overlap split words in Poppler. At word boundaries
        # shorten the marks and return the excess to the space. MuPDF
        # ignores mark advances, so leaving a gap breaks its highlights.
        if c.text == " ":
            step = min(_MARK_ADVANCE, int(499 / (stretch * len(c.marks))))
            if not step:
                return False
            c.width += (_MARK_ADVANCE - step) * len(c.marks)
            c.mark_advance = step
        elif c.rewind * stretch >= 500:
            return False
    return True


def _upright_marked_ops(
    box: list[float],
    text: str,
    visible_box: list[float],
    get_font: Callable[[int], tuple[str, _VarWidthFontBuilder]],
) -> str | None:
    clusters = _marked_clusters(text)
    if not clusters:
        return None
    span, size, baseline = _line_geometry(box)
    total = sum(c.advance for c in clusters)
    unit = span / total
    stretch = 1000 * unit / size
    if not _fit_marked_clusters(clusters, stretch):
        return None

    font_key, font = get_font(len(text))
    x, y = _view_to_user_point(box[0], baseline, visible_box, 0)
    ops = [f"/{font_key} {size:.3f} Tf"]
    after_marked_space = False
    last_scale = None
    origin = 0
    offset = 0
    codes = []
    for i, c in enumerate(clusters):
        codes.append(f"{font.add(c.text, c.width, c.advance):04X}")
        offset += c.advance
        if c.marks:
            codes.append(f"> {c.rewind} <")
            # Overlap the two 2-unit insets so PDFium keeps sparse text
            # horizontal. Distinct outlines within a stack prevent PDFKit
            # from dropping a mark as a duplicate. Advances stay unchanged.
            for index, mark in enumerate(c.marks):
                codes.append(f"{font.add(mark, c.mark_advance + 6 + index, c.mark_advance):04X}")
        next_space = i + 1 < len(clusters) and clusters[i + 1].text == " "
        if not c.marks and offset < total and not (after_marked_space and next_space):
            continue

        # PDF.js infers a space at 0.102 em. Keep ordinary spaces just
        # above it (330 × 32%), but the skipped space and marks below it
        # (at most (500 + 7 × 140) × 5%). Compensate in Tm so the physical
        # positions and selection widths stay unchanged.
        scale = 5 if after_marked_space else 32
        if scale != last_scale:
            ops.append(f"{scale} Tz")
            last_scale = scale
        matrix_x = 100 * stretch / scale
        ops.append(f"{matrix_x:.6f} 0 0 1 {x + unit * origin:.4f} {y:.4f} Tm [<{''.join(codes)}>] TJ")
        codes.clear()
        origin = offset

        # Two actual spaces clear PDF.js's pending word break. Keep
        # their full gap so the reader can still separate the words.
        repeated = i > 0 and clusters[i - 1].text == " " and not clusters[i - 1].marks
        after_marked_space = c.text == " " and bool(c.marks) and not repeated and not next_space
    return " ".join(ops)


def _add_text_layer(
    pdf: pikepdf.Pdf,
    page: pikepdf.Page,
    runs: list[tuple[list[float], str]],
    visible_box: list[float],
    rotation: int = 0,
    font=None,
    *,
    pdf_rotation: int = 0,
    prefix_runs: Sequence[
        tuple[list[float], str]
        | tuple[list[float], str, tuple[float, float, float, float]]
        | tuple[
            list[float],
            str,
            tuple[float, float, float, float],
            tuple[_GlyphSlotInput, ...] | None,
        ]
    ] = (),
):
    font_key = None
    page_fgl_codes: set[int] = set()

    def _plain_font_for(text: str) -> str:
        nonlocal font, font_key
        if font_key is None:
            font = font or _glyphless_font(pdf)
            font_key = _allocate_font_key(page, font)
        for (code,) in struct.iter_unpack(">H", text.encode("utf-16-be")):
            if 0x0001 <= code <= 0xFFFD and not (0xD800 <= code <= 0xDFFF):
                page_fgl_codes.add(code)
        return font_key

    used_keys = _existing_font_keys(page)
    var_builders: list[tuple[str, _VarWidthFontBuilder]] = []

    def _get_var_builder(needed: int) -> tuple[str, _VarWidthFontBuilder]:
        if var_builders and var_builders[-1][1].can_fit(needed):
            return var_builders[-1]
        key = _next_font_key(used_keys, "FVW")
        builder = _VarWidthFontBuilder()
        var_builders.append((key, builder))
        return key, builder

    prepend_q, append_Q = _q_stack_balance(page)
    page.contents_add(Stream(pdf, (b"q\n" * prepend_q)), prepend=True)
    header = ("Q\n" * append_Q) + "q\n0 Tc 0 Tw 0 Ts 100 Tz\n"
    prefix_parts: list[str] = []
    for item in prefix_runs:
        if len(item) == 4:
            box, text, basis, glyph_slots = item
            if glyph_slots and len(glyph_slots) >= 2:
                vkey, vbuilder = _get_var_builder(len(glyph_slots))
                prefix_parts.append(
                    _run_oriented(
                        box,
                        text,
                        visible_box,
                        basis,
                        font_key=vkey,
                        glyph_slots=glyph_slots,
                        var_builder=vbuilder,
                    )
                )
            else:
                prefix_parts.append(_run_oriented(box, text, visible_box, basis, font_key=_plain_font_for(text)))
        elif len(item) == 3:
            box, text, basis = item
            prefix_parts.append(_run_oriented(box, text, visible_box, basis, font_key=_plain_font_for(text)))
        else:
            box, text = item
            prefix_parts.append(f"BT 3 Tr {_line_ops(box, text, visible_box, 0, _plain_font_for(text), 0)} ET\n")

    def eligible(run: tuple[list[float], str]) -> bool:
        # Preserve the existing selection geometry on rotated baselines.
        return not (rotation or pdf_rotation) and _arabic_run(run[1])

    body = []
    for rtl, lines in groupby(runs, key=eligible):
        parts = []
        marked = False
        for box, text in lines:
            ops = _upright_marked_ops(box, text, visible_box, _get_var_builder) if rtl else None
            if ops is None:
                ops = _line_ops(box, text, visible_box, rotation, _plain_font_for(text), pdf_rotation)
            else:
                marked = True
            parts.append(ops)
        # BT resets MuPDF's direction to LTR. Share one text object across
        # consecutive Arabic lines to keep leading neutrals on the RTL side.
        if marked:
            parts = ["\n".join(parts)]
        body.extend(f"BT 3 Tr {ops} ET\n" for ops in parts)

    if var_builders:
        raw_res = page.obj.get(Name.Resources)
        if raw_res is None:
            inherited = _inherited(page.obj, Name.Resources)
            resources = Dictionary(inherited) if inherited is not None else Dictionary()
        else:
            resources = Dictionary(raw_res)
        raw_fonts = resources.get(Name.Font)
        fonts = Dictionary(raw_fonts) if raw_fonts is not None else Dictionary()
        for vkey, vbuilder in var_builders:
            fonts[Name("/" + vkey)] = vbuilder.build_pdf_font(pdf)
        resources[Name.Font] = fonts
        page.obj[Name.Resources] = resources
    if font is not None and page_fgl_codes:
        _extend_fgl_tounicode(pdf, font, page_fgl_codes)
    content = (header + "".join(prefix_parts) + "".join(body) + "Q\n").encode()
    page.contents_add(Stream(pdf, content), prepend=False)
    return font


def _view_to_user_point(ix: float, iy: float, visible_box: list[float], pdf_rotation: int) -> tuple[float, float]:
    vx0, vy0, vx1, vy1 = visible_box
    if pdf_rotation == 90:
        return vx0 + iy, vy0 + ix
    if pdf_rotation == 180:
        return vx1 - ix, vy0 + iy
    if pdf_rotation == 270:
        return vx1 - iy, vy1 - ix
    return vx0 + ix, vy1 - iy


def _view_to_user_vec(dx: float, dy: float, pdf_rotation: int) -> tuple[float, float]:
    if pdf_rotation == 90:
        return dy, dx
    if pdf_rotation == 180:
        return -dx, dy
    if pdf_rotation == 270:
        return -dy, -dx
    return dx, -dy


def _visible_text_boxes(pdf_path: str, page_index: int) -> list[tuple[float, float, float, float]]:
    """Return page user-space bounding boxes of existing visible text objects on ``pdf_path[page_index]``."""
    import pypdfium2 as pdfium

    from .source import _visible_text_stats

    doc = pdfium.PdfDocument(pdf_path)
    try:
        _, boxes = _visible_text_stats(doc[page_index])
        return boxes
    finally:
        doc.close()


def _visible_text_runs_for_raster(
    pdf_path: str,
    page_index: int,
) -> tuple[
    list[
        tuple[
            list[float],
            str,
            tuple[float, float, float, float],
            tuple[_GlyphSlot, ...] | None,
        ]
    ],
    list[tuple[float, float, float, float]],
]:
    """Return ``(positioned_view_runs, dst_user_boxes)`` for verified visible native text on a PDF page."""
    import pypdfium2 as pdfium

    from .source import _visible_text_runs_positioned

    doc = pdfium.PdfDocument(pdf_path)
    try:
        return _visible_text_runs_positioned(doc[page_index])
    finally:
        doc.close()


def _ocr_point_to_user(
    cx: float,
    cy: float,
    visible_box: list[float],
    rotation: int,
    pdf_rotation: int,
) -> tuple[float, float]:
    """Map a single OCR-image PDF point ``(cx, cy)`` into page user space."""
    vx0, vy0, vx1, vy1 = visible_box
    vw, vh = vx1 - vx0, vy1 - vy0
    view_w, view_h = (vh, vw) if pdf_rotation in (90, 270) else (vw, vh)
    if rotation == 90:
        ix, iy = view_w - cy, cx
    elif rotation == 270:
        ix, iy = cy, view_h - cx
    else:
        ix, iy = cx, cy
    return _view_to_user_point(ix, iy, visible_box, pdf_rotation)


def _run_user_box(
    box: list[float],
    visible_box: list[float],
    rotation: int,
    pdf_rotation: int,
) -> tuple[float, float, float, float]:
    """Map an OCR run box (in rotated-image PDF points) to its user-space bounding box."""
    x0, y0, x1, y1 = box
    user_pts = [
        _ocr_point_to_user(cx, cy, visible_box, rotation, pdf_rotation)
        for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    xs = [p[0] for p in user_pts]
    ys = [p[1] for p in user_pts]
    return min(xs), min(ys), max(xs), max(ys)


def _user_rect_to_view_box(
    rect: tuple[float, float, float, float],
    visible_box: list[float],
    pdf_rotation: int,
) -> tuple[float, float, float, float]:
    """Invert ``_view_to_user_point`` to map a user-space rect into top-down rendered view points."""
    ux0, uy0, ux1, uy1 = rect
    vx0, vy0, vx1, vy1 = visible_box
    xs: list[float] = []
    ys: list[float] = []
    for ux, uy in ((ux0, uy0), (ux0, uy1), (ux1, uy0), (ux1, uy1)):
        if pdf_rotation == 90:
            ix, iy = uy - vy0, ux - vx0
        elif pdf_rotation == 180:
            ix, iy = vx1 - ux, uy - vy0
        elif pdf_rotation == 270:
            ix, iy = vy1 - uy, vx1 - ux
        else:
            ix, iy = ux - vx0, vy1 - uy
        xs.append(ix)
        ys.append(iy)
    return min(xs), min(ys), max(xs), max(ys)


def _strip_cross_piercing_strokes(
    mask,
    *,
    core_lo: int = 0,
    core_hi: int | None = None,
    min_ext_px: int = 0,
    max_rule_width_px: int = 8,
):
    """Clear narrow straight single-run ruling lines that extend past both edges of the core letter band."""
    h, w = mask.shape
    c_hi = h if core_hi is None else min(h, core_hi)
    c_lo = max(0, min(h - 1, core_lo))
    if c_hi - c_lo < 2 or not mask[c_lo].any() or not mask[c_hi - 1].any():
        return mask
    out = mask.copy()
    visited = [[False] * w for _ in range(h)]
    rows = mask.tolist()
    for start_c in range(w):
        if not rows[c_lo][start_c] or visited[c_lo][start_c]:
            continue
        stack = [(c_lo, start_c)]
        visited[c_lo][start_c] = True
        comp = [(c_lo, start_c)]
        r_min = c_lo
        r_max = c_lo
        while stack:
            r, c = stack.pop()
            if r < r_min:
                r_min = r
            if r > r_max:
                r_max = r
            r_lo = max(0, r - 1)
            r_hi = min(h, r + 2)
            c_lo_n = max(0, c - 1)
            c_hi_n = min(w, c + 2)
            for nr in range(r_lo, r_hi):
                row_nr = rows[nr]
                vis_nr = visited[nr]
                for nc in range(c_lo_n, c_hi_n):
                    if row_nr[nc] and not vis_nr[nc]:
                        vis_nr[nc] = True
                        stack.append((nr, nc))
                        comp.append((nr, nc))
        if c_lo - r_min < min_ext_px or r_max - (c_hi - 1) < min_ext_px:
            continue
        span_h = r_max - r_min + 1
        row_bounds: dict[int, list[int]] = {}
        for r, c in comp:
            b = row_bounds.get(r)
            if b is None:
                row_bounds[r] = [c, c, 1]
            else:
                if c < b[0]:
                    b[0] = c
                if c > b[1]:
                    b[1] = c
                b[2] += 1
        if len(row_bounds) < span_h:
            continue
        spans: list[int] = []
        mids: list[float] = []
        single_run_rows = 0
        for r in range(r_min, r_max + 1):
            c0, c1, cnt = row_bounds[r]
            span = c1 - c0 + 1
            spans.append(span)
            mids.append(0.5 * (c0 + c1))
            if cnt == span:
                single_run_rows += 1
        if single_run_rows < int(0.95 * span_h):
            continue
        max_span = max(spans)
        med_span = sorted(spans)[span_h // 2]
        if max_span > max_rule_width_px or max_span > max(med_span + 3, int(round(1.8 * med_span))):
            continue
        m_top = mids[0]
        m_bot = mids[-1]
        max_dev = max(2.0, 0.5 * med_span)
        denom = float(span_h - 1)
        if any(abs(mids[k] - (m_top + (m_bot - m_top) * (k / denom))) > max_dev for k in range(span_h)):
            continue
        for r, c in comp:
            out[r, c] = False
    return out


def _make_gap_ink_checker(
    pdf_path: str,
    page_index: int,
    visible_box: list[float],
    pdf_rotation: int,
) -> Callable[[tuple[float, float, float, float], bool], bool]:
    """Return a lazy predicate checking whether a native-text gap contains scanned foreground ink."""
    cache: dict[str, object] = {}

    def _has_ink(gap_rect: tuple[float, float, float, float], horizontal: bool) -> bool:
        import numpy as np

        gray = cache.get("gray")
        if gray is None:
            import pypdfium2 as pdfium
            from pypdfium2 import raw as pdfium_c

            doc = pdfium.PdfDocument(pdf_path)
            try:
                pg = doc[page_index]
                vw, vh = pg.get_size()
                render_scale = min(2.0, 2200.0 / max(1.0, float(vw), float(vh)))
                # Remove top-level native text objects so overhanging stems/serifs do not trigger false ink.
                for idx in range(pdfium_c.FPDFPage_CountObjects(pg) - 1, -1, -1):
                    obj = pdfium_c.FPDFPage_GetObject(pg, idx)
                    if pdfium_c.FPDFPageObj_GetType(obj) == pdfium_c.FPDF_PAGEOBJ_TEXT:
                        pdfium_c.FPDFPage_RemoveObject(pg, obj)
                        pdfium_c.FPDFPageObj_Destroy(obj)
                gray = np.asarray(
                    pg.render(scale=render_scale, grayscale=True).to_pil().convert("L"),
                    dtype=np.uint8,
                )
            finally:
                doc.close()
            cache["gray"] = gray
            cache["scale"] = render_scale

        assert isinstance(gray, np.ndarray)
        render_scale = float(cache["scale"])  # type: ignore[arg-type]
        h_img, w_img = gray.shape
        vx0, vy0, vx1, vy1 = _user_rect_to_view_box(gap_rect, visible_box, pdf_rotation)
        view_horiz = horizontal if pdf_rotation in (0, 180) else not horizontal
        if view_horiz:
            span = vx1 - vx0
            inset = min(3.0 / max(render_scale, 1e-6), 0.15 * span)
            vx0, vx1 = vx0 + inset, vx1 - inset
        else:
            span = vy1 - vy0
            inset = min(3.0 / max(render_scale, 1e-6), 0.15 * span)
            vy0, vy1 = vy0 + inset, vy1 - inset
        px0 = max(0, min(w_img, int(round(vx0 * render_scale))))
        py0 = max(0, min(h_img, int(round(vy0 * render_scale))))
        px1 = max(px0, min(w_img, int(round(vx1 * render_scale))))
        py1 = max(py0, min(h_img, int(round(vy1 * render_scale))))
        if px1 - px0 < 2 or py1 - py0 < 2:
            return False
        cross_pad = max(2, int(round(3.0 * render_scale)))
        along_pad = max(2, int(round(3.0 * render_scale)))
        cross_span = (vy1 - vy0) if view_horiz else (vx1 - vx0)
        light_pad = max(cross_pad, int(round(max(12.0, 0.35 * cross_span) * render_scale)))
        rule_pad = light_pad
        if view_horiz:
            ry0 = max(0, py0 - rule_pad)
            ry1 = min(h_img, py1 + rule_pad)
            ly0 = max(0, py0 - light_pad)
            ly1 = min(h_img, py1 + light_pad)
            ex0 = max(0, px0 - along_pad)
            ex1 = min(w_img, px1 + along_pad)
            rule_ext = gray[ry0:ry1, ex0:ex1].astype(np.int16)
            light_ext = gray[ly0:ly1, ex0:ex1].astype(np.int16)
            rule_off = ry0 - ly0
            core_y0, core_y1 = py0 - ry0, py1 - ry0
            core_x0, core_x1 = px0 - ex0, px1 - ex0
            axis_along, axis_cross = 1, 0
        else:
            ey0 = max(0, py0 - along_pad)
            ey1 = min(h_img, py1 + along_pad)
            rx0 = max(0, px0 - rule_pad)
            rx1 = min(w_img, px1 + rule_pad)
            lx0 = max(0, px0 - light_pad)
            lx1 = min(w_img, px1 + light_pad)
            rule_ext = gray[ey0:ey1, rx0:rx1].astype(np.int16)
            light_ext = gray[ey0:ey1, lx0:lx1].astype(np.int16)
            rule_off = rx0 - lx0
            core_y0, core_y1 = py0 - ey0, py1 - ey0
            core_x0, core_x1 = px0 - rx0, px1 - rx0
            axis_along, axis_cross = 0, 1
        # Detect localized foreground strokes along the reading axis (dark valleys or 2D-enclosed light
        # ridges on darker backgrounds) so uniform highlights, one-sided highlight edges, and bright paper
        # gaps between separate highlights never look like scanned ink.
        left_max = np.maximum.accumulate(rule_ext, axis=axis_along)
        right_max = np.flip(np.maximum.accumulate(np.flip(rule_ext, axis=axis_along), axis=axis_along), axis=axis_along)
        dark_valley = (np.minimum(left_max, right_max) - rule_ext) >= 40
        left_min = np.minimum.accumulate(light_ext, axis=axis_along)
        right_min = np.flip(
            np.minimum.accumulate(np.flip(light_ext, axis=axis_along), axis=axis_along),
            axis=axis_along,
        )
        light_along_bg = np.maximum(left_min, right_min)
        hi = int(light_ext.max())
        in_band = (light_along_bg <= hi - 40) | (light_ext <= hi - 40)
        work = light_ext if axis_cross == 0 else light_ext.T
        band = (in_band if axis_cross == 0 else in_band.T).copy()
        along_bg_w = light_along_bg if axis_cross == 0 else light_along_bg.T
        core_a0, core_a1 = (core_x0, core_x1) if axis_cross == 0 else (core_y0, core_y1)
        # Exclude full-width darker horizontal border rules (and their 1-px anti-aliased edge) from
        # enclosing a blank white paper gap between separate highlights.
        band_rows = band.any(axis=1)
        n_rows = work.shape[0]
        r = 0
        while r < n_rows:
            if not band_rows[r]:
                r += 1
                continue
            r0 = r
            while r < n_rows and band_rows[r]:
                r += 1
            r1 = r
            seg_bg = along_bg_w[r0:r1, core_a0:core_a1]
            dark_bg = seg_bg[seg_bg <= hi - 40]
            if dark_bg.size == 0:
                continue
            band_bg = int(np.percentile(dark_bg, 80))
            border_rows = np.array([int(work[k].max()) <= band_bg - 30 for k in range(r0, r1)], dtype=bool)
            if border_rows.any():
                expanded = border_rows.copy()
                seg_len = r1 - r0
                for j in range(seg_len):
                    if not border_rows[j]:
                        near_border = (j > 0 and border_rows[j - 1]) or (j + 1 < seg_len and border_rows[j + 1])
                        if near_border and int(along_bg_w[r0 + j, core_a0:core_a1].max()) <= band_bg - 15:
                            expanded[j] = True
                band[r0:r1][expanded] = False
        top_min_full = np.full_like(work, hi)
        cur = np.full(work.shape[1], hi, dtype=work.dtype)
        for i in range(work.shape[0]):
            cur = np.where(band[i], np.minimum(cur, work[i]), hi)
            top_min_full[i] = cur
        bot_min_full = np.full_like(work, hi)
        cur = np.full(work.shape[1], hi, dtype=work.dtype)
        for i in range(work.shape[0] - 1, -1, -1):
            cur = np.where(band[i], np.minimum(cur, work[i]), hi)
            bot_min_full[i] = cur
        rule_cross_len = rule_ext.shape[axis_cross]
        top_min = top_min_full[rule_off : rule_off + rule_cross_len]
        bot_min = bot_min_full[rule_off : rule_off + rule_cross_len]
        if axis_cross != 0:
            top_min = top_min.T
            bot_min = bot_min.T
            along_bg = light_along_bg[:, rule_off : rule_off + rule_cross_len]
        else:
            along_bg = light_along_bg[rule_off : rule_off + rule_cross_len, :]
        along_light = (rule_ext - along_bg) >= 40
        light_ridge = along_light & ((rule_ext - np.maximum(top_min, bot_min)) >= 40)
        rule_ink = dark_valley | light_ridge
        # Ignore narrow straight vertical/slanted ruling lines that continue past both sides of the letter band.
        core_cross_lo = core_y0 if view_horiz else core_x0
        core_cross_hi = core_y1 if view_horiz else core_x1
        rule_min_ext = max(2, int(round(2.5 * render_scale)))
        if core_cross_lo >= rule_min_ext and (rule_cross_len - core_cross_hi) >= rule_min_ext:
            ink_w = rule_ink if axis_cross == 0 else rule_ink.T
            ink_w = _strip_cross_piercing_strokes(
                ink_w,
                core_lo=core_cross_lo,
                core_hi=core_cross_hi,
                min_ext_px=rule_min_ext,
                max_rule_width_px=max(8, int(round(4.5 * render_scale)) + 2),
            )
            rule_ink = ink_w if axis_cross == 0 else ink_w.T
        ink = rule_ink[core_y0:core_y1, core_x0:core_x1]
        ink_count = int(ink.sum())
        if ink_count < 8 or float(ink.mean()) < 0.03:
            return False
        cross_cov = float(ink.any(axis=axis_along).mean())
        return cross_cov >= 0.25

    return _has_ink


def _overlaps_visible_text(
    box: list[float],
    visible_box: list[float],
    rotation: int,
    pdf_rotation: int,
    existing_boxes: list[tuple[float, float, float, float]],
    *,
    gap_has_ink: Callable[[tuple[float, float, float, float], bool], bool] | None = None,
    full_box: list[float] | None = None,
) -> bool:
    """Return True when ``box`` overlaps existing visible PDF text strongly enough to avoid duplication."""
    from .source import _rect_union_area

    rx0, ry0, rx1, ry1 = _run_user_box(box, visible_box, rotation, pdf_rotation)
    run_area = (rx1 - rx0) * (ry1 - ry0)
    if run_area <= 0:
        return False
    pad = 2.0
    clipped: list[tuple[float, float, float, float]] = []
    unpadded: list[tuple[float, float, float, float]] = []
    for tx0, ty0, tx1, ty1 in existing_boxes:
        ix0, iy0 = max(rx0, tx0 - pad), max(ry0, ty0 - pad)
        ix1, iy1 = min(rx1, tx1 + pad), min(ry1, ty1 + pad)
        if ix1 > ix0 and iy1 > iy0:
            clipped.append((ix0, iy0, ix1, iy1))
        ux0, uy0 = max(rx0, tx0), max(ry0, ty0)
        ux1, uy1 = min(rx1, tx1), min(ry1, ty1)
        if ux1 > ux0 and uy1 > uy0:
            unpadded.append((ux0, uy0, ux1, uy1))
    if not clipped:
        return False

    horizontal = ((rotation + pdf_rotation) % 180) == 0
    line_len = (rx1 - rx0) if horizontal else (ry1 - ry0)
    line_ht = (ry1 - ry0) if horizontal else (rx1 - rx0)
    aligned: list[tuple[float, float, float, float]] = []
    for tx0, ty0, tx1, ty1 in existing_boxes:
        ux0, ux1 = max(rx0, tx0), min(rx1, tx1)
        uy0, uy1 = max(ry0, ty0), min(ry1, ty1)
        if ux1 <= ux0 or uy1 <= uy0:
            continue
        cross = (uy1 - uy0) if horizontal else (ux1 - ux0)
        if cross >= 0.4 * line_ht:
            if horizontal:
                aligned.append((ux0, ux1, ty0, ty1))
            else:
                aligned.append((uy0, uy1, tx0, tx1))

    merged: list[tuple[float, float, float, float]] = []
    if aligned:
        aligned.sort()
        merged.append(aligned[0])
        for a, b, c0, c1 in aligned[1:]:
            pa, pb, pc0, pc1 = merged[-1]
            if a <= pb:
                merged[-1] = (pa, max(pb, b), min(pc0, c0), max(pc1, c1))
            else:
                merged.append((a, b, c0, c1))
    native_hts = sorted(c1 - c0 for _, _, c0, c1 in aligned)
    ref_ht = max(line_ht, native_hts[len(native_hts) // 2]) if native_hts else line_ht

    def _has_intervening_scan_ink() -> bool:
        if gap_has_ink is None or len(merged) < 2:
            return False
        for prv, nxt in zip(merged, merged[1:]):
            if nxt[0] - prv[1] > 2.0:
                gc0 = min(prv[2], nxt[2])
                gc1 = max(prv[3], nxt[3])
                gap_rect = (prv[1], gc0, nxt[0], gc1) if horizontal else (gc0, prv[1], gc1, nxt[0])
                if gap_has_ink(gap_rect, horizontal):
                    return True
        return False

    def _margin_has_scan_ink(m0: float, m1: float, c0: float, c1: float, step_w: float) -> bool:
        if gap_has_ink is None or m1 - m0 <= 2.0:
            return False
        win = max(step_w, 12.0)
        if m1 - m0 <= win * 1.25:
            rect = (m0, c0, m1, c1) if horizontal else (c0, m0, c1, m1)
            return gap_has_ink(rect, horizontal)
        pos = m0
        stride = max(6.0, 0.5 * win)
        while pos < m1 - 2.0:
            hi_pos = min(m1, pos + win)
            rect = (pos, c0, hi_pos, c1) if horizontal else (c0, pos, c1, hi_pos)
            if gap_has_ink(rect, horizontal):
                return True
            if hi_pos >= m1:
                break
            pos += stride
        return False

    def _has_outer_margin_scan_ink() -> bool:
        if gap_has_ink is None:
            return False
        if merged:
            cov_lo, cov_hi = merged[0][0], merged[-1][1]
        elif unpadded:
            cov_lo = min(u[0] if horizontal else u[1] for u in unpadded)
            cov_hi = max(u[2] if horizontal else u[3] for u in unpadded)
        else:
            return False
        run_lo, run_hi = (rx0, rx1) if horizontal else (ry0, ry1)
        run_c0, run_c1 = (ry0, ry1) if horizontal else (rx0, rx1)
        native_c0 = min(run_c0, *(m[2] for m in merged)) if merged else run_c0
        native_c1 = max(run_c1, *(m[3] for m in merged)) if merged else run_c1
        bands: list[tuple[float, float]] = [(native_c0, native_c1)]
        if full_box is not None:
            fx0, fy0, fx1, fy1 = _run_user_box(full_box, visible_box, rotation, pdf_rotation)
            fc0, fc1 = (fy0, fy1) if horizontal else (fx0, fx1)
            full_c = (min(native_c0, fc0), max(native_c1, fc1))
            if full_c != (native_c0, native_c1):
                bands.append(full_c)
        return any(
            _margin_has_scan_ink(run_lo, cov_lo, c0, c1, ref_ht) or _margin_has_scan_ink(cov_hi, run_hi, c0, c1, ref_ht)
            for c0, c1 in bands
        )

    # Require genuine unpadded overlap and blank intervening/outer regions before applying the area shortcut so
    # small scanned digits between or beside native glyphs are not suppressed.
    if _rect_union_area(clipped) >= 0.4 * run_area and _rect_union_area(unpadded) >= 0.15 * run_area:
        return not (_has_intervening_scan_ink() or _has_outer_margin_scan_ink())

    # Thin or wide-tracked native labels (e.g. "I I I", "111", "I I") split into narrow tight boxes whose
    # summed area can fall below 40% of the OCR strip even though aligned native glyphs span the full line.
    # A uniform highlight can also widen the detected OCR box beyond the native span without adding ink.
    if len(aligned) >= 2:
        span = merged[-1][1] - merged[0][0]
        max_gap = max((nxt[0] - prv[1] for prv, nxt in zip(merged, merged[1:])), default=0.0)
        if max_gap <= 1.2 * ref_ht:
            if span >= 0.65 * line_len:
                return not (_has_intervening_scan_ink() or _has_outer_margin_scan_ink())
            if (
                gap_has_ink is not None
                and span >= 0.25 * line_len
                and not (_has_intervening_scan_ink() or _has_outer_margin_scan_ink())
            ):
                return True
    return False


def _strip_matching_native_edge(ocr_text: str, native_text: str, *, from_start: bool) -> tuple[str, bool] | None:
    """Strip an agreeing native prefix or suffix (ignoring whitespace) from ``ocr_text``.

    Returns ``(remainder, had_separator_space)`` or ``None`` when the edge does not match.
    """
    norm_native = "".join(ch for ch in native_text if not ch.isspace())
    if not norm_native:
        return None
    if from_start:
        j = 0
        end_idx = 0
        for idx, ch in enumerate(ocr_text):
            if ch.isspace():
                continue
            if j < len(norm_native) and ch == norm_native[j]:
                j += 1
                end_idx = idx + 1
                if j == len(norm_native):
                    break
            else:
                return None
        if j != len(norm_native):
            return None
        raw_rest = ocr_text[end_idx:]
        rest = raw_rest.strip()
        if not rest:
            return None
        return rest, bool(raw_rest) and raw_rest[0].isspace()
    j = len(norm_native) - 1
    start_idx = len(ocr_text)
    for idx in range(len(ocr_text) - 1, -1, -1):
        ch = ocr_text[idx]
        if ch.isspace():
            continue
        if j >= 0 and ch == norm_native[j]:
            j -= 1
            start_idx = idx
            if j < 0:
                break
        else:
            return None
    if j >= 0:
        return None
    raw_rest = ocr_text[:start_idx]
    rest = raw_rest.strip()
    if not rest:
        return None
    return rest, bool(raw_rest) and raw_rest[-1].isspace()


def _split_matching_native_interior(ocr_text: str, native_text: str) -> tuple[str, bool, str, bool] | None:
    """Split ``ocr_text`` around a unique agreeing interior ``native_text`` match (ignoring whitespace)."""
    norm_native = "".join(ch for ch in native_text if not ch.isspace())
    if not norm_native:
        return None
    nonspace_idx: list[int] = []
    nonspace_chars: list[str] = []
    for idx, ch in enumerate(ocr_text):
        if not ch.isspace():
            nonspace_idx.append(idx)
            nonspace_chars.append(ch)
    norm_ocr = "".join(nonspace_chars)
    nlen = len(norm_native)
    if len(norm_ocr) <= nlen + 1:
        return None
    hits: list[int] = []
    start = 1
    end_limit = len(norm_ocr) - 1
    while start + nlen <= end_limit:
        pos = norm_ocr.find(norm_native, start, end_limit)
        if pos < 0:
            break
        hits.append(pos)
        start = pos + 1
    if len(hits) != 1:
        return None
    pos = hits[0]
    match_start = nonspace_idx[pos]
    match_end = nonspace_idx[pos + nlen - 1] + 1
    raw_left = ocr_text[:match_start]
    raw_right = ocr_text[match_end:]
    left_rest = raw_left.strip()
    right_rest = raw_right.strip()
    if not left_rest or not right_rest:
        return None
    left_had_space = bool(raw_left) and raw_left[-1].isspace()
    right_had_space = bool(raw_right) and raw_right[0].isspace()
    return left_rest, left_had_space, right_rest, right_had_space


def _trim_covered_ocr_run(
    box: list[float],
    text: str,
    visible_box: list[float],
    rotation: int,
    pdf_rotation: int,
    existing_boxes: list[tuple[float, float, float, float]],
    native_spans: Sequence[tuple[tuple[float, float, float, float], str]],
    *,
    gap_has_ink: Callable[[tuple[float, float, float, float], bool], bool] | None = None,
    full_box: list[float] | None = None,
) -> list[tuple[list[float], str]]:
    """Trim an OCR run to its uncovered outer margin(s) when native text already covers and matches the rest."""
    if gap_has_ink is None or not native_spans or not existing_boxes:
        return [(box, text)]
    rx0, ry0, rx1, ry1 = _run_user_box(box, visible_box, rotation, pdf_rotation)
    if rx1 <= rx0 or ry1 <= ry0:
        return [(box, text)]
    horizontal = ((rotation + pdf_rotation) % 180) == 0
    line_ht = (ry1 - ry0) if horizontal else (rx1 - rx0)
    aligned: list[tuple[float, float, float, float]] = []
    for tx0, ty0, tx1, ty1 in existing_boxes:
        ux0, ux1 = max(rx0, tx0), min(rx1, tx1)
        uy0, uy1 = max(ry0, ty0), min(ry1, ty1)
        if ux1 <= ux0 or uy1 <= uy0:
            continue
        cross = (uy1 - uy0) if horizontal else (ux1 - ux0)
        if cross >= 0.4 * line_ht:
            aligned.append((ux0, ux1, ty0, ty1) if horizontal else (uy0, uy1, tx0, tx1))
    if not aligned:
        return [(box, text)]
    aligned.sort()
    merged: list[tuple[float, float, float, float]] = [aligned[0]]
    for a, b, c0, c1 in aligned[1:]:
        pa, pb, pc0, pc1 = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b), min(pc0, c0), max(pc1, c1))
        else:
            merged.append((a, b, c0, c1))
    for prv, nxt in zip(merged, merged[1:]):
        if nxt[0] - prv[1] > 2.0:
            gc0, gc1 = min(prv[2], nxt[2]), max(prv[3], nxt[3])
            gap_rect = (prv[1], gc0, nxt[0], gc1) if horizontal else (gc0, prv[1], gc1, nxt[0])
            if gap_has_ink(gap_rect, horizontal):
                return [(box, text)]
    native_hts = sorted(c1 - c0 for _, _, c0, c1 in aligned)
    ref_ht = max(line_ht, native_hts[len(native_hts) // 2])
    cov_lo, cov_hi = merged[0][0], merged[-1][1]
    run_lo, run_hi = (rx0, rx1) if horizontal else (ry0, ry1)
    run_c0, run_c1 = (ry0, ry1) if horizontal else (rx0, rx1)
    native_c0 = min(run_c0, *(m[2] for m in merged))
    native_c1 = max(run_c1, *(m[3] for m in merged))
    margin_bands: list[tuple[float, float]] = [(native_c0, native_c1)]
    if full_box is not None:
        fx0, fy0, fx1, fy1 = _run_user_box(full_box, visible_box, rotation, pdf_rotation)
        fc0, fc1 = (fy0, fy1) if horizontal else (fx0, fx1)
        full_c = (min(native_c0, fc0), max(native_c1, fc1))
        if full_c != (native_c0, native_c1):
            margin_bands.append(full_c)

    def _margin_ink_in_band(m0: float, m1: float, c0: float, c1: float) -> bool:
        if m1 - m0 <= 2.0:
            return False
        win = max(ref_ht, 12.0)
        if m1 - m0 <= win * 1.25:
            rect = (m0, c0, m1, c1) if horizontal else (c0, m0, c1, m1)
            return gap_has_ink(rect, horizontal)
        pos = m0
        stride = max(6.0, 0.5 * win)
        while pos < m1 - 2.0:
            hi_pos = min(m1, pos + win)
            rect = (pos, c0, hi_pos, c1) if horizontal else (c0, pos, c1, hi_pos)
            if gap_has_ink(rect, horizontal):
                return True
            if hi_pos >= m1:
                break
            pos += stride
        return False

    def _margin_ink(m0: float, m1: float) -> bool:
        return any(_margin_ink_in_band(m0, m1, c0, c1) for c0, c1 in margin_bands)

    lo_ink = _margin_ink(run_lo, cov_lo)
    hi_ink = _margin_ink(cov_hi, run_hi)
    if not lo_ink and not hi_ink:
        return [(box, text)]

    bx0, by0, bx1, by1 = box
    mid_y = 0.5 * (by0 + by1)
    l_ux, l_uy = _ocr_point_to_user(bx0, mid_y, visible_box, rotation, pdf_rotation)
    r_ux, r_uy = _ocr_point_to_user(bx1, mid_y, visible_box, rotation, pdf_rotation)
    u_left = l_ux if horizontal else l_uy
    u_right = r_ux if horizontal else r_uy
    u_span = u_right - u_left
    if abs(u_span) < 1e-6:
        return [(box, text)]

    def _to_ocr_x(u: float) -> float:
        return bx0 + ((u - u_left) / u_span) * (bx1 - bx0)

    matched_native: list[tuple[float, str]] = []
    for nbox, ntext in native_spans:
        nx0, ny0, nx1, ny1 = nbox
        ux0, ux1 = max(rx0, nx0), min(rx1, nx1)
        uy0, uy1 = max(ry0, ny0), min(ry1, ny1)
        if ux1 <= ux0 or uy1 <= uy0:
            continue
        cross = (uy1 - uy0) if horizontal else (ux1 - ux0)
        if cross >= 0.4 * line_ht and ntext.strip():
            n_mid_u = 0.5 * (nx0 + nx1) if horizontal else 0.5 * (ny0 + ny1)
            matched_native.append((_to_ocr_x(n_mid_u), ntext.strip()))
    if not matched_native:
        return [(box, text)]
    matched_native.sort(key=lambda item: item[0])
    native_joined = " ".join(nt for _, nt in matched_native)

    c_ocr_lo, c_ocr_hi = sorted((_to_ocr_x(cov_lo), _to_ocr_x(cov_hi)))
    ocr_left_ink = lo_ink if u_left < u_right else hi_ink
    ocr_right_ink = hi_ink if u_left < u_right else lo_ink
    if ocr_right_ink and not ocr_left_ink:
        stripped = _strip_matching_native_edge(text, native_joined, from_start=True)
        if stripped is not None:
            trimmed, had_space = stripped
            avail = max(0.0, bx1 - c_ocr_hi)
            pad_sep = min(1.0, 0.25 * avail)
            new_bx0 = max(bx0, min(bx1 - 1.0, c_ocr_hi + pad_sep))
            if bx1 - new_bx0 >= 1.0:
                return [([new_bx0, by0, bx1, by1], f" {trimmed}" if had_space else trimmed)]
    elif ocr_left_ink and not ocr_right_ink:
        stripped = _strip_matching_native_edge(text, native_joined, from_start=False)
        if stripped is not None:
            trimmed, had_space = stripped
            avail = max(0.0, c_ocr_lo - bx0)
            pad_sep = min(1.0, 0.25 * avail)
            new_bx1 = min(bx1, max(bx0 + 1.0, c_ocr_lo - pad_sep))
            if new_bx1 - bx0 >= 1.0:
                return [([bx0, by0, new_bx1, by1], f"{trimmed} " if had_space else trimmed)]
    elif ocr_left_ink and ocr_right_ink:
        split_match = _split_matching_native_interior(text, native_joined)
        if split_match is not None:
            left_trimmed, left_space, right_trimmed, right_space = split_match
            avail_l = max(0.0, c_ocr_lo - bx0)
            avail_r = max(0.0, bx1 - c_ocr_hi)
            pad_l = min(1.0, 0.25 * avail_l)
            pad_r = min(1.0, 0.25 * avail_r)
            new_bx1 = min(bx1, max(bx0 + 1.0, c_ocr_lo - pad_l))
            new_bx0 = max(bx0, min(bx1 - 1.0, c_ocr_hi + pad_r))
            if new_bx1 - bx0 >= 1.0 and bx1 - new_bx0 >= 1.0:
                return [
                    ([bx0, by0, new_bx1, by1], f"{left_trimmed} " if left_space else left_trimmed),
                    ([new_bx0, by0, bx1, by1], f" {right_trimmed}" if right_space else right_trimmed),
                ]
    return [(box, text)]


def _slot_metrics(
    glyph_slots: Sequence[_GlyphSlotInput],
    t_shift: float,
    t_min: float,
    size: float,
) -> tuple[list[float], list[float], list[float]]:
    """Return per-slot ``(starts, glyf_widths, adv_widths)`` in user-t coordinates.

    ``glyf_widths`` match each glyph's exact original visual width so point hit-testing and bounded
    selections never bleed into neighbors, while ``adv_widths`` bridge intra-word tracking gaps so
    PDFium keeps wide-tracked words joined without distorting character bounding boxes.
    """
    has_rtl = any(unicodedata.bidirectional(slot[0]) in ("R", "AL") for slot in glyph_slots)
    n = len(glyph_slots)
    starts: list[float] = [0.0] * n
    glyf_ws: list[float] = [0.0] * n
    adv_ws: list[float] = [0.0] * n
    is_finite: list[bool] = [False] * n

    for k, slot in enumerate(glyph_slots):
        ch, gt0, gt1 = slot[0], slot[1], slot[2]
        if math.isnan(gt0) or math.isnan(gt1):
            prev_end = (starts[k - 1] + glyf_ws[k - 1]) if k > 0 else t_min
            starts[k] = prev_end
            glyf_ws[k] = 0.0
            adv_ws[k] = max(1.0, 0.25 * size)
        elif ch.isspace():
            is_finite[k] = True
            raw_w = gt1 - gt0
            if raw_w >= 0.5:
                starts[k] = gt0 + t_shift
                glyf_ws[k] = 0.0
                adv_ws[k] = min(raw_w, 0.35 * size)
            else:
                starts[k] = 0.5 * (gt0 + gt1) + t_shift
                glyf_ws[k] = 0.0
                adv_ws[k] = max(0.5, 0.25 * size)
        else:
            is_finite[k] = True
            raw_w = max(0.5, gt1 - gt0)
            starts[k] = gt0 + t_shift
            glyf_ws[k] = raw_w
            adv_ws[k] = raw_w

    for k in range(n - 1):
        c1, c2 = glyph_slots[k][0], glyph_slots[k + 1][0]
        if c1.isspace() or c2.isspace() or not is_finite[k] or not is_finite[k + 1]:
            continue
        ref_u = max(size, glyf_ws[k], glyf_ws[k + 1])
        max_bridge = 1.5 * ref_u if has_rtl else 12.0 * ref_u
        gap_fwd = starts[k + 1] - (starts[k] + glyf_ws[k])
        if 0.0 < gap_fwd <= max_bridge:
            adv_ws[k] = max(adv_ws[k], starts[k + 1] - starts[k])
        elif has_rtl:
            gap_rtl = starts[k] - (starts[k + 1] + glyf_ws[k + 1])
            if 0.0 < gap_rtl <= max_bridge:
                adv_ws[k + 1] = max(adv_ws[k + 1], starts[k] - starts[k + 1])

    return starts, glyf_ws, adv_ws


def _run_oriented(
    box: list[float],
    text: str,
    visible_box: list[float],
    basis: tuple[float, float, float, float],
    *,
    font_key: str = FONT_KEY,
    glyph_slots: Sequence[_GlyphSlotInput] | None = None,
    var_builder: _VarWidthFontBuilder | None = None,
) -> str:
    """Emit an invisible native text run on an unrotated raster page using its destination ``(dbx, dby, dux, duy)``."""
    x0, y0, x1, y1 = box
    dbx, dby, dux, duy = basis
    # Orthonormal perpendicular ascent vector matching the handedness of ``(dux, duy)``.
    perp_sign = 1.0 if (-dby * dux + dbx * duy) >= 0.0 else -1.0
    pux, puy = -dby * perp_sign, dbx * perp_sign
    corners = (
        _view_to_user_point(x0, y0, visible_box, 0),
        _view_to_user_point(x1, y0, visible_box, 0),
        _view_to_user_point(x1, y1, visible_box, 0),
        _view_to_user_point(x0, y1, visible_box, 0),
    )
    t_vals = [px * dbx + py * dby for px, py in corners]
    s_vals = [px * pux + py * puy for px, py in corners]
    t_min, t_max = min(t_vals), max(t_vals)
    s_min, s_max = min(s_vals), max(s_vals)
    span_len = max(1.0, t_max - t_min)
    span_ht = max(1.0, s_max - s_min)
    size = max(1.0, span_ht * 0.85)
    s_base = s_min + 0.15 * span_ht
    a, b, c, d = dbx, dby, dux, duy
    if a == 0.0 and d == 0.0:
        a = d = 0.0001
    if glyph_slots and len(glyph_slots) >= 2 and var_builder is not None:
        vx0, vy0 = visible_box[0], visible_box[1]
        t_shift = vx0 * dbx + vy0 * dby
        s_shift = vx0 * pux + vy0 * puy
        dot_up = max(0.1, dux * pux + duy * puy)
        starts, glyf_ws, adv_ws = _slot_metrics(glyph_slots, t_shift, t_min, size)
        ox = starts[0] * dbx + s_base * pux
        oy = starts[0] * dby + s_base * puy
        arr_parts: list[str] = []
        for k, slot in enumerate(glyph_slots):
            ch = slot[0]
            gw_1000 = 0 if glyf_ws[k] <= 0.0 else max(10, min(30000, int(math.floor(1000.0 * glyf_ws[k] / size))))
            adv_1000 = max(10, min(30000, int(round(1000.0 * adv_ws[k] / size))))
            if gw_1000 <= 0:
                y_lo_1000, y_hi_1000 = 0, 0
            elif len(slot) >= 5 and not math.isnan(slot[3]) and not math.isnan(slot[4]):
                su0 = slot[3] + s_shift
                su1 = slot[4] + s_shift
                y_lo_f = 1000.0 * (su0 - s_base) / (size * dot_up)
                y_hi_f = 1000.0 * (su1 - s_base) / (size * dot_up)
                y_lo_1000 = max(-10000, min(10000, int(math.ceil(y_lo_f))))
                y_hi_1000 = max(-10000, min(10000, int(math.floor(y_hi_f))))
                if y_hi_1000 - y_lo_1000 < 10:
                    y_mid = max(-9995, min(9995, int(round(0.5 * (y_lo_f + y_hi_f)))))
                    y_lo_1000, y_hi_1000 = y_mid - 5, y_mid + 5
            else:
                y_lo_1000, y_hi_1000 = 0, 800
            cid = var_builder.add(ch, gw_1000, adv_1000, y_lo_1000, y_hi_1000)
            arr_parts.append(f"<{cid:04X}>")
            if k + 1 < len(glyph_slots):
                actual_adv = adv_1000 * size / 1000.0
                adj = 1000.0 * (starts[k] + actual_adv - starts[k + 1]) / size
                if abs(adj) >= 0.005:
                    arr_parts.append(f"{adj:.2f}")
        tm = f"{a:g} {b:g} {c:g} {d:g} {ox:.3f} {oy:.3f}"
        return f"BT 3 Tr /{font_key} {size:.2f} Tf 100 Tz {tm} Tm [{' '.join(arr_parts)}] TJ ET\n"
    stretch = 100.0 * span_len / (len(text) * 0.5 * size)
    ox = t_min * dbx + s_base * pux
    oy = t_min * dby + s_base * puy
    hex_text = text.encode("utf-16-be").hex().upper()
    tm = f"{a:g} {b:g} {c:g} {d:g} {ox:.2f} {oy:.2f}"
    return f"BT 3 Tr /{font_key} {size:.2f} Tf {stretch:.2f} Tz {tm} Tm <{hex_text}> Tj ET\n"


def _line_ops(
    box: list[float],
    text: str,
    visible_box: list[float],
    rotation: int = 0,
    font_key: str = FONT_KEY,
    pdf_rotation: int = 0,
) -> str:
    """Position and show a fixed-width line inside the caller's text object."""
    x0 = box[0]
    span, size, y_base = _line_geometry(box)
    stretch = 100.0 * span / (len(text) * 0.5 * size)
    vx0, vy0, vx1, vy1 = visible_box
    vw, vh = vx1 - vx0, vy1 - vy0
    view_w, view_h = (vh, vw) if pdf_rotation in (90, 270) else (vw, vh)
    hex_text = text.encode("utf-16-be").hex().upper()

    if rotation == 90:
        # Image was rotated 90 CCW -> inverse maps back onto the rendered PDF view.
        ix, iy = view_w - y_base, x0
        bx, by = (0.0, 1.0), (1.0, 0.0)
    elif rotation == 270:
        # Image was rotated 270 CCW (90 CW) -> inverse maps back onto the rendered PDF view.
        ix, iy = y_base, view_h - x0
        bx, by = (0.0, -1.0), (-1.0, 0.0)
    else:
        ix, iy = x0, y_base
        bx, by = (1.0, 0.0), (0.0, -1.0)

    px, py = _view_to_user_point(ix, iy, visible_box, pdf_rotation)
    a, b = _view_to_user_vec(bx[0], bx[1], pdf_rotation)
    c, d = _view_to_user_vec(by[0], by[1], pdf_rotation)
    # Tiny 1e-4 off-zero diagonal prevents PDFium from dropping zero-ascent vertical RTL glyphs.
    if a == 0.0 and d == 0.0:
        a = d = 0.0001
    tm = f"{a:g} {b:g} {c:g} {d:g} {px:.2f} {py:.2f}"
    return f"/{font_key} {size:.2f} Tf {stretch:.2f} Tz {tm} Tm <{hex_text}> Tj"


def _ttf_checksum(data: bytes) -> int:
    padded = data + b"\x00" * ((4 - len(data) % 4) % 4)
    return sum(struct.unpack(f">{len(padded) // 4}I", padded)) & 0xFFFFFFFF


def _build_minimal_ttf() -> bytes:
    """Build a minimal 2-glyph TrueType font (GID 0 .notdef, GID 1 500x800 box) for invisible PDF text."""
    # GID 0: empty .notdef; GID 1: single 4-point contour box (0,0)-(500,800) with 500-unit advance.
    glyf = (
        struct.pack(">hhhhhHH", 1, 0, 0, 500, 800, 3, 0)
        + bytes([0x31, 0x21, 0x11, 0x21])
        + struct.pack(">hhh", 500, -500, 800)
    )
    loca = struct.pack(">HHH", 0, 0, len(glyf) // 2)
    head = struct.pack(
        ">IIIIHHqqhhhhHHhhh",
        0x00010000,  # version 1.0
        0x00010000,  # fontRevision 1.0
        0,  # checkSumAdjustment (patched below)
        0x5F0F3CF5,  # magicNumber
        0x000B,  # flags
        1000,  # unitsPerEm
        0,  # created
        0,  # modified
        0,  # xMin
        0,  # yMin
        500,  # xMax
        800,  # yMax
        0,  # macStyle
        8,  # lowestRecPPEM
        2,  # fontDirectionHint
        0,  # indexToLocFormat (short)
        0,  # glyphDataFormat
    )
    hhea = struct.pack(
        ">IhhhHhhhhhhhhhhhH",
        0x00010000,  # version 1.0
        800,  # ascent
        -200,  # descent
        0,  # lineGap
        500,  # advanceWidthMax
        0,  # minLeftSideBearing
        0,  # minRightSideBearing
        500,  # xMaxExtent
        1,  # caretSlopeRise
        0,  # caretSlopeRun
        0,  # caretOffset
        0,
        0,
        0,
        0,
        0,  # metricDataFormat
        2,  # numberOfHMetrics
    )
    hmtx = struct.pack(">HhHh", 500, 0, 500, 0)
    maxp = struct.pack(">IH13H", 0x00010000, 2, 4, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0)
    # Format 4 cmap with one BMP segment (U+0020 -> GID 1) plus required 0xFFFF sentinel.
    cmap_sub = struct.pack(
        ">HHHHHHHHHHHHHH",
        4,  # format
        32,  # length
        0,  # language
        4,  # segCountX2 (2 segments)
        4,  # searchRange
        1,  # entrySelector
        0,  # rangeShift
        0x0020,
        0xFFFF,  # endCode
        0,  # reservedPad
        0x0020,
        0xFFFF,  # startCode
        (-0x001F) & 0xFFFF,
        1,  # idDelta
    ) + struct.pack(">HH", 0, 0)  # idRangeOffset
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12) + cmap_sub
    post = struct.pack(">IihhIIIII", 0x00030000, 0, -100, 50, 0, 0, 0, 0, 0)

    tables = sorted(
        (
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
            (b"post", post),
        ),
        key=lambda item: item[0],
    )
    num = len(tables)
    entry_sel = num.bit_length() - 1
    search_range = (1 << entry_sel) * 16
    range_shift = num * 16 - search_range
    header = struct.pack(">IHHHH", 0x00010000, num, search_range, entry_sel, range_shift)

    offset = 12 + num * 16
    records: list[bytes] = []
    chunks: list[bytes] = []
    head_offset = 0
    for tag, data in tables:
        if tag == b"head":
            head_offset = offset
        records.append(struct.pack(">4sIII", tag, _ttf_checksum(data), offset, len(data)))
        padded = data + b"\x00" * ((4 - len(data) % 4) % 4)
        chunks.append(padded)
        offset += len(padded)
    font_bytes = bytearray(header + b"".join(records) + b"".join(chunks))
    adj = (0xB1B0AFBA - _ttf_checksum(bytes(font_bytes))) & 0xFFFFFFFF
    struct.pack_into(">I", font_bytes, head_offset + 8, adj)
    return bytes(font_bytes)


def _build_varwidth_ttf(metrics: Sequence[tuple[int, int] | tuple[int, int, int, int]]) -> bytes:
    """Build a valid TrueType font with one box glyph per ``(glyf_width, adv_width, y_lo, y_hi)`` entry."""
    num_glyphs = 1 + len(metrics)
    glyf_parts: list[bytes] = []
    offsets = [0, 0]
    cur = 0
    hmtx_parts = [struct.pack(">Hh", 500, 0)]
    x_mins: list[int] = []
    x_maxs: list[int] = []
    y_mins: list[int] = []
    y_maxs: list[int] = []
    rsbs: list[int] = []
    for entry in metrics:
        gw, aw = entry[0], entry[1]
        y_lo, y_hi = (entry[2], entry[3]) if len(entry) >= 4 else (0, 800)
        if gw <= 0:
            offsets.append(cur)
            hmtx_parts.append(struct.pack(">Hh", aw, 0))
            continue
        inset = 2 if gw >= 20 else 0
        x_lo, x_hi = inset, gw - inset
        dx = x_hi - x_lo
        dy = max(1, y_hi - y_lo)
        y_hi = y_lo + dy
        x_mins.append(x_lo)
        x_maxs.append(x_hi)
        y_mins.append(y_lo)
        y_maxs.append(y_hi)
        rsbs.append(aw - x_hi)
        glyph = (
            struct.pack(">hhhhhHH", 1, x_lo, y_lo, x_hi, y_hi, 3, 0)
            + bytes([0x01, 0x21, 0x11, 0x21])
            + struct.pack(">hhhhh", x_lo, dx, -dx, y_lo, dy)
        )
        pad = (4 - len(glyph) % 4) % 4
        glyph += b"\x00" * pad
        glyf_parts.append(glyph)
        cur += len(glyph)
        offsets.append(cur)
        hmtx_parts.append(struct.pack(">Hh", aw, x_lo))
    glyf = b"".join(glyf_parts) or b"\x00\x00\x00\x00"
    loca = struct.pack(f">{len(offsets)}I", *offsets)
    max_adv = max((500, *(entry[1] for entry in metrics)))
    head_x_min = min(x_mins, default=0)
    head_x_max = max(x_maxs, default=0)
    head_y_min = min(y_mins, default=0)
    head_y_max = max(y_maxs, default=0)
    min_lsb = min(x_mins, default=0)
    min_rsb = min(rsbs, default=0)
    x_max_extent = max(x_maxs, default=0)
    ascent = max(800, head_y_max)
    descent = min(-200, head_y_min)
    head = struct.pack(
        ">IIIIHHqqhhhhHHhhh",
        0x00010000,
        0x00010000,
        0,
        0x5F0F3CF5,
        0x000B,
        1000,
        0,
        0,
        head_x_min,
        head_y_min,
        head_x_max,
        head_y_max,
        0,
        8,
        2,
        1,  # indexToLocFormat (32-bit long offsets)
        0,
    )
    hhea = struct.pack(
        ">IhhhHhhhhhhhhhhhH",
        0x00010000,
        ascent,
        descent,
        0,
        max_adv,
        min_lsb,
        min_rsb,
        x_max_extent,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        num_glyphs,
    )
    hmtx = b"".join(hmtx_parts)
    maxp = struct.pack(">IH13H", 0x00010000, num_glyphs, 4, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0)
    cmap_sub = struct.pack(
        ">HHHHHHHHHHHHHH",
        4,
        32,
        0,
        4,
        4,
        1,
        0,
        0x0020,
        0xFFFF,
        0,
        0x0020,
        0xFFFF,
        (-0x001F) & 0xFFFF,
        1,
    ) + struct.pack(">HH", 0, 0)
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12) + cmap_sub
    post = struct.pack(">IihhIIIII", 0x00030000, 0, -100, 50, 0, 0, 0, 0, 0)

    tables = sorted(
        (
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
            (b"post", post),
        ),
        key=lambda item: item[0],
    )
    num = len(tables)
    entry_sel = num.bit_length() - 1
    search_range = (1 << entry_sel) * 16
    range_shift = num * 16 - search_range
    header = struct.pack(">IHHHH", 0x00010000, num, search_range, entry_sel, range_shift)
    offset = 12 + num * 16
    records: list[bytes] = []
    chunks: list[bytes] = []
    head_offset = 0
    for tag, data in tables:
        if tag == b"head":
            head_offset = offset
        records.append(struct.pack(">4sIII", tag, _ttf_checksum(data), offset, len(data)))
        padded = data + b"\x00" * ((4 - len(data) % 4) % 4)
        chunks.append(padded)
        offset += len(padded)
    font_bytes = bytearray(header + b"".join(records) + b"".join(chunks))
    adj = (0xB1B0AFBA - _ttf_checksum(bytes(font_bytes))) & 0xFFFFFFFF
    struct.pack_into(">I", font_bytes, head_offset + 8, adj)
    return bytes(font_bytes)


class _VarWidthFontBuilder:
    """Collects per-glyph ``(text, glyf_width, adv_width, y_lo, y_hi)`` entries for an invisible Type 0 CIDFontType2."""

    def __init__(self) -> None:
        self._metric_to_gid: dict[tuple[int, int, int, int], int] = {}
        self._metrics: list[tuple[int, int, int, int]] = []
        self._cid_map: dict[tuple[str, int], int] = {}
        self._cids: list[tuple[str, int, int]] = []  # (text, gid, adv_1000)

    def can_fit(self, count: int) -> bool:
        return len(self._cids) + count <= 65534

    def add(self, text: str, gw_1000: int, adv_1000: int, y_lo_1000: int = 0, y_hi_1000: int = 800) -> int:
        metric = (gw_1000, adv_1000, y_lo_1000, y_hi_1000)
        gid = self._metric_to_gid.get(metric)
        if gid is None:
            gid = len(self._metrics) + 1
            self._metric_to_gid[metric] = gid
            self._metrics.append(metric)
        key = (text, gid)
        cid = self._cid_map.get(key)
        if cid is None:
            cid = len(self._cids) + 1
            self._cid_map[key] = cid
            self._cids.append((text, gid, adv_1000))
        return cid

    def build_pdf_font(self, pdf: pikepdf.Pdf):
        ttf = _build_varwidth_ttf(self._metrics)
        max_gw = max((gw for gw, _, _, _ in self._metrics if gw > 0), default=500)
        min_y = min((-200, *(y_lo for gw, _, y_lo, _ in self._metrics if gw > 0)))
        max_y = max((800, *(y_hi for gw, _, _, y_hi in self._metrics if gw > 0)))
        cid_to_gid = bytearray(b"\x00\x00")
        w_list: list[int] = []
        bf_lines: list[str] = []
        for cid, (text, gid, adv_1000) in enumerate(self._cids, start=1):
            cid_to_gid.extend(struct.pack(">H", gid))
            w_list.append(adv_1000)
            uhex = text.encode("utf-16-be").hex().upper()
            bf_lines.append(f"<{cid:04X}> <{uhex}>")
        cmap_chunks: list[str] = []
        for i in range(0, len(bf_lines), 100):
            block = bf_lines[i : i + 100]
            cmap_chunks.append(f"{len(block)} beginbfchar\n" + "\n".join(block) + "\nendbfchar")
        tounicode = (
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /GlyphLessVarWidth-UCS def\n/CMapType 2 def\n"
            "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
            + "\n".join(cmap_chunks)
            + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
        ).encode()
        font_file = pdf.make_stream(ttf, Length1=len(ttf))
        descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/GlyphLessVarWidth"),
                Flags=4,
                FontBBox=Array([0, min_y, max_gw, max_y]),
                ItalicAngle=0,
                Ascent=max_y,
                Descent=min_y,
                CapHeight=max_y,
                StemV=80,
                FontFile2=font_file,
            )
        )
        descendant = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.CIDFontType2,
                BaseFont=Name("/GlyphLessVarWidth"),
                CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
                FontDescriptor=descriptor,
                CIDToGIDMap=pdf.make_stream(bytes(cid_to_gid)),
                W=Array([1, Array(w_list)]),
                DW=500,
            )
        )
        return pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name.Type0,
                BaseFont=Name("/GlyphLessVarWidth"),
                Encoding=Name("/Identity-H"),
                DescendantFonts=Array([descendant]),
                ToUnicode=pdf.make_stream(tounicode),
            )
        )


_GLYPHLESS_TTF = _build_minimal_ttf()
_GLYPHLESS_CID_TO_GID = b"\x00\x00" + b"\x00\x01" * 65535
_BFCHAR_CODE_RE = re.compile(rb"<([0-9A-F]{4})>\s+<[0-9A-F]{4}>")


def _build_fgl_tounicode(codes: set[int]) -> bytes:
    """Build an explicit PDF/UA-compliant ``beginbfchar`` CMap avoiding ``<0000>`` and surrogates."""
    valid = sorted(c for c in codes if 0x0001 <= c <= 0xFFFD and not (0xD800 <= c <= 0xDFFF))
    if not valid:
        valid = [0x0020]
    bf_lines = [f"<{c:04X}> <{c:04X}>" for c in valid]
    chunks = [
        f"{len(bf_lines[i : i + 100])} beginbfchar\n" + "\n".join(bf_lines[i : i + 100]) + "\nendbfchar"
        for i in range(0, len(bf_lines), 100)
    ]
    return (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        + "\n".join(chunks)
        + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode()


def _extend_fgl_tounicode(pdf: pikepdf.Pdf, font, new_codes: set[int]) -> None:
    existing_codes: set[int] = set()
    if Name.ToUnicode in font:
        with contextlib.suppress(pikepdf.PdfError, ValueError):
            existing_codes = {int(m.group(1), 16) for m in _BFCHAR_CODE_RE.finditer(font[Name.ToUnicode].read_bytes())}
    if not new_codes.issubset(existing_codes):
        font[Name.ToUnicode] = pdf.make_stream(_build_fgl_tounicode(existing_codes | new_codes))


def _apply_pdf_document_metadata(
    out: pikepdf.Pdf,
    written_pages: Sequence[tuple[Page, int]],
    *,
    title: str | None = None,
) -> None:
    """Populate PDF/UA document catalog ``/Lang``, title metadata, and heading ``/Outlines`` bookmarks."""
    out.Root[Name("/Lang")] = pikepdf.String("ar")
    resolved_title = (title or "").strip()
    if not resolved_title:
        for page, _idx in written_pages:
            if page.source_name and Path(page.source_name).stem:
                resolved_title = Path(page.source_name).stem
                break
            if page.source is not None and Path(page.source.pdf).stem:
                resolved_title = Path(page.source.pdf).stem
                break
    if resolved_title:
        out.docinfo[Name.Title] = resolved_title
        out.Root[Name("/ViewerPreferences")] = Dictionary(DisplayDocTitle=True)
        with contextlib.suppress(Exception), out.open_metadata(set_pikepdf_as_editor=False) as meta:
            meta["dc:title"] = resolved_title
            meta["dc:language"] = ["ar"]

    raw_headings: list[Heading] = []
    anchor_to_page: dict[str, int] = {}
    for page, out_idx in written_pages:
        order = list(page.order) + [i for i in range(len(page.lines)) if i not in set(page.order)]
        if not order:
            continue
        ordered_page = (
            page
            if list(page.order) == order
            else Page(
                page.name,
                page.width,
                page.height,
                page.lines,
                order,
                page.pairs,
                page.assets,
                source=page.source,
                rotation=page.rotation,
            )
        )
        done: set[int] = set()
        for i in order:
            if i in done or page.lines[i].role != Role.HEADING:
                continue
            done.add(i)
            text = BookRenderer._heading_text(ordered_page, i, done).strip()
            if text:
                anchor = f"h{len(raw_headings)}"
                raw_headings.append(Heading(text=text, chunk=out_idx, anchor=anchor))
                anchor_to_page[anchor] = out_idx

    if not raw_headings:
        return
    toc = [e for e in table_of_contents(raw_headings, len(out.pages)) if "#" in e.href]
    if not toc:
        return
    with out.open_outline() as outline:
        stack: list[tuple[int, pikepdf.OutlineItem]] = []
        for entry in toc:
            anchor = entry.href.partition("#")[2]
            page_idx = anchor_to_page.get(anchor)
            if page_idx is None:
                continue
            lvl = max(1, min(entry.level, (stack[-1][0] + 1) if stack else 1))
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            item = pikepdf.OutlineItem(entry.text, page_idx)
            if stack:
                stack[-1][1].children.append(item)
            else:
                outline.root.append(item)
            stack.append((lvl, item))


def _glyphless_font(pdf: pikepdf.Pdf):
    font_file = pdf.make_stream(_GLYPHLESS_TTF, Length1=len(_GLYPHLESS_TTF))
    descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name("/GlyphLessFont"),
            Flags=4,
            FontBBox=Array([0, -200, 500, 800]),
            ItalicAngle=0,
            Ascent=800,
            Descent=-200,
            CapHeight=800,
            StemV=80,
            FontFile2=font_file,
        )
    )
    descendant = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.CIDFontType2,
            BaseFont=Name("/GlyphLessFont"),
            CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
            FontDescriptor=descriptor,
            CIDToGIDMap=pdf.make_stream(_GLYPHLESS_CID_TO_GID),
            DW=500,
        )
    )
    return pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type0,
            BaseFont=Name("/GlyphLessFont"),
            Encoding=Name("/Identity-H"),
            DescendantFonts=Array([descendant]),
            ToUnicode=pdf.make_stream(TO_UNICODE),
        )
    )


TO_UNICODE = _build_fgl_tounicode({0x0020})
