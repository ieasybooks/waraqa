"""Searchable PDF: original scanned pages with an invisible Unicode text layer in reading order."""

from __future__ import annotations

import contextlib
import io
import math
import struct
import tempfile
import unicodedata
from collections.abc import Callable, Sequence
from collections.abc import Sequence
from pathlib import Path

import pikepdf
from pikepdf import Array, ContentStreamInstruction, Dictionary, Name, Operator, Stream
from PIL import Image

from .page import Page, Source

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


def write_searchable_pdf(pages: Sequence[Page], image_dir: str | Path, path: str | Path) -> int:
    """Build a searchable PDF preserving every PDF page in order.

    - Pages with ``source.has_text == True`` are copied unchanged (never omitted).
    - Scanned pages strip only prior invisible OCR text (``3 Tr``), preserving visible text overlays.
    - Auto-rotated pages (``page.rotation in (90, 270)``) transform OCR boxes and text orientation
      back into the original PDF page's coordinate system.
    """
    if not any(p.source is not None and not p.source.has_text for p in pages):
        return 0

    out = pikepdf.Pdf.new()
    keep_open: list[pikepdf.Pdf] = []
    originals: dict[str, pikepdf.Pdf] = {}
    ckpt_dir: tempfile.TemporaryDirectory[str] | None = None
    prev_ckpt: Path | None = None
    ckpt_seq = 0
    font = None
    written = 0
    try:
        for page in pages:
            src = page.source
            if src is None:
                continue
            if src.pdf not in originals:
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
                originals[src.pdf] = pikepdf.Pdf.open(src.pdf)
            if src.has_text:
                out.pages.append(originals[src.pdf].pages[src.index])
                written += 1
                continue

            rasterized = not _copy_without_invisible_text(out, originals[src.pdf].pages[src.index])
            if rasterized:
                _append_raster_page(out, page, image_dir, src)

            pdf_page = out.pages[-1]
            vb = _visible_box(pdf_page)
            pdf_rot = _page_rotation(pdf_page)
            runs = _runs(page, src.scale)
            native_runs: list[
                tuple[
                    list[float],
                    str,
                    tuple[float, float, float, float],
                    tuple[tuple[str, float, float], ...] | None,
                ]
            ] = []
            if rasterized:
                native_runs, existing_visible = _visible_text_runs_for_raster(src.pdf, src.index)
            else:
                existing_visible = _visible_text_boxes(src.pdf, src.index)
            if existing_visible:
                gap_ink_checker = _make_gap_ink_checker(src.pdf, src.index, vb, pdf_rot)
                runs = [
                    (box, text)
                    for box, text in runs
                    if not _overlaps_visible_text(
                        box,
                        vb,
                        page.rotation,
                        pdf_rot,
                        existing_visible,
                        gap_has_ink=gap_ink_checker,
                    )
                ]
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
            written += 1

        if written:
            out.save(path)
    finally:
        for doc in originals.values():
            doc.close()
        for doc in keep_open:
            doc.close()
        out.close()
        if ckpt_dir is not None:
            ckpt_dir.cleanup()
    return written


def _raster_page_image(page: Page, image_dir: str | Path, src: Source) -> Image.Image:
    """Render the current source PDF page directly so stale JPEGs in ``image_dir`` can never bleed across runs."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(src.pdf)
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


def _append_raster_page(out: pikepdf.Pdf, page: Page, image_dir: str | Path, src: Source) -> None:
    """Embed a rasterized render of ``src`` onto a page with exact source view dimensions."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(src.pdf)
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


def _runs(page: Page, scale: float) -> list[tuple[list[float], str]]:
    """Return text runs in rotated-image pixel coordinates scaled to PDF points."""
    order = list(page.order) + [i for i in range(len(page.lines)) if i not in set(page.order)]
    heights = sorted(x.box[3] - x.box[1] for x in page.lines) or [10]
    band = 0.5 * heights[len(heights) // 2]
    runs = []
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
        text = line.visual
        if text.endswith("-"):
            text = text[:-1] + "‐"
        runs.append((box, text))
    return runs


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


def _allocate_font_key(page: pikepdf.Page, font) -> str:
    """Attach ``font`` under an unused ``/FGL*`` key without mutating shared font dictionaries."""
    raw_res = page.obj.get(Name.Resources)
    if raw_res is None:
        inherited = _inherited(page.obj, Name.Resources)
        resources = Dictionary(inherited) if inherited is not None else Dictionary()
    else:
        resources = Dictionary(raw_res)
    raw_fonts = resources.get(Name.Font)
    fonts = Dictionary(raw_fonts) if raw_fonts is not None else Dictionary()

    existing = {str(k).lstrip("/") for k in fonts}
    key = FONT_KEY
    suffix = 1
    while key in existing:
        key = f"{FONT_KEY}{suffix}"
        suffix += 1
    fonts[Name("/" + key)] = font
    resources[Name.Font] = fonts
    page.obj[Name.Resources] = resources
    return key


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
            tuple[tuple[str, float, float], ...] | None,
        ]
    ] = (),
):
    font = font or _glyphless_font(pdf)
    font_key = _allocate_font_key(page, font)
    prepend_q, append_Q = _q_stack_balance(page)
    page.contents_add(Stream(pdf, (b"q\n" * prepend_q)), prepend=True)
    header = ("Q\n" * append_Q) + "q\n0 Tc 0 Tw 0 Ts 100 Tz\n"
    leading_pads, trailing_pads = _boundary_space_pads(prefix_runs, visible_box)
    prefix_parts: list[str] = []
    for idx, item in enumerate(prefix_runs):
        if len(item) == 4:
            box, text, basis, glyph_slots = item
            prefix_parts.append(
                _run_oriented(
                    box,
                    text,
                    visible_box,
                    basis,
                    font_key=font_key,
                    glyph_slots=glyph_slots,
                    leading_space=leading_pads.get(idx),
                    trailing_space=trailing_pads.get(idx),
                )
            )
        elif len(item) == 3:
            box, text, basis = item
            prefix_parts.append(_run_oriented(box, text, visible_box, basis, font_key=font_key))
        else:
            box, text = item
            prefix_parts.append(_run(box, text, visible_box, 0, font_key=font_key, pdf_rotation=0))
    prefix_body = "".join(prefix_parts)
    body = "".join(
        _run(box, text, visible_box, rotation, font_key=font_key, pdf_rotation=pdf_rotation) for box, text in runs
    )
    content = (header + prefix_body + body + "Q\n").encode()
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
            tuple[tuple[str, float, float], ...] | None,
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


def _run_user_box(
    box: list[float],
    visible_box: list[float],
    rotation: int,
    pdf_rotation: int,
) -> tuple[float, float, float, float]:
    """Map an OCR run box (in rotated-image PDF points) to its user-space bounding box."""
    x0, y0, x1, y1 = box
    vx0, vy0, vx1, vy1 = visible_box
    vw, vh = vx1 - vx0, vy1 - vy0
    view_w, view_h = (vh, vw) if pdf_rotation in (90, 270) else (vw, vh)
    corners_ocr = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    user_pts: list[tuple[float, float]] = []
    for cx, cy in corners_ocr:
        if rotation == 90:
            ix, iy = view_w - cy, cx
        elif rotation == 270:
            ix, iy = cy, view_h - cx
        else:
            ix, iy = cx, cy
        user_pts.append(_view_to_user_point(ix, iy, visible_box, pdf_rotation))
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
        if view_horiz:
            ey0 = max(0, py0 - cross_pad)
            ey1 = min(h_img, py1 + cross_pad)
            ex0 = max(0, px0 - along_pad)
            ex1 = min(w_img, px1 + along_pad)
            ext = gray[ey0:ey1, ex0:ex1].astype(np.int16)
            core_y0, core_y1 = py0 - ey0, py1 - ey0
            core_x0, core_x1 = px0 - ex0, px1 - ex0
            axis_along, axis_cross = 1, 0
        else:
            ey0 = max(0, py0 - along_pad)
            ey1 = min(h_img, py1 + along_pad)
            ex0 = max(0, px0 - cross_pad)
            ex1 = min(w_img, px1 + cross_pad)
            ext = gray[ey0:ey1, ex0:ex1].astype(np.int16)
            core_y0, core_y1 = py0 - ey0, py1 - ey0
            core_x0, core_x1 = px0 - ex0, px1 - ex0
            axis_along, axis_cross = 0, 1
        # Detect localized foreground strokes along the reading axis (dark valleys or 2D-enclosed light
        # ridges on darker backgrounds) so uniform highlights, one-sided highlight edges, and bright paper
        # gaps between separate highlights never look like scanned ink.
        left_max = np.maximum.accumulate(ext, axis=axis_along)
        right_max = np.flip(np.maximum.accumulate(np.flip(ext, axis=axis_along), axis=axis_along), axis=axis_along)
        dark_valley = (np.minimum(left_max, right_max) - ext) >= 40
        left_min = np.minimum.accumulate(ext, axis=axis_along)
        right_min = np.flip(np.minimum.accumulate(np.flip(ext, axis=axis_along), axis=axis_along), axis=axis_along)
        along_bg = np.maximum(left_min, right_min)
        along_light = (ext - along_bg) >= 40
        hi = int(ext.max())
        in_band = (along_bg <= hi - 40) | (ext <= hi - 40)
        work = ext if axis_cross == 0 else ext.T
        band = in_band if axis_cross == 0 else in_band.T
        top_min = np.full_like(work, hi)
        cur = np.full(work.shape[1], hi, dtype=work.dtype)
        for i in range(work.shape[0]):
            cur = np.where(band[i], np.minimum(cur, work[i]), hi)
            top_min[i] = cur
        bot_min = np.full_like(work, hi)
        cur = np.full(work.shape[1], hi, dtype=work.dtype)
        for i in range(work.shape[0] - 1, -1, -1):
            cur = np.where(band[i], np.minimum(cur, work[i]), hi)
            bot_min[i] = cur
        if axis_cross != 0:
            top_min = top_min.T
            bot_min = bot_min.T
        light_ridge = along_light & ((ext - np.maximum(top_min, bot_min)) >= 40)
        ext_ink = dark_valley | light_ridge
        # Ignore full-height ruling lines that continue unbroken beyond both cross-axis edges of the gap.
        core_cross_lo = core_y0 if view_horiz else core_x0
        core_cross_hi = core_y1 if view_horiz else core_x1
        if core_cross_lo > 0 and core_cross_hi < ext.shape[axis_cross]:
            piercing = ext_ink.all(axis=axis_cross, keepdims=True)
            ext_ink = ext_ink & ~piercing
        ink = ext_ink[core_y0:core_y1, core_x0:core_x1]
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
    if len(aligned) >= 2:
        aligned.sort()
        merged.append(aligned[0])
        for a, b, c0, c1 in aligned[1:]:
            pa, pb, pc0, pc1 = merged[-1]
            if a <= pb:
                merged[-1] = (pa, max(pb, b), min(pc0, c0), max(pc1, c1))
            else:
                merged.append((a, b, c0, c1))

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

    # Require genuine unpadded overlap and blank intervening gaps before applying the area shortcut so small
    # scanned digits between native glyphs (e.g. 12–18 pt A [8] Z or stretched I [8] I) are not suppressed.
    if _rect_union_area(clipped) >= 0.4 * run_area and _rect_union_area(unpadded) >= 0.15 * run_area:
        return not _has_intervening_scan_ink()

    # Thin or wide-tracked native labels (e.g. "I I I", "111", "I I") split into narrow tight boxes whose
    # summed area can fall below 40% of the OCR strip even though aligned native glyphs span the full line.
    if len(aligned) >= 2:
        span = merged[-1][1] - merged[0][0]
        max_gap = max((nxt[0] - prv[1] for prv, nxt in zip(merged, merged[1:])), default=0.0)
        native_hts = sorted(c1 - c0 for _, _, c0, c1 in aligned)
        ref_ht = max(line_ht, native_hts[len(native_hts) // 2])
        if span >= 0.65 * line_len and max_gap <= 1.2 * ref_ht:
            return not _has_intervening_scan_ink()
    return False


def _oriented_glyph_width(
    glyph_slots: Sequence[tuple[str, float, float]],
    centers: Sequence[float],
    size: float,
) -> float:
    """Choose the uniform single-TJ glyph width preserving internal non-space adjacency."""
    has_rtl = any(unicodedata.bidirectional(ch) in ("R", "AL") for ch, _, _ in glyph_slots)
    max_adj = 0.0
    for k in range(len(glyph_slots) - 1):
        c1, c2 = glyph_slots[k][0], glyph_slots[k + 1][0]
        if c1.isspace() or c2.isspace():
            continue
        if math.isnan(centers[k]) or math.isnan(centers[k + 1]):
            continue
        step = centers[k + 1] - centers[k]
        if has_rtl:
            # RTL words step right-to-left (negative step); ignore large bidi jumps across words.
            if abs(step) < 2.0 * size:
                max_adj = max(max_adj, abs(step))
        elif step > 0.0:
            max_adj = max(max_adj, step)
    if max_adj > 0.0:
        return max(0.5 * size, max_adj)
    min_w = min(
        (gt1 - gt0 for ch, gt0, gt1 in glyph_slots if not ch.isspace() and not math.isnan(gt0) and not math.isnan(gt1)),
        default=0.5 * size,
    )
    return max(1.0, min(0.5 * size, min_w))


def _boundary_space_pads(
    prefix_runs: Sequence[
        tuple[list[float], str]
        | tuple[list[float], str, tuple[float, float, float, float]]
        | tuple[
            list[float],
            str,
            tuple[float, float, float, float],
            tuple[tuple[str, float, float], ...] | None,
        ]
    ],
    visible_box: list[float],
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Return ``(leading_pads, trailing_pads)`` in view-t coords when a wide-step TJ bleeds into an inter-run space."""
    leading: dict[int, tuple[float, float]] = {}
    trailing: dict[int, tuple[float, float]] = {}
    by_basis: dict[
        tuple[float, float, float, float],
        list[
            tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                float,
                tuple[tuple[str, float, float], ...] | None,
            ]
        ],
    ] = {}
    vx0, vy0 = visible_box[0], visible_box[1]
    for idx, item in enumerate(prefix_runs):
        if len(item) < 3:
            continue
        box = item[0]
        basis = item[2]
        slots = item[3] if len(item) == 4 else None
        x0, y0, x1, y1 = box
        dbx, dby, dux, duy = basis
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
        t_shift = vx0 * dbx + vy0 * dby
        key = (round(dbx, 3), round(dby, 3), round(dux, 3), round(duy, 3))
        by_basis.setdefault(key, []).append(
            (
                idx,
                min(t_vals),
                max(t_vals),
                min(s_vals),
                max(s_vals),
                max(1.0, max(s_vals) - min(s_vals)),
                t_shift,
                slots,
            )
        )

    for group in by_basis.values():
        if len(group) < 2:
            continue
        padded_pairs: set[tuple[int, int]] = set()
        # First pass: attach trailing spaces to runs whose last glyph bleeds right into a same-line gap.
        for idx, _t0, _t1, s0, s1, ht, t_shift, slots in group:
            if not slots or len(slots) < 2 or any(unicodedata.bidirectional(ch) in ("R", "AL") for ch, _, _ in slots):
                continue
            size = max(1.0, ht * 0.85)
            centers = [0.5 * (gt0 + gt1) + t_shift for _, gt0, gt1 in slots]
            glyph_w = _oriented_glyph_width(slots, centers, size)
            exact_right = slots[-1][2] + t_shift
            emitted_right = centers[-1] + 0.5 * glyph_w
            if emitted_right <= exact_right + 0.25:
                continue
            mid_s = 0.5 * (s0 + s1)
            best_j: tuple[float, int, float, float] | None = None
            for j_idx, j_t0, _j_t1, j_s0, j_s1, j_ht, _, _ in group:
                if j_idx == idx or j_t0 <= exact_right:
                    continue
                ref_h = max(ht, j_ht, 1.0)
                if min(s1, j_s1) < max(s0, j_s0) - 0.35 * ref_h or abs(mid_s - 0.5 * (j_s0 + j_s1)) > 0.75 * ref_h:
                    continue
                gap = j_t0 - exact_right
                if best_j is None or gap < best_j[0]:
                    best_j = (gap, j_idx, j_t0, ref_h)
            if best_j is not None:
                gap, j_idx, j_t0, ref_h = best_j
                if 0.15 * size <= gap <= 1.5 * ref_h:
                    trailing[idx] = (exact_right - t_shift, j_t0 - t_shift)
                    padded_pairs.add((idx, j_idx))
        # Second pass: attach leading spaces when a first glyph bleeds left and the left neighbor did not pad the gap.
        for idx, _t0, _t1, s0, s1, ht, t_shift, slots in group:
            if not slots or len(slots) < 2 or any(unicodedata.bidirectional(ch) in ("R", "AL") for ch, _, _ in slots):
                continue
            size = max(1.0, ht * 0.85)
            centers = [0.5 * (gt0 + gt1) + t_shift for _, gt0, gt1 in slots]
            glyph_w = _oriented_glyph_width(slots, centers, size)
            exact_left = slots[0][1] + t_shift
            emitted_left = centers[0] - 0.5 * glyph_w
            if emitted_left >= exact_left - 0.25:
                continue
            mid_s = 0.5 * (s0 + s1)
            best_j = None
            for j_idx, _j_t0, j_t1, j_s0, j_s1, j_ht, _, _ in group:
                if j_idx == idx or j_t1 >= exact_left:
                    continue
                ref_h = max(ht, j_ht, 1.0)
                if min(s1, j_s1) < max(s0, j_s0) - 0.35 * ref_h or abs(mid_s - 0.5 * (j_s0 + j_s1)) > 0.75 * ref_h:
                    continue
                gap = exact_left - j_t1
                if best_j is None or gap < best_j[0]:
                    best_j = (gap, j_idx, j_t1, ref_h)
            if best_j is not None:
                gap, j_idx, j_t1, ref_h = best_j
                if (j_idx, idx) not in padded_pairs and 0.15 * size <= gap <= 1.5 * ref_h:
                    leading[idx] = (j_t1 - t_shift, exact_left - t_shift)
    return leading, trailing


def _run_oriented(
    box: list[float],
    text: str,
    visible_box: list[float],
    basis: tuple[float, float, float, float],
    *,
    font_key: str = FONT_KEY,
    glyph_slots: Sequence[tuple[str, float, float]] | None = None,
    leading_space: tuple[float, float] | None = None,
    trailing_space: tuple[float, float] | None = None,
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
    if glyph_slots and len(glyph_slots) >= 2:
        vx0, vy0 = visible_box[0], visible_box[1]
        t_shift = vx0 * dbx + vy0 * dby
        emit_slots = list(glyph_slots)
        if leading_space is not None:
            emit_slots.insert(0, (" ", leading_space[0], leading_space[1]))
        if trailing_space is not None:
            emit_slots.append((" ", trailing_space[0], trailing_space[1]))
        centers = [
            math.nan if (math.isnan(gt0) or math.isnan(gt1)) else (0.5 * (gt0 + gt1) + t_shift)
            for _, gt0, gt1 in emit_slots
        ]
        glyph_w = _oriented_glyph_width(emit_slots, centers, size)
        for k, center in enumerate(centers):
            if math.isnan(center):
                prev_c = centers[k - 1] if k > 0 and not math.isnan(centers[k - 1]) else (t_min + 0.5 * glyph_w)
                centers[k] = prev_c + glyph_w
        tz = 100.0 * glyph_w / (0.5 * size)
        starts = [center - 0.5 * glyph_w for center in centers]
        ox = starts[0] * dbx + s_base * pux
        oy = starts[0] * dby + s_base * puy
        arr_parts: list[str] = []
        for k, (ch, _, _) in enumerate(emit_slots):
            hx = ch.encode("utf-16-be").hex().upper()
            arr_parts.append(f"<{hx}>")
            if k + 1 < len(emit_slots):
                desired_step = starts[k + 1] - starts[k]
                adj = 500.0 * (1.0 - desired_step / glyph_w)
                arr_parts.append(f"{adj:.1f}")
        tm = f"{a:g} {b:g} {c:g} {d:g} {ox:.2f} {oy:.2f}"
        return f"BT 3 Tr /{font_key} {size:.2f} Tf {tz:.2f} Tz {tm} Tm [{' '.join(arr_parts)}] TJ ET\n"
    stretch = 100.0 * span_len / (len(text) * 0.5 * size)
    ox = t_min * dbx + s_base * pux
    oy = t_min * dby + s_base * puy
    hex_text = text.encode("utf-16-be").hex().upper()
    tm = f"{a:g} {b:g} {c:g} {d:g} {ox:.2f} {oy:.2f}"
    return f"BT 3 Tr /{font_key} {size:.2f} Tf {stretch:.2f} Tz {tm} Tm <{hex_text}> Tj ET\n"


def _run(
    box: list[float],
    text: str,
    visible_box: list[float],
    rotation: int = 0,
    font_key: str = FONT_KEY,
    pdf_rotation: int = 0,
) -> str:
    """Emit a PDF invisible text run mapped through CropBox, PDF /Rotate, and auto-rotation."""
    x0, y0, x1, y1 = box
    size = max(1.0, (y1 - y0) * 0.85)
    stretch = 100.0 * max(1.0, x1 - x0) / (len(text) * 0.5 * size)
    y_base = y1 - 0.15 * (y1 - y0)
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
    return f"BT 3 Tr /{font_key} {size:.2f} Tf {stretch:.2f} Tz {tm} Tm <{hex_text}> Tj ET\n"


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


_GLYPHLESS_TTF = _build_minimal_ttf()
_GLYPHLESS_CID_TO_GID = b"\x00\x00" + b"\x00\x01" * 65535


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


TO_UNICODE = (
    b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
    b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
    b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
    b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
    b"1 beginbfrange\n<0000> <FFFF> <0000>\nendbfrange\n"
    b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
)
