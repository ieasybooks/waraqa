"""Searchable PDF: original scanned pages with an invisible Unicode text layer in reading order."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Sequence
from pathlib import Path

import pikepdf
from pikepdf import Array, ContentStreamInstruction, Dictionary, Name, Operator, Stream
from PIL import Image

from .page import Page, Source

FONT_KEY = "FGL"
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
    font = None
    written = 0
    try:
        for page in pages:
            src = page.source
            if src is None:
                continue
            if src.pdf not in originals:
                originals[src.pdf] = pikepdf.Pdf.open(src.pdf)
            if src.has_text:
                out.pages.append(originals[src.pdf].pages[src.index])
                written += 1
                continue

            if src.scan and not _copy_without_invisible_text(out, originals[src.pdf].pages[src.index]):
                buffer = io.BytesIO()
                _raster_page_image(page, image_dir, src).save(buffer, "PDF", resolution=72 * src.scale)
                one = pikepdf.Pdf.open(io.BytesIO(buffer.getvalue()))
                keep_open.append(one)
                out.pages.append(one.pages[0])
            elif not src.scan:
                out.pages.append(originals[src.pdf].pages[src.index])

            pdf_page = out.pages[-1]
            mb = [float(v) for v in pdf_page.mediabox]
            runs = _runs(page, mb, src.scale)
            font = _add_text_layer(out, pdf_page, runs, mb, page.rotation, font)
            written += 1

        if written:
            out.save(path)
    finally:
        for doc in originals.values():
            doc.close()
        for doc in keep_open:
            doc.close()
        out.close()
    return written


def _raster_page_image(page: Page, image_dir: str | Path, src: Source) -> Image.Image:
    jpg = Path(image_dir) / f"{page.name}.jpg"
    if jpg.exists():
        img = Image.open(jpg)
    else:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(src.pdf)
        try:
            img = doc[src.index].render(scale=src.scale).to_pil()
        finally:
            doc.close()
    return img.convert("RGB") if img.mode == "RGBA" else img


def _copy_without_invisible_text(out: pikepdf.Pdf, page: pikepdf.Page) -> bool:
    rotate, crop = _inherited(page.obj, Name.Rotate), _inherited(page.obj, Name.CropBox)
    media = [float(v) for v in page.mediabox]
    if (rotate is not None and int(rotate) % 360) or (crop is not None and [float(v) for v in crop] != media):
        return False
    out.pages.append(page)
    copy = out.pages[-1]
    try:
        copy.obj.Contents = out.make_stream(_strip_invisible_text(copy))
        _strip_forms(copy.obj.get(Name.Resources), set(), 0)
    except (pikepdf.PdfError, ValueError, TypeError, _UnsafeMixedTextBlock):
        del out.pages[-1]
        return False
    return True


def _inherited(obj, key):
    for _ in range(32):
        if obj is None:
            return None
        if key in obj:
            return obj[key]
        obj = obj.get(Name.Parent)
    return None


def _strip_invisible_text(content) -> bytes:
    """Remove only invisible OCR text (rendering mode ``3 Tr``), preserving visible text overlays."""
    kept: list = []
    block: list = []
    inside = False
    has_visible = False
    has_invisible = False
    tr_stack = [0]
    bt_tr_stack = [0]

    for instruction in pikepdf.parse_content_stream(content):
        op = str(instruction.operator)
        if op == "q":
            tr_stack.append(tr_stack[-1])
            (block if inside else kept).append(instruction)
        elif op == "Q":
            if len(tr_stack) > 1:
                tr_stack.pop()
            (block if inside else kept).append(instruction)
        elif op == "Tr" and instruction.operands:
            with contextlib.suppress(TypeError, ValueError):
                tr_stack[-1] = int(instruction.operands[0])
            (block if inside else kept).append(instruction)
        elif op == "BT":
            inside = True
            has_visible = False
            has_invisible = False
            bt_tr_stack = list(tr_stack)
            block = [instruction]
        elif op == "ET" and inside:
            block.append(instruction)
            inside = False
            if has_visible and has_invisible:
                kept.extend(_filter_mixed_bt_block(block, bt_tr_stack))
            elif has_visible or not has_invisible:
                kept.extend(block)
            else:
                # Pure-invisible BT..ET dropped: preserve all persistent text/graphics state
                # operators (Tf, Tz, Tc, Tw, TL, Ts, Tr, colors, q/Q) that later blocks inherit.
                kept.extend(_extract_persistent_state(block))
            block = []
        elif inside:
            if op in TEXT_SHOW_OPS:
                if tr_stack[-1] == 3:
                    has_invisible = True
                else:
                    has_visible = True
            block.append(instruction)
        else:
            kept.append(instruction)

    if block:
        kept.extend(block)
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


def _filter_mixed_bt_block(block: list, initial_tr_stack: list[int]) -> list:
    """Within a single BT..ET mixing visible and invisible text, drop ``3 Tr`` text-show ops safely.

    Replaces invisible ``'`` / ``"`` operators with their non-drawing state/line equivalents
    (``T*`` / ``Tw Tc T*``) so ``Tlm`` stays exact. If a dropped invisible text-show op leaves
    ``Tm`` advanced before a subsequent visible ``Tj``/``TJ`` without an intervening positioning
    reset (``Td``, ``TD``, ``Tm``, ``T*``), raises ``_UnsafeMixedTextBlock`` so the caller falls
    back to a rasterized page image instead of shifting visible text coordinates.
    """
    out: list = []
    tr_stack = list(initial_tr_stack)
    dirty_tm = False
    for instruction in block:
        op = str(instruction.operator)
        if op == "q":
            tr_stack.append(tr_stack[-1])
            out.append(instruction)
        elif op == "Q":
            if len(tr_stack) > 1:
                tr_stack.pop()
            out.append(instruction)
        elif op == "Tr" and instruction.operands:
            with contextlib.suppress(TypeError, ValueError):
                tr_stack[-1] = int(instruction.operands[0])
            out.append(instruction)
        elif op in TEXT_RESET_OPS:
            dirty_tm = False
            out.append(instruction)
        elif op in TEXT_SHOW_OPS:
            if tr_stack[-1] == 3:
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


def _strip_forms(resources, seen: set, depth: int) -> None:
    if resources is None or depth > 3 or Name.XObject not in resources:
        return
    for _, xobject in resources.XObject.items():
        if xobject.get(Name.Subtype) != Name.Form or xobject.objgen in seen:
            continue
        seen.add(xobject.objgen)
        xobject.write(_strip_invisible_text(xobject))
        _strip_forms(xobject.get(Name.Resources), seen, depth + 1)


def _runs(page: Page, mediabox: list[float], scale: float) -> list[tuple[list[float], str]]:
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
    mediabox: list[float],
    rotation: int = 0,
    font=None,
):
    font = font or _glyphless_font(pdf)
    font_key = _allocate_font_key(page, font)
    prepend_q, append_Q = _q_stack_balance(page)
    page.contents_add(Stream(pdf, (b"q\n" * prepend_q)), prepend=True)
    header = ("Q\n" * append_Q) + "q\n0 Tc 0 Tw 0 Ts 100 Tz\n"
    body = "".join(_run(box, text, mediabox, rotation, font_key=font_key) for box, text in runs)
    content = (header + body + "Q\n").encode()
    page.contents_add(Stream(pdf, content), prepend=False)
    return font


def _run(
    box: list[float],
    text: str,
    mediabox: list[float],
    rotation: int = 0,
    font_key: str = FONT_KEY,
) -> str:
    """Emit a PDF invisible text run, mapping rotated-image coords back to the original PDF page."""
    x0, y0, x1, y1 = box
    size = max(1.0, (y1 - y0) * 0.85)
    stretch = 100.0 * max(1.0, x1 - x0) / (len(text) * 0.5 * size)
    y_base = y1 - 0.15 * (y1 - y0)
    mb_x0, mb_y0, mb_x1, mb_y1 = mediabox
    orig_w = mb_x1 - mb_x0
    orig_h = mb_y1 - mb_y0
    hex_text = text.encode("utf-16-be").hex().upper()

    if rotation == 90:
        # Image was rotated 90 CCW -> inverse rotates 90 CW onto original PDF page.
        # Tiny 1e-4 off-zero diagonal prevents PDFium from dropping zero-ascent vertical RTL glyphs.
        px = mb_x0 + (orig_w - y_base)
        py = mb_y1 - x0
        tm = f"0.0001 -1 1 0.0001 {px:.2f} {py:.2f}"
    elif rotation == 270:
        # Image was rotated 270 CCW (90 CW) -> inverse rotates 90 CCW onto original PDF page.
        px = mb_x0 + y_base
        py = mb_y1 - (orig_h - x0)
        tm = f"0.0001 1 -1 0.0001 {px:.2f} {py:.2f}"
    else:
        px = mb_x0 + x0
        py = mb_y1 - y_base
        tm = f"1 0 0 1 {px:.2f} {py:.2f}"

    return f"BT 3 Tr /{font_key} {size:.2f} Tf {stretch:.2f} Tz {tm} Tm <{hex_text}> Tj ET\n"


def _glyphless_font(pdf: pikepdf.Pdf):
    descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name("/GlyphLessFont"),
            Flags=4,
            FontBBox=Array([0, 0, 1000, 1000]),
            ItalicAngle=0,
            Ascent=1000,
            Descent=-200,
            CapHeight=1000,
            StemV=80,
        )
    )
    descendant = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.CIDFontType2,
            BaseFont=Name("/GlyphLessFont"),
            CIDSystemInfo=Dictionary(Registry="Adobe", Ordering="Identity", Supplement=0),
            FontDescriptor=descriptor,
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
