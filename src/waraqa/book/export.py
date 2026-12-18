"""Markdown and Word (.docx) exporters for Arabic and classical turath books.

Supports dedicated Matn, Sharh/Body, Marginalia, Footnote, Poetry couplet, Table (merged cells),
Figure, Ornament, and Code blocks with RTL WordprocessingML styles.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.sax.saxutils import escape as xml_escape

from PIL import Image

from .page import Page
from .toc import TocEntry

DEFAULT_PAGE_SEPARATOR = "--- ص {page} ---"


@dataclass
class Block:
    kind: str  # heading, matn, paragraph, couplet, marginalia, note, code, table, figure, ornament
    text: str = ""
    parts: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    spans: list[list[tuple[int, int]]] = field(default_factory=list)
    src: str = ""
    caption: str = ""
    anchor: str = ""


TEXT_TAGS = {"p": "paragraph", "h3": "heading", "blockquote": "matn", "pre": "code"}


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.block: Block | None = None
        self.buf: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        a = dict(attrs)
        if tag in TEXT_TAGS and self.block is None:
            self.block, self.buf = Block(TEXT_TAGS[tag], anchor=a.get("id") or ""), []
        elif tag == "aside" and self.block is None:
            kind = "marginalia" if a.get("class") == "margin" else "note"
            self.block, self.buf = Block(kind), []
        elif tag == "div" and a.get("class") in ("beyt", "orn"):
            self.block = Block("couplet" if a["class"] == "beyt" else "ornament")
        elif tag == "figure":
            self.block = Block("figure")
        elif tag == "table":
            self.block = Block("table")
        elif tag == "img" and self.block is not None:
            self.block.src = a.get("src") or ""
        elif tag == "tr" and self.block is not None:
            self.block.rows.append([])
            self.block.spans.append([])
        elif tag in ("span", "td", "figcaption", "caption"):
            self.buf = []
            if tag == "td" and self.block is not None and self.block.spans:
                self.block.spans[-1].append((_count(a.get("rowspan")), _count(a.get("colspan"))))

    def handle_endtag(self, tag: str) -> None:
        b = self.block
        if b is None:
            return
        text = "".join(self.buf or [])
        if tag in TEXT_TAGS and b.kind == TEXT_TAGS[tag] or tag == "aside" and b.kind in ("note", "marginalia"):
            b.text = text
            self._close()
        elif tag == "span" and b.kind == "couplet":
            b.parts.append(text)
        elif tag == "td" and b.rows:
            b.rows[-1].append(text)
        elif tag in ("figcaption", "caption"):
            b.caption = text
        elif (tag == "div" and b.kind in ("couplet", "ornament")) or tag in ("figure", "table"):
            self._close()
        if tag in ("span", "td", "figcaption", "caption"):
            self.buf = None

    def handle_data(self, data: str) -> None:
        if self.buf is not None:
            self.buf.append(data)

    def _close(self) -> None:
        if self.block is not None:
            self.blocks.append(self.block)
        self.block, self.buf = None, None


def _count(value: str | None) -> int:
    return max(1, int(value)) if value and value.isdigit() else 1


@dataclass
class Slot:
    text: str
    cell: int
    top: bool
    left: bool
    rows: int


def grid(rows: list[list[str]], spans: list[list[tuple[int, int]]]) -> list[list[Slot]]:
    out: dict[tuple[int, int], Slot] = {}
    n = 0
    for r, row in enumerate(rows):
        c = 0
        for k, text in enumerate(row):
            while (r, c) in out:
                c += 1
            rowspan, colspan = spans[r][k] if r < len(spans) and k < len(spans[r]) else (1, 1)
            for dr in range(rowspan):
                for dc in range(colspan):
                    out[(r + dr, c + dc)] = Slot(text, n, dr == 0, dc == 0, rowspan)
            n += 1
            c += colspan
    if not out:
        return []
    height, width = max(r for r, _ in out) + 1, max(c for _, c in out) + 1
    blank = iter(range(n, n + height * width))
    return [[out.get((r, c)) or Slot("", next(blank), True, True, 1) for c in range(width)] for r in range(height)]


def blocks(
    chunks: Sequence[str], *, page_breaks: bool = False, page_numbers: Sequence[int] | None = None
) -> list[Block]:
    out: list[Block] = []
    for idx, chunk in enumerate(chunks, start=1):
        if page_breaks:
            pnum = page_numbers[idx - 1] if page_numbers is not None and idx - 1 < len(page_numbers) else idx
            out.append(Block("page_break", text=str(pnum)))
        reader = _Reader()
        reader.feed(chunk)
        reader.close()
        out.extend(reader.blocks)
    return out


def heading_levels(toc: Sequence[TocEntry]) -> dict[str, int]:
    return {e.href.partition("#")[2]: e.level for e in toc if "#" in e.href}


# ---------------------------------------------------------------- Markdown

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")
_MD_BLOCK_START = re.compile(r"^(\s*)(?:([#>+\-=])|([0-9]+)([.)]))")


def _md(text: str) -> str:
    text = _MD_SPECIAL.sub(r"\\\1", " ".join(text.split()))
    return _MD_BLOCK_START.sub(
        lambda m: f"{m.group(1)}\\{m.group(2)}" if m.group(2) else f"{m.group(1)}{m.group(3)}\\{m.group(4)}",
        text,
    )


def markdown(items: Sequence[Block], levels: dict[str, int] | None = None, title: str | None = None) -> str:
    levels = levels or {}
    out: list[str] = [f"# {_md(title)}"] if title else []
    seen_page = False
    for b in items:
        if b.kind == "page_break":
            prefix = "---\n\n" if seen_page else ""
            seen_page = True
            out.append(f"{prefix}<!-- page {b.text} -->")
        elif b.kind == "heading":
            out.append("#" * (1 + levels.get(b.anchor, 3)) + " " + _md(b.text))
        elif b.kind == "matn":
            out.append("> **[متن]** " + _md(b.text))
        elif b.kind == "paragraph":
            out.append(_md(b.text))
        elif b.kind == "couplet":
            out.append("  \n".join(_md(p) for p in b.parts))
        elif b.kind == "marginalia":
            out.append("> **[حاشية]** " + _md(b.text))
        elif b.kind == "note":
            out.append("> " + _md(b.text))
        elif b.kind == "code":
            fence = "````" if "```" in b.text else "```"
            out.append(f"{fence}\n{b.text}\n{fence}")
        elif b.kind == "table" and b.rows:
            rows = [[_md(x.text) if x.top and x.left else "" for x in r] for r in grid(b.rows, b.spans)]
            width = max(len(r) for r in rows)
            table = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
            table += ["| " + " | ".join(r) + " |" for r in rows[1:]]
            out.extend(([_md(b.caption)] if b.caption else []) + ["\n".join(table)])
        elif b.kind == "figure":
            out.append(f"![{_md(b.caption)}]({b.src})" + (f"\n\n{_md(b.caption)}" if b.caption else ""))
        elif b.kind == "ornament":
            out.append("* * *")
    return "\n\n".join(x for x in out if x.strip()) + "\n"


def write_markdown(
    path: str | Path,
    chunks: Sequence[str],
    toc: Sequence[TocEntry],
    title: str,
    *,
    page_breaks: bool = False,
    page_numbers: Sequence[int] | None = None,
) -> None:
    Path(path).write_text(
        markdown(blocks(chunks, page_breaks=page_breaks, page_numbers=page_numbers), heading_levels(toc), title),
        encoding="utf-8",
    )


# ---------------------------------------------------------------- Per-page JSONL & plain text


def format_page_separator(template: str, page: int, printed_page: str | None = None) -> str:
    """Format a user-provided CLI/API page separator supporting ``{page}``, ``{printed_page}``, ``\\n``, ``\\t``."""
    rendered = template.replace("\\n", "\n").replace("\\t", "\t")
    return rendered.format(page=page, printed_page=printed_page or str(page))


def write_jsonl(path: str | Path, pages: Sequence[Page]) -> None:
    """Write one compact JSON object per physical page (``page``, ``name``, ``printed_page``, ``text``, ``parts``)."""
    lines = [json.dumps(p.to_record(page=idx), ensure_ascii=False) for idx, p in enumerate(pages, start=1)]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_text(path: str | Path, pages: Sequence[Page], *, page_separator: str = DEFAULT_PAGE_SEPARATOR) -> None:
    """Write strict per-page UTF-8 plain text with a configurable page separator."""
    parts: list[str] = []
    for idx, p in enumerate(pages, start=1):
        pnum = p.page_number if p.page_number is not None else idx
        body = p.text
        if page_separator:
            header = format_page_separator(page_separator, pnum, p.printed_page)
            parts.append(f"{header}\n{body}" if body else header)
        else:
            parts.append(body)
    Path(path).write_text("\n\n".join(parts) + ("\n" if parts else ""), encoding="utf-8")


# ---------------------------------------------------------------- Word (.docx)

W_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
FONT = "Traditional Arabic"
LATIN = re.compile(r"[A-Za-z](?:[A-Za-z0-9 .,:;'\"()\-/&%+=?!]*[A-Za-z0-9)%.])?")
BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
EMU_PER_PIXEL = 914400 / 200
TEXT_WIDTH_EMU = int(6.2 * 914400)


def _x(text: str) -> str:
    return xml_escape(BAD_XML.sub("", text), {'"': "&quot;"})


def _runs(text: str, rtl: bool = True, props: str = "") -> str:
    def run(t: str, right_to_left: bool) -> str:
        rpr = props + ("<w:rtl/>" if right_to_left else "")
        return f'<w:r>{f"<w:rPr>{rpr}</w:rPr>" if rpr else ""}<w:t xml:space="preserve">{_x(t)}</w:t></w:r>'

    if not rtl:
        return run(text, False)
    out, pos = [], 0
    for m in LATIN.finditer(text):
        if m.start() > pos:
            out.append(run(text[pos : m.start()], True))
        out.append(run(m.group(), False))
        pos = m.end()
    if pos < len(text):
        out.append(run(text[pos:], True))
    return "".join(out)


def _para(text: str, style: str | None = None, rtl: bool = True, extra: str = "") -> str:
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + extra
    return f"<w:p>{f'<w:pPr>{ppr}</w:pPr>' if ppr else ''}{_runs(text, rtl)}</w:p>"


def _cell(content: str, width: int, merge: str = "") -> str:
    return f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{merge}</w:tcPr>{content}</w:tc>'


def _table(
    rows: list[list[str]], borders: bool, cell_style: str | None, spans: list[list[tuple[int, int]]] | None = None
) -> str:
    full = grid(rows, spans or [])
    width = max(len(r) for r in full)
    total = 9000
    col = total // width
    line = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
    edges = ("top", "left", "bottom", "right", "insideH", "insideV")
    tbl_borders = "".join(line.format(e) for e in edges) if borders else ""
    columns = f'<w:gridCol w:w="{col}"/>' * width
    out = [
        f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
        f'<w:tblBorders>{tbl_borders}</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr>'
        f"<w:tblGrid>{columns}</w:tblGrid>"
    ]
    for r in full:
        tcs = []
        c = 0
        while c < len(r):
            slot, n = r[c], 1
            while c + n < len(r) and r[c + n].cell == slot.cell:
                n += 1
            merge = (f'<w:gridSpan w:val="{n}"/>' if n > 1 else "") + (
                "" if slot.rows == 1 else '<w:vMerge w:val="restart"/>' if slot.top else "<w:vMerge/>"
            )
            tcs.append(_cell(_para(slot.text if slot.top else "", cell_style), col * n, merge))
            c += n
        out.append("<w:tr>" + "".join(tcs) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def _picture(rel: str, k: int, size: tuple[int, int], max_height: float, alt: str) -> str:
    cx, cy = size[0] * EMU_PER_PIXEL, size[1] * EMU_PER_PIXEL
    shrink = min(1.0, TEXT_WIDTH_EMU / cx, max_height * 914400 / cy)
    cx, cy = int(cx * shrink), int(cy * shrink)
    return (
        '<w:p><w:pPr><w:pStyle w:val="Figure"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{k}" name="Picture {k}" descr="{_x(alt)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
        f'<pic:nvPicPr><pic:cNvPr id="{k}" name="Picture {k}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def _style(sid: str, name: str, ppr: str = "", rpr: str = "", based: str = "Normal", extra: str = "") -> str:
    base = f'<w:basedOn w:val="{based}"/>' if based else ""
    return (
        f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>{base}{extra}<w:qFormat/>'
        f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>"
    )


def _heading_style(level: int, size: int) -> str:
    return _style(
        f"Heading{level}",
        f"heading {level}",
        f'<w:keepNext/><w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="{level - 1}"/>',
        f'<w:b/><w:bCs/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>',
        extra='<w:next w:val="Normal"/>',
    )


STYLES = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W_NS}>'
    "<w:docDefaults><w:rPrDefault><w:rPr>"
    f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="{FONT}" w:eastAsia="{FONT}"/>'
    '<w:sz w:val="24"/><w:szCs w:val="32"/><w:lang w:val="en-US" w:bidi="ar-SA"/>'
    "</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>"
    '<w:bidi/><w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>'
    "</w:pPr></w:pPrDefault></w:docDefaults>"
    + _style("Normal", "Normal", based="", extra="").replace(
        '<w:style w:type="paragraph"', '<w:style w:type="paragraph" w:default="1"', 1
    )
    + _style("Title", "Title", '<w:spacing w:after="480"/><w:jc w:val="center"/>', '<w:b/><w:bCs/><w:szCs w:val="52"/>')
    + _heading_style(1, 42)
    + _heading_style(2, 36)
    + _heading_style(3, 32)
    + _style(
        "Matn",
        "Matn",
        '<w:shd w:val="clear" w:color="auto" w:fill="F8F6F0"/>'
        '<w:pBdr><w:right w:val="single" w:sz="12" w:space="8" w:color="555555"/></w:pBdr>'
        '<w:ind w:right="240" w:left="240"/><w:spacing w:before="120" w:after="160"/>',
        '<w:bCs/><w:szCs w:val="34"/>',
    )
    + _style(
        "Marginalia",
        "Marginalia",
        '<w:pBdr><w:right w:val="dashed" w:sz="6" w:space="6" w:color="888888"/></w:pBdr><w:ind w:right="360"/>',
        '<w:sz w:val="20"/><w:szCs w:val="26"/><w:color w:val="333333"/>',
    )
    + _style("Verse", "Verse", '<w:spacing w:after="0"/><w:jc w:val="center"/>')
    + _style(
        "Note",
        "Footnote",
        '<w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="999999"/></w:pBdr>',
        '<w:sz w:val="20"/><w:szCs w:val="24"/>',
    )
    + _style(
        "Code",
        "Code",
        '<w:shd w:val="clear" w:color="auto" w:fill="F4F4F4"/><w:bidi w:val="0"/>'
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>',
        '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="20"/>',
    )
    + _style("TableText", "Table text", '<w:spacing w:after="0"/><w:jc w:val="center"/>')
    + _style(
        "FootnoteText",
        "footnote text",
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>',
        '<w:sz w:val="20"/><w:szCs w:val="24"/>',
    )
    + (
        '<w:style w:type="character" w:styleId="FootnoteReference"><w:name w:val="footnote reference"/>'
        '<w:rPr><w:vertAlign w:val="superscript"/></w:rPr></w:style>'
    )
    + _style("Figure", "Figure", '<w:keepNext/><w:jc w:val="center"/>')
    + _style("Caption", "caption", '<w:jc w:val="center"/>', '<w:i/><w:iCs/><w:sz w:val="20"/><w:szCs w:val="24"/>')
    + "</w:styles>"
)


def _footnotes_xml(notes: Sequence[str]) -> str:
    separators = (
        '<w:footnote w:type="separator" w:id="-1"><w:p><w:pPr>'
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
        "<w:r><w:separator/></w:r></w:p></w:footnote>"
        '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:pPr>'
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
        "<w:r><w:continuationSeparator/></w:r></w:p></w:footnote>"
    )
    items = "".join(
        f'<w:footnote w:id="{idx}"><w:p><w:pPr><w:pStyle w:val="FootnoteText"/></w:pPr>'
        '<w:r><w:rPr><w:rStyle w:val="FootnoteReference"/><w:rtl/></w:rPr><w:footnoteRef/></w:r>'
        f"{_runs(' ' + text, rtl=True)}</w:p></w:footnote>"
        for idx, text in enumerate(notes, start=1)
    )
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:footnotes {W_NS}>{separators}{items}</w:footnotes>'
    )


def docx_bytes(
    items: Sequence[Block],
    levels: dict[str, int],
    title: str,
    asset_dir: str | Path,
) -> bytes:
    body: list[str] = [_para(title, "Title")] if title else []
    media: dict[str, tuple[str, bytes]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    verses: list[list[str]] = []
    footnotes: list[str] = []
    anchor_idx: int | None = None

    def close_verses() -> None:
        if verses:
            body.append(_table(verses, borders=False, cell_style="Verse"))
            body.append(_para("", extra='<w:spacing w:after="0"/>'))
            verses.clear()

    def image(src: str) -> str | None:
        if src not in media:
            path = Path(asset_dir) / unquote(src)
            if not path.is_file():
                path = Path(asset_dir) / src
            if not path.is_file():
                return None
            data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                sizes[src] = im.size
            media[src] = (f"rIdImg{len(media) + 1}", data)
        return media[src][0]

    seen_page = False
    for b in items:
        if b.kind != "couplet":
            close_verses()
        if b.kind == "page_break":
            if seen_page:
                body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            seen_page = True
            anchor_idx = None
        elif b.kind == "heading":
            body.append(_para(b.text, f"Heading{levels.get(b.anchor, 3)}"))
            anchor_idx = len(body) - 1
        elif b.kind == "matn":
            body.append(_para(b.text, "Matn"))
            anchor_idx = len(body) - 1
        elif b.kind == "paragraph":
            body.append(_para(b.text))
            anchor_idx = len(body) - 1
        elif b.kind == "couplet":
            verses.append(b.parts)
        elif b.kind == "marginalia":
            body.append(_para(b.text, "Marginalia"))
            anchor_idx = len(body) - 1
        elif b.kind == "note":
            fn_id = len(footnotes) + 1
            footnotes.append(b.text)
            ref_run = (
                f'<w:r><w:rPr><w:rStyle w:val="FootnoteReference"/><w:rtl/></w:rPr>'
                f'<w:footnoteReference w:id="{fn_id}"/></w:r>'
            )
            if anchor_idx is not None and body[anchor_idx].endswith("</w:p>"):
                body[anchor_idx] = body[anchor_idx][: -len("</w:p>")] + ref_run + "</w:p>"
            else:
                body.append(f"<w:p>{ref_run}</w:p>")
                anchor_idx = len(body) - 1
        elif b.kind == "code":
            body.extend(_para(line, "Code", rtl=False) for line in b.text.split("\n"))
        elif b.kind == "table" and b.rows:
            if b.caption:
                body.append(_para(b.caption, "Caption"))
            body.append(_table(b.rows, borders=True, cell_style="TableText", spans=b.spans))
            body.append(_para("", extra='<w:spacing w:after="0"/>'))
        elif b.kind in ("figure", "ornament"):
            rel = image(b.src)
            if rel is None:
                continue
            max_height = 8.0 if b.kind == "figure" else 0.5
            body.append(_picture(rel, len(body) + 1, sizes[b.src], max_height, b.caption))
            if b.caption:
                body.append(_para(b.caption, "Caption"))
                anchor_idx = len(body) - 1
    close_verses()

    section = (
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="708" w:footer="708" w:gutter="0"/>'
        "<w:bidi/></w:sectPr>"
    )
    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W_NS}><w:body>'
        + "".join(body)
        + section
        + "</w:body></w:document>"
    )
    rels = "".join(
        f'<Relationship Id="{rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="media/image{k}.png"/>'
        for k, (rel, _) in enumerate(media.values(), 1)
    )
    fn_override = (
        '<Override PartName="/word/footnotes.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        if footnotes
        else ""
    )
    fn_rel = (
        '<Relationship Id="rIdFootnotes" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" '
        'Target="footnotes.xml"/>'
        if footnotes
        else ""
    )
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            f"{fn_override}"
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/'
            'core-properties" Target="docProps/core.xml"/></Relationships>'
        ),
        "docProps/core.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{_x(title)}</dc:title><dc:language>ar</dc:language><dc:creator>Waraqa</dc:creator>"
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{modified}</dcterms:modified></cp:coreProperties>'
        ),
        "word/_rels/document.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            f'styles" Target="styles.xml"/>{fn_rel}{rels}</Relationships>'
        ),
        "word/document.xml": document,
        "word/styles.xml": STYLES,
    }
    if footnotes:
        files["word/footnotes.xml"] = _footnotes_xml(footnotes)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
        for k, (_, data) in enumerate(media.values(), 1):
            z.writestr(f"word/media/image{k}.png", data, compress_type=zipfile.ZIP_STORED)
    return buffer.getvalue()


def write_docx(
    path: str | Path,
    chunks: Sequence[str],
    toc: Sequence[TocEntry],
    title: str,
    asset_dir: str | Path,
    *,
    page_breaks: bool = False,
    page_numbers: Sequence[int] | None = None,
) -> None:
    Path(path).write_bytes(
        docx_bytes(
            blocks(chunks, page_breaks=page_breaks, page_numbers=page_numbers),
            heading_levels(toc),
            title,
            asset_dir,
        )
    )
