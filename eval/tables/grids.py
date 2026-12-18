"""Canonical start positions are zero-based, from the top right."""

from __future__ import annotations

import io
import json
import re
import zipfile
from bisect import bisect_left
from collections import Counter
from html.parser import HTMLParser
from xml.etree import ElementTree

from waraqa.book import export
from waraqa.book.page import Page
from waraqa.book.render import BookRenderer, html_document

Grid = dict[tuple[int, int, int, int], str]


def starts(rows, spans) -> Grid:
    occupied = set()
    result = {}
    for r, row in enumerate(rows):
        c = 0
        for j, text in enumerate(row):
            while (r, c) in occupied:
                c += 1
            height, width = spans[r][j] if spans else (1, 1)
            result[r, c, height, width] = text
            for y in range(r, r + height):
                for x in range(c, c + width):
                    if (y, x) in occupied:
                        raise ValueError("Overlapping table spans")
                    occupied.add((y, x))
            c += width
    return result


def visible(grid: Grid) -> Grid:
    """Rows completely covered by spans have no visible separator on a PDF."""
    rows = sorted({r for r, c, h, w in grid})
    rank = {row: i for i, row in enumerate(rows)}
    return {(rank[r], c, bisect_left(rows, r + h) - rank[r], w): text for (r, c, h, w), text in grid.items()}


def dimensions(grid):
    return (max((r + h for r, c, h, w in grid), default=0), max((c + w for r, c, h, w in grid), default=0))


def structure(expected: Grid, actual: Grid):
    er, ec = dimensions(expected)
    ar, ac = dimensions(actual)
    return Counter(
        grids=1,
        exact_grids=int(expected.keys() == actual.keys()),
        missing_rows=max(0, er - ar),
        extra_rows=max(0, ar - er),
        missing_columns=max(0, ec - ac),
        extra_columns=max(0, ac - ec),
        missing_cells=len(expected.keys() - actual.keys()),
        extra_cells=len(actual.keys() - expected.keys()),
        missed_spans=sum((h, w) != (1, 1) for _, _, h, w in expected.keys() - actual.keys()),
        false_spans=sum((h, w) != (1, 1) for _, _, h, w in actual.keys() - expected.keys()),
    )


def _word_tables(content: bytes):
    with zipfile.ZipFile(io.BytesIO(content)) as doc:
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for table in root.iter(ns + "tbl"):
        rtl = table.find(f"{ns}tblPr/{ns}bidiVisual")
        if rtl is None or rtl.get(ns + "val") in ("0", "off", "false"):
            raise ValueError("Expected an RTL Word table")
        cells = {}
        active = {}
        for r, row in enumerate(table.findall(ns + "tr")):
            c = 0
            continued = {}
            for tc in row.findall(ns + "tc"):
                span = tc.find(f"{ns}tcPr/{ns}gridSpan")
                width = int(span.get(ns + "val")) if span is not None else 1
                merge = tc.find(f"{ns}tcPr/{ns}vMerge")
                text = "".join(t.text or "" for t in tc.iter(ns + "t"))
                if merge is not None and merge.get(ns + "val") != "restart":
                    origin = active[c, width]
                    if text:
                        raise ValueError("Text repeated in a Word merge continuation")
                    cells[origin, c, width][0] += 1
                    continued[c, width] = origin
                else:
                    cells[r, c, width] = [1, text]
                    if merge is not None:
                        continued[c, width] = r
                c += width
            active = continued
        yield {(r, c, h, w): t for (r, c, w), (h, t) in cells.items()}


def _direction(style, prior=None):
    for declaration in style.lower().split(";"):
        prop, _, value = declaration.partition(":")
        if prop.strip() != "direction":
            continue
        value, _, priority = value.partition("!")
        important = priority.strip() == "important"
        if important or not prior or not prior[1]:
            prior = value.strip(), important
    return prior


CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


class _TableDirection(HTMLParser):
    """Check the book's inherited direction before block parsing drops HTML attributes."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.styles = {}

    def handle_data(self, data):
        if self.stack and self.stack[-1][0] == "style":
            css = CSS_COMMENT.sub("", data).lower()
            if "@" in css and "direction" in css:
                raise ValueError("Unsupported conditional direction rules")
            for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
                if "direction" not in body:
                    continue
                for selector in map(str.strip, selectors.split(",")):
                    # Waraqa sets direction with tag selectors. Fail closed if that changes.
                    if not selector.isalpha():
                        raise ValueError(f"Unsupported direction selector {selector!r}")
                    self.styles[selector] = _direction(body, self.styles.get(selector))

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "hr", "img", "meta", "link"}:
            return
        self.stack.append((tag, dict(attrs)))
        if tag != "table":
            return
        # The head stylesheet can also set direction on the root element.
        for element, attributes in reversed(self.stack):
            inline = CSS_COMMENT.sub("", attributes.get("style") or "")
            rule = _direction(inline, self.styles.get(element))
            value = rule[0] if rule else attributes.get("dir")
            if value:
                if value.lower() == "rtl":
                    return
                break
        raise ValueError("Expected an RTL HTML table")

    def handle_endtag(self, tag):
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()


def serialized(page: Page):
    restored = Page.from_dict(json.loads(json.dumps(page.to_dict())))
    page_tables = [starts(a.cells, a.spans) for a in restored.assets if a.label == "table"]
    chunks = BookRenderer().render([restored])
    direction = _TableDirection()
    direction.feed(html_document("", "<hr/>".join(chunks)))
    direction.close()
    items = export.blocks(chunks)
    html = [starts(b.rows, b.spans) for b in items if b.kind == "table"]
    # Omit non-table blocks such as figures, which need a separate asset directory.
    word = export.docx_bytes([b for b in items if b.kind == "table"], {}, "", ".")
    return {"json": page_tables, "html": html, "docx": list(_word_tables(word))}
