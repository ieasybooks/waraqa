"""EPUB 3 writer for Arabic books: RTL page progression, nested TOC, semantic turath styles."""

from __future__ import annotations

import re
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

from .render import CSS
from .toc import TocEntry, chunk_file, nav_html

# EPUB 3.3 §3.4.2 forbids CSS `direction` / `unicode-bidi` properties inside EPUB stylesheets (EPUBCheck CSS-001);
# directionality is declared structurally via `dir="rtl"` / `dir="ltr"` on XHTML elements and spine progression.
EPUB_CSS = re.sub(r"\bdirection\s*:\s*(?:rtl|ltr)\s*;?", "", CSS)
_HEADING_RE = re.compile(r'<h3 id="([^"]+)">(.*?)</h3>', re.DOTALL)

XHTML = (
    '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="ar" dir="rtl">'
    '<head><title>{title}</title><link rel="stylesheet" href="style.css"/></head><body>{body}</body></html>'
)


def _epub_chunk_body(body: str, levels: Mapping[str, int], margin_idx: int) -> tuple[str, int]:
    """Enrich rendered chunk HTML with EPUB 3.3 / DPUB-ARIA semantics and non-skipping heading levels."""
    body = body.replace("<pre>", '<pre dir="ltr">')
    body = body.replace('<aside class="fn">', '<aside class="fn" epub:type="footnote" role="doc-footnote">')

    def _label_margin(_match: re.Match[str]) -> str:
        nonlocal margin_idx
        margin_idx += 1
        return f'<aside class="margin" role="note" aria-label="حاشية {margin_idx}">'

    body = re.sub(r'<aside class="margin">', _label_margin, body)

    prev_level = 0

    def _rewrite_heading(match: re.Match[str]) -> str:
        nonlocal prev_level
        anchor, inner = match.group(1), match.group(2)
        raw = max(1, min(3, levels.get(anchor, 1)))
        lvl = min(raw, prev_level + 1)
        prev_level = lvl
        return f'<h{lvl} id="{anchor}">{inner}</h{lvl}>'

    body = _HEADING_RE.sub(_rewrite_heading, body)
    return body, margin_idx


def _a11y_metadata_xml(*, has_visual_assets: bool) -> str:
    visual_meta = (
        '<meta property="schema:accessMode">visual</meta>'
        '<meta property="schema:accessModeSufficient">textual,visual</meta>'
        if has_visual_assets
        else ""
    )
    return (
        '<meta property="schema:accessMode">textual</meta>'
        f"{visual_meta}"
        '<meta property="schema:accessModeSufficient">textual</meta>'
        '<meta property="schema:accessibilityFeature">readingOrder</meta>'
        '<meta property="schema:accessibilityFeature">structuralNavigation</meta>'
        '<meta property="schema:accessibilityFeature">tableOfContents</meta>'
        '<meta property="schema:accessibilityFeature">displayTransformability</meta>'
        '<meta property="schema:accessibilityHazard">none</meta>'
        '<meta property="schema:accessibilitySummary">'
        "نص عربي مستخرج آلياً بترتيب القراءة مع فهرس موضوعات وهوامش."
        "</meta>"
    )


def write_epub(
    path: str | Path, title: str, chunks: Sequence[str], toc: Sequence[TocEntry], assets: dict[str, bytes]
) -> None:
    items, spine = [], []
    levels = {e.href.partition("#")[2]: e.level for e in toc if "#" in e.href}
    margin_idx = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>",
        )
        for k, body in enumerate(chunks):
            epub_body, margin_idx = _epub_chunk_body(body, levels, margin_idx)
            z.writestr(f"OEBPS/{chunk_file(k)}", XHTML.format(title=k + 1, body=epub_body))
            items.append(f'<item id="p{k}" href="{chunk_file(k)}" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="p{k}"/>')
        for k, (name, data) in enumerate(sorted(assets.items())):
            z.writestr(f"OEBPS/assets/{name}", data)
            href = escape(quote(name, safe="/._-~"), quote=True)
            items.append(f'<item id="a{k}" href="assets/{href}" media-type="image/png"/>')
        z.writestr("OEBPS/style.css", EPUB_CSS)
        z.writestr(
            "OEBPS/nav.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="ar" dir="rtl">'
            f"<head><title>{escape(title)}</title></head>"
            f'<body><nav epub:type="toc" role="doc-toc"><h1>{escape(title)}</h1>{nav_html(toc)}</nav></body></html>',
        )
        modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        a11y_meta = _a11y_metadata_xml(has_visual_assets=bool(assets))
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id" xml:lang="ar">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:identifier id="id">urn:uuid:{uuid.uuid4()}</dc:identifier>'
            f"<dc:title>{escape(title)}</dc:title><dc:language>ar</dc:language>"
            f'<meta property="dcterms:modified">{modified}</meta>{a11y_meta}</metadata>'
            '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            f'<item id="css" href="style.css" media-type="text/css"/>{"".join(items)}</manifest>'
            f'<spine page-progression-direction="rtl">{"".join(spine)}</spine></package>',
        )
