"""One page, analysed: its lines (box, text, role), reading order, couplets and assets (pictures, tables, ...)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .roles import OUT_OF_FLOW, Role


@dataclass
class Line:
    box: tuple[int, int, int, int]
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed, for the searchable PDF's text layer
    role: Role = Role.BODY
    start: bool = False  # starts a paragraph (or heading, matn block, footnote, couplet)
    reader: str = "waraqa"  # "english" when the English fallback reader's text was kept


@dataclass
class Asset:
    label: str  # picture, table, formula, ornament
    box: tuple[int, int, int, int]
    file: str  # image file name inside the book's assets
    score: float
    cells: list[list[str]] = field(default_factory=list)  # tables: rows of cells, right to left
    spans: list[list[list[int]]] = field(default_factory=list)  # tables: [rowspan, colspan] per cell
    caption_lines: list[int] = field(default_factory=list)
    text: bool = False  # picture made mostly of text lines (chart of labelled boxes)


@dataclass
class Source:
    """Where a page came from (PDF pages only)."""

    pdf: str
    index: int  # 0-based page index in the PDF
    scale: float  # pixels per PDF point of the rendered image
    has_text: bool  # the PDF page already carries real text (no text layer needed)
    scan: bool  # the page is one big image


@dataclass
class Page:
    name: str
    width: int
    height: int
    lines: list[Line]
    order: list[int]
    pairs: list[tuple[int, int]]  # couplets: (right half, left half)
    assets: list[Asset]
    source: Source | None = None
    entries: list[tuple[int, int]] = field(default_factory=list)  # contents rows: (title, page number)
    rotation: int = 0  # CCW degrees applied by auto-orientation (0, 90, or 270)
    source_name: str | None = None  # original input stem or PDF page label preserved separately from artifact ID
    source_path: str | None = None  # original input file path (standalone images and PDFs)

    def in_order(self) -> list[Line]:
        order = self.order if self.order else list(range(len(self.lines)))
        return [self.lines[i] for i in order]

    @property
    def page_number(self) -> int | None:
        """1-based page number from the source PDF, or None for standalone images."""
        return self.source.index + 1 if self.source is not None else None

    @property
    def printed_page(self) -> str | None:
        """Detected printed page number on this page, if any."""
        nums = [line.text.strip() for line in self.in_order() if line.role == Role.PAGE_NUMBER and line.text.strip()]
        return " ".join(nums) if nums else None

    @property
    def text(self) -> str:
        """Reading-order plain text of this physical page (excluding running headers and page numbers)."""
        return self.plain_text(include_headers=False)

    def plain_text(self, *, include_headers: bool = False) -> str:
        """Reading-order plain text of this exact physical page."""
        order = self.order if self.order else list(range(len(self.lines)))
        partner = {a: b for a, b in self.pairs} | {b: a for a, b in self.pairs}
        done: set[int] = set()
        out: list[str] = []
        skip = (OUT_OF_FLOW - {Role.HEADER, Role.PAGE_NUMBER}) if include_headers else OUT_OF_FLOW
        pending_tables = sorted(
            (a for a in self.assets if a.label == "table" and any(c.strip() for row in a.cells for c in row)),
            key=lambda a: a.box[1],
        )

        def _emit_table(asset: Asset) -> None:
            for row in asset.cells:
                joined = " | ".join(cell.strip() for cell in row if cell.strip())
                if joined:
                    out.append(joined)

        for i in order:
            if i in done:
                continue
            line = self.lines[i]
            if line.role in skip or not line.text.strip():
                continue
            if line.role in (Role.MARGINALIA, Role.FOOTNOTE, Role.PAGE_NUMBER):
                while pending_tables:
                    _emit_table(pending_tables.pop(0))
            elif line.role not in (Role.HEADER, Role.MATN):
                while pending_tables and pending_tables[0].box[1] < line.box[1]:
                    _emit_table(pending_tables.pop(0))
            if line.role == Role.POETRY and i in partner:
                b = partner[i]
                done |= {i, b}
                out.append(f"{line.text.strip()}   {self.lines[b].text.strip()}")
            else:
                done.add(i)
                out.append(line.text.strip())
        while pending_tables:
            _emit_table(pending_tables.pop(0))
        return "\n".join(out)

    def parts(self) -> dict[str, Any]:
        """Semantic text groups on this physical page in reading order."""
        order = self.order if self.order else list(range(len(self.lines)))
        partner = {a: b for a, b in self.pairs} | {b: a for a, b in self.pairs}
        done: set[int] = set()
        grouped: dict[str, Any] = {
            "headers": [],
            "headings": [],
            "matn": [],
            "body": [],
            "poetry": [],
            "marginalia": [],
            "footnotes": [],
            "tables": [
                asset.cells
                for asset in self.assets
                if asset.label == "table" and any(c.strip() for row in asset.cells for c in row)
            ],
        }
        for i in order:
            if i in done:
                continue
            line = self.lines[i]
            txt = line.text.strip()
            if not txt:
                continue
            if line.role == Role.HEADER:
                grouped["headers"].append(txt)
            elif line.role == Role.HEADING:
                grouped["headings"].append(txt)
            elif line.role == Role.MATN:
                grouped["matn"].append(txt)
            elif line.role == Role.MARGINALIA:
                grouped["marginalia"].append(txt)
            elif line.role == Role.FOOTNOTE:
                grouped["footnotes"].append(txt)
            elif line.role == Role.POETRY:
                if i in partner:
                    b = partner[i]
                    done |= {i, b}
                    grouped["poetry"].append([txt, self.lines[b].text.strip()])
                else:
                    grouped["poetry"].append([txt])
            elif line.role in (Role.BODY, Role.SHARH, Role.CAPTION, Role.CODE):
                grouped["body"].append(txt)
            done.add(i)
        return grouped

    def to_record(self, page: int | None = None) -> dict[str, Any]:
        """Compact per-page record written to ``book.jsonl``."""
        record: dict[str, Any] = {
            "page": self.page_number if self.page_number is not None else page,
            "name": self.name,
            "printed_page": self.printed_page,
            "text": self.text,
            "parts": self.parts(),
        }
        if self.source_name is not None:
            record["source_name"] = self.source_name
        if self.source_path is not None:
            record["source_path"] = self.source_path
        return record

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for line in d["lines"]:
            line["role"] = str(line["role"])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Page:
        return cls(
            name=d["name"],
            width=d["width"],
            height=d["height"],
            lines=[Line(**{**x, "box": tuple(x["box"]), "role": Role(x["role"])}) for x in d["lines"]],
            order=list(d["order"]),
            pairs=[tuple(p) for p in d["pairs"]],  # type: ignore[misc]
            assets=[Asset(**{**a, "box": tuple(a["box"])}) for a in d["assets"]],
            source=Source(**d["source"]) if d.get("source") else None,
            entries=[tuple(e) for e in d.get("entries", [])],  # type: ignore[misc]
            rotation=int(d.get("rotation", 0)),
            source_name=d.get("source_name"),
            source_path=d.get("source_path"),
        )
