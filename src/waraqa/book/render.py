"""Pages -> XHTML, one chunk per page, with first-class classical turath layer rendering.

Renders per page:
- Matn (``<blockquote class="matn">``) before Sharh/Body (``<p>`` / ``<p class="sharh">``)
- Poetry couplets (``<div class="beyt">``)
- Marginalia / hawashi (``<aside class="margin">``) followed by Footnotes (``<aside class="fn">``)
- Tables (with rowspan/colspan), figures with captions, ornaments, and LTR code blocks.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from urllib.parse import quote

from .geometry import contains_center, line_height
from .page import (
    Asset,
    Line,
    Page,
    _anchor_transition_box,
    _is_minor_column_graze,
    _spans_both_columns,
    _x_overlaps,
    column_continuation_end_y,
    flow_run_metadata,
    flow_run_section_end_ys,
    incoming_column_bounds,
    outgoing_column_bounds,
    plan_inline_assets,
    should_emit_unanchored,
    should_emit_unanchored_before_box,
    should_flush_on_run_change,
    spread_sides,
)
from .roles import OUT_OF_FLOW, Role
from .rules import columns

NOTE_START = re.compile(r"^[\(\[]?[0-9۰-۹٠-٩*]")
TERM_NOTE = re.compile(r"^[^.:]{1,40}\.\s*[0-9۰-۹٠-٩]{1,3}\s*:")
NOTE_INSIDE = re.compile(r"\s(?=[^\s.:]{2,40}\s?\.\s*[0-9۰-۹٠-٩]{1,3}\s*:)")
NUMBER_START = re.compile(r"^[0-9۰-۹٠-٩]")

CSS = (
    "body{direction:rtl;font-family:'Amiri','Traditional Arabic',serif;line-height:1.9}"
    " blockquote.matn{margin:.6em 0;padding:.5em .9em;border-right:3px solid #555;background:#f8f6f0}"
    " p.sharh{margin:.5em 0}"
    " .beyt{display:flex;justify-content:space-between;margin:.2em 2em} .beyt span{width:45%;text-align:center}"
    " figure{text-align:center} figure img{max-width:100%} .orn{text-align:center} .orn img{max-height:2em}"
    " aside.margin{font-size:.88em;border-right:2px dashed #888;padding-right:.7em;margin:.4em 0;color:#333}"
    " aside.fn{font-size:.85em;border-top:1px solid #999;padding-top:.2em}"
    " table{border-collapse:collapse;margin:auto} td{border:1px solid #888;padding:.2em .5em}"
    " pre{direction:ltr;text-align:left;background:#f4f4f4;padding:.5em;white-space:pre-wrap}"
    " .page-marker{margin:1.5em 0 .6em;padding:.25em .7em;border-top:1px solid #ccc;color:#666;font-size:.85em}"
)


def html_document(title: str, body: str) -> str:
    return (
        f'<html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>{escape(title)}</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


@dataclass
class Heading:
    text: str
    chunk: int
    anchor: str


@dataclass
class _Flow:
    """Open paragraph lines, matn block lines, marginalia, and footnotes across page boundaries."""

    para: list[str] = field(default_factory=list)
    para_class: str = ""
    para_chunk: int | None = None
    matn: list[str] = field(default_factory=list)
    margins: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class BookRenderer:
    def __init__(self, *, page_breaks: bool = False) -> None:
        self.page_breaks = page_breaks
        self.headings: list[Heading] = []
        self.chunks: list[str] = []
        self._flow = _Flow()
        self._source: str | None = None
        self._page_index: int | None = None

    def render(self, pages: Sequence[Page]) -> list[str]:
        for page in pages:
            source = page.source.pdf if page.source else None
            page_index = page.source.index if page.source else None
            discontinuous = source != self._source or (
                source is not None and self._page_index is not None and page_index != self._page_index + 1
            )
            if self.chunks and discontinuous:
                self._close()
            self._source = source
            self._page_index = page_index
            self.chunks.append(self._page(page.layout_page()))
            if self.page_breaks:
                self._close()
        self._close()
        if not self.page_breaks and len(self.chunks) > 1:
            self._compact_empty_chunks()
        return self.chunks

    def _compact_empty_chunks(self) -> None:
        kept_indices = [idx for idx, chunk in enumerate(self.chunks) if chunk.strip()]
        if not kept_indices or len(kept_indices) == len(self.chunks):
            return
        remap = {old: new for new, old in enumerate(kept_indices)}
        self.chunks = [self.chunks[idx] for idx in kept_indices]
        for heading in self.headings:
            if heading.chunk in remap:
                heading.chunk = remap[heading.chunk]

    def _close(self) -> None:
        owner = self._flow.para_chunk
        tail = self._flush_all()
        if not (self.chunks and tail):
            return
        target = owner if owner is not None and owner < len(self.chunks) and not self.chunks[owner].strip() else -1
        self.chunks[target] = "\n".join(part for part in (self.chunks[target], *tail) if part)

    def _flush_matn(self) -> list[str]:
        f = self._flow
        if not f.matn:
            return []
        html = f'<blockquote class="matn">{escape(" ".join(f.matn))}</blockquote>'
        f.matn = []
        return [html]

    def _flush_para(self) -> list[str]:
        f = self._flow
        if not f.para:
            return []
        cls = f' class="{f.para_class}"' if f.para_class else ""
        html = f"<p{cls}>{escape(' '.join(f.para))}</p>"
        f.para, f.para_class, f.para_chunk = [], "", None
        return [html]

    def _flush_parts(self) -> list[str]:
        f = self._flow
        out = self._flush_matn() + self._flush_para() + f.margins + f.notes
        f.margins, f.notes = [], []
        return out

    def _flush_all(self) -> list[str]:
        return self._flush_parts()

    def _page(self, p: Page) -> str:
        out: list[str] = []
        lines = p.lines
        has_matn = any(line.role == Role.MATN for line in lines)
        partner = {a: b for a, b in p.pairs} | {b: a for a, b in p.pairs}
        in_asset = {
            i
            for a in p.assets
            if a.label in ("table", "picture") and not a.text
            for i, x in enumerate(lines)
            if contains_center(a.box, x.box)
        }
        caption_of = {i: k for k, a in enumerate(p.assets) for i in a.caption_lines}
        anchored, unanchored = plan_inline_assets(
            p.order,
            lines,
            p.assets,
            anchor_asset=lambda a: a.label in ("table", "picture") and not a.text,
        )
        emitted_assets: set[int] = set()
        flow_indices = [
            i
            for i in p.order
            if i not in in_asset
            and i not in caption_of
            and lines[i].role not in OUT_OF_FLOW
            and lines[i].role not in (Role.MARGINALIA, Role.FOOTNOTE, Role.MATN)
        ]
        line_sides, asset_sides = spread_sides(lines, p.assets, p.width, p.height)
        line_to_run, run_bounds, run_is_heading = flow_run_metadata(p.order, lines, flow_indices, line_sides=line_sides)
        run_sides = [0] * len(run_bounds)
        run_y2 = [b[1] for b in run_bounds]
        for idx in flow_indices:
            r = line_to_run[idx]
            run_sides[r] = line_sides[idx]
            run_y2[r] = max(run_y2[r], lines[idx].box[3])
        run_section_end_y = flow_run_section_end_ys(
            lines,
            flow_indices,
            line_to_run,
            run_bounds,
            run_is_heading,
            page_width=p.width,
            page_height=p.height,
            line_sides=line_sides,
            unanchored_assets=[(asset_sides[k], p.assets[k].box) for k in unanchored],
        )
        flow_pos = {idx: pos for pos, idx in enumerate(flow_indices)}
        flow_boxes = [lines[idx].box for idx in flow_indices]
        flow_sides = [line_sides[idx] for idx in flow_indices]
        prev_run: int | None = None
        seen_side_note = False
        done: set[int] = set()

        def flush() -> None:
            owner = self._flow.para_chunk
            parts = self._flush_parts()
            if not parts:
                return
            if owner is not None and owner < len(self.chunks) and not self.chunks[owner].strip():
                self.chunks[owner] = "\n".join(parts)
            else:
                out.extend(parts)

        code: list[str] = []

        def close_code() -> None:
            if code:
                out.append(f"<pre>{escape(chr(10).join(code))}</pre>")
                code.clear()

        def emit_asset(k: int) -> None:
            if k in emitted_assets:
                return
            emitted_assets.add(k)
            if self._flow.matn:
                out.extend(self._flush_matn())
            close_code()
            flush()
            out.append(_asset_html(p.assets[k], lines))

        flow_seen = 0
        active_side: int | None = None

        def _flush_side_unanchored_before_note(curr_side: int, note_y0: int) -> None:
            future_boxes = [
                flow_boxes[j]
                for j in range(flow_seen, len(flow_boxes))
                if flow_sides[j] == curr_side and flow_indices[j] not in done
            ]
            if not future_boxes:
                for k in unanchored:
                    if k not in emitted_assets and asset_sides[k] == curr_side:
                        emit_asset(k)
            else:
                for k in unanchored:
                    if (
                        k not in emitted_assets
                        and asset_sides[k] == curr_side
                        and p.assets[k].box[1] < note_y0
                        and not any(_x_overlaps(p.assets[k].box, fb) for fb in future_boxes)
                    ):
                        emit_asset(k)

        def _switch_side(next_side: int) -> None:
            nonlocal active_side, seen_side_note
            if active_side is not None and active_side != next_side:
                if seen_side_note:
                    close_code()
                    flush()
                    seen_side_note = False
                for k in unanchored:
                    if k not in emitted_assets and asset_sides[k] == active_side:
                        emit_asset(k)
            elif active_side is None and next_side > 0:
                for k in unanchored:
                    if k not in emitted_assets and asset_sides[k] < next_side:
                        emit_asset(k)
            active_side = next_side

        anchored_indices = [k for ks in anchored.values() for k in ks]

        def _flush_unanchored_before_anchor(k: int) -> None:
            side_k = asset_sides[k]
            anchor_box = p.assets[k].box
            future_boxes = [
                flow_boxes[j]
                for j in range(flow_seen, len(flow_boxes))
                if flow_sides[j] == side_k and flow_indices[j] not in done
            ]
            future_boxes.extend(
                p.assets[m].box
                for m in anchored_indices
                if m != k and m not in emitted_assets and asset_sides[m] == side_k
            )
            target_col: tuple[int, int] | None = None
            if prev_run is not None and run_sides[prev_run] == side_k:
                sec_end = run_section_end_y[prev_run]
                upcoming_runs: list[tuple[tuple[int, int, int], bool]] = []
                seen_upcoming: set[int] = set()
                for j in range(flow_seen, len(flow_indices)):
                    if flow_sides[j] == side_k and flow_indices[j] not in done:
                        nxt_r = line_to_run[flow_indices[j]]
                        if nxt_r not in seen_upcoming:
                            seen_upcoming.add(nxt_r)
                            upcoming_runs.append((run_bounds[nxt_r], run_is_heading[nxt_r]))
                effective_anchor_box, is_disjoint_col = _anchor_transition_box(
                    run_bounds[prev_run], anchor_box, upcoming_runs, section_end_y=sec_end
                )
                is_section_end = sec_end is not None and anchor_box[1] >= sec_end
                is_col_transition = is_disjoint_col and anchor_box[1] < run_y2[prev_run]
                if not is_disjoint_col:
                    target_col = (run_bounds[prev_run][0], run_bounds[prev_run][2])
                if is_section_end or is_col_transition:
                    prior_runs = [
                        (run_bounds[r], run_section_end_y[r])
                        for r in range(prev_run - 1, -1, -1)
                        if run_sides[r] == side_k
                    ]
                    outgoing_bounds = outgoing_column_bounds(
                        run_bounds[prev_run], effective_anchor_box, prior_runs, section_end_y=sec_end
                    )
                    prev_span = (outgoing_bounds[0], 0, outgoing_bounds[2], 0)
                    anchor_bounds = incoming_column_bounds(
                        outgoing_bounds, effective_anchor_box, upcoming_runs, section_end_y=sec_end
                    )
                    incoming_span = (anchor_bounds[0], 0, anchor_bounds[2], 0)
                    continuation_candidates: list[tuple[int, int, int] | tuple[int, int, int, int]] = list(future_boxes)
                    continuation_candidates.extend(
                        (p.assets[m].box[0], p.assets[m].box[1], p.assets[m].box[2])
                        for m in unanchored
                        if m not in emitted_assets and asset_sides[m] == side_k
                    )
                    effective_sec_end = column_continuation_end_y(
                        outgoing_bounds,
                        anchor_bounds,
                        continuation_candidates,
                        section_end_y=sec_end,
                    )
                    col_future_boxes = [
                        fb
                        for fb in future_boxes
                        if (effective_sec_end is None or fb[1] < effective_sec_end)
                        and not _spans_both_columns(
                            float(fb[0]),
                            float(fb[2]),
                            (float(prev_span[0]), float(prev_span[2])),
                            (float(incoming_span[0]), float(incoming_span[2])),
                        )
                    ]
                    future_run_bounds = [(fb[0], fb[1], fb[2]) for fb in col_future_boxes]
                    for u in unanchored:
                        if (
                            u not in emitted_assets
                            and asset_sides[u] == side_k
                            and not any(
                                not _is_minor_column_graze(
                                    p.assets[u].box, fb, (outgoing_bounds[0], outgoing_bounds[2])
                                )
                                for fb in col_future_boxes
                            )
                            and should_flush_on_run_change(
                                p.assets[u],
                                outgoing_bounds,
                                anchor_bounds,
                                prev_is_heading=run_is_heading[prev_run],
                                prev_section_end_y=effective_sec_end,
                                future_bounds=future_run_bounds,
                            )
                        ):
                            emit_asset(u)
            for u in unanchored:
                if (
                    u not in emitted_assets
                    and asset_sides[u] == side_k
                    and should_emit_unanchored_before_box(p.assets[u], anchor_box, future_boxes, target_col=target_col)
                ):
                    emit_asset(u)

        for i in p.order:
            if i in anchored:
                for k in anchored[i]:
                    if k not in emitted_assets:
                        _switch_side(asset_sides[k])
                        _flush_unanchored_before_anchor(k)
                        emit_asset(k)
            line = lines[i]
            if i in done or i in in_asset or i in caption_of or line.role in OUT_OF_FLOW:
                continue
            curr_side = line_sides[i]
            _switch_side(curr_side)
            if line.role == Role.MARGINALIA:
                _flush_side_unanchored_before_note(curr_side, line.box[1])
                self._margin(line)
                seen_side_note = True
                continue
            if line.role == Role.FOOTNOTE:
                _flush_side_unanchored_before_note(curr_side, line.box[1])
                self._note(line)
                seen_side_note = True
                continue
            if seen_side_note:
                close_code()
                flush()
                seen_side_note = False
            if line.role == Role.MATN:
                close_code()
                if self._flow.para:
                    flush()
                if line.start and self._flow.matn:
                    out.extend(self._flush_matn())
                self._flow.matn.append(line.text)
                continue

            # Leaving MATN block -> close it before assets or sharh/body
            if self._flow.matn:
                out.extend(self._flush_matn())

            curr_run = line_to_run[i]
            if prev_run is not None and curr_run != prev_run:
                prev_side = run_sides[prev_run]
                if prev_side != curr_side:
                    for k in unanchored:
                        if k not in emitted_assets and asset_sides[k] == prev_side:
                            emit_asset(k)
                else:
                    prior_runs = [
                        (run_bounds[r], run_section_end_y[r])
                        for r in range(prev_run - 1, -1, -1)
                        if run_sides[r] == prev_side
                    ]
                    outgoing_bounds = outgoing_column_bounds(
                        run_bounds[prev_run],
                        run_bounds[curr_run],
                        prior_runs,
                        section_end_y=run_section_end_y[prev_run],
                    )
                    incoming_bounds = incoming_column_bounds(
                        outgoing_bounds,
                        run_bounds[curr_run],
                        [
                            (run_bounds[r], run_is_heading[r])
                            for r in range(curr_run + 1, len(run_bounds))
                            if run_sides[r] == prev_side
                        ],
                        section_end_y=run_section_end_y[prev_run],
                    )
                    continuation_candidates = [
                        run_bounds[r] for r in range(curr_run + 1, len(run_bounds)) if run_sides[r] == prev_side
                    ]
                    continuation_candidates.extend(
                        (p.assets[m].box[0], p.assets[m].box[1], p.assets[m].box[2])
                        for m in range(len(p.assets))
                        if m not in emitted_assets and asset_sides[m] == prev_side
                    )
                    effective_sec_end = column_continuation_end_y(
                        outgoing_bounds,
                        incoming_bounds,
                        continuation_candidates,
                        section_end_y=run_section_end_y[prev_run],
                    )
                    future_runs = [
                        run_bounds[r]
                        for r in range(curr_run + 1, len(run_bounds))
                        if not run_is_heading[r]
                        and run_sides[r] == prev_side
                        and (effective_sec_end is None or run_bounds[r][1] < effective_sec_end)
                    ]
                    for k in unanchored:
                        if (
                            k not in emitted_assets
                            and asset_sides[k] == prev_side
                            and should_flush_on_run_change(
                                p.assets[k],
                                outgoing_bounds,
                                incoming_bounds,
                                prev_is_heading=run_is_heading[prev_run],
                                prev_section_end_y=effective_sec_end,
                                future_bounds=future_runs,
                            )
                        ):
                            emit_asset(k)
            prev_run = curr_run
            flow_seen = max(flow_seen, flow_pos[i] + 1)
            future_boxes = [
                flow_boxes[j]
                for j in range(flow_seen, len(flow_boxes))
                if flow_sides[j] == curr_side and flow_indices[j] not in done
            ]
            for k in unanchored:
                if (
                    k not in emitted_assets
                    and asset_sides[k] == curr_side
                    and should_emit_unanchored(p.assets[k], line, future_boxes)
                ):
                    emit_asset(k)
            if line.role == Role.CODE:
                flush()
                code.append(line.text)
                continue
            close_code()
            if line.role == Role.POETRY and i in partner:
                flush()
                a, b = i, partner[i]
                done |= {a, b}
                out.append(
                    f'<div class="beyt"><span>{escape(lines[a].text)}</span><span>{escape(lines[b].text)}</span></div>'
                )
            elif line.role == Role.HEADING:
                flush()
                text = self._heading_text(p, i, done, line_sides=line_sides, asset_sides=asset_sides)
                anchor = f"h{len(self.headings)}"
                self.headings.append(Heading(text, len(self.chunks), anchor))
                out.append(f'<h3 id="{anchor}">{escape(text)}</h3>')
            else:
                para_class = "sharh" if line.role == Role.SHARH or (has_matn and line.role == Role.BODY) else ""
                if line.start or line.role == Role.CAPTION or (self._flow.para and self._flow.para_class != para_class):
                    flush()
                if not self._flow.para:
                    self._flow.para_chunk = len(self.chunks)
                self._flow.para_class = para_class
                self._flow.para.append(line.text)

        close_code()
        if self._flow.matn:
            out.extend(self._flush_matn())
        remaining = [
            k
            for k in sorted(range(len(p.assets)), key=lambda idx: (asset_sides[idx], p.assets[idx].box[1]))
            if k not in emitted_assets
        ]
        if remaining:
            flush()
            out.extend(_asset_html(p.assets[k], lines) for k in remaining)
        elif not self._flow.para:
            out.extend(self._flow.margins)
            out.extend(self._flow.notes)
            self._flow.margins, self._flow.notes = [], []
        return "\n".join(out)

    def _margin(self, line: Line) -> None:
        margins = self._flow.margins
        if margins and not line.start and not NOTE_START.match(line.text.strip()):
            margins[-1] = margins[-1][: -len("</aside>")] + " " + escape(line.text.strip()) + "</aside>"
        else:
            margins.append(f'<aside class="margin">{escape(line.text.strip())}</aside>')

    def _note(self, line: Line) -> None:
        notes = self._flow.notes
        parts = [p for p in NOTE_INSIDE.split(line.text) if p.strip()]
        for k, part in enumerate(parts):
            if k == 0 and notes and not line.start and not NOTE_START.match(part) and not TERM_NOTE.match(part):
                notes[-1] = notes[-1][: -len("</aside>")] + " " + escape(part) + "</aside>"
            else:
                notes.append(f'<aside class="fn">{escape(part.strip())}</aside>')

    @staticmethod
    def _heading_text(
        p: Page,
        i: int,
        done: set[int],
        *,
        line_sides: Sequence[int] | None = None,
        asset_sides: Sequence[int] | None = None,
    ) -> str:
        if line_sides is None or asset_sides is None:
            line_sides, asset_sides = spread_sides(p.lines, p.assets, p.width, p.height)
        line = p.lines[i]
        text = line.text
        side = line_sides[i]
        side_asset_boxes = [p.assets[k].box for k in range(len(p.assets)) if asset_sides[k] == side]
        for j in p.order[p.order.index(i) + 1 :]:
            nxt = p.lines[j]
            h = line.box[3] - line.box[1]
            if (
                nxt.role != Role.HEADING
                or j in done
                or line_sides[j] != side
                or NUMBER_START.match(nxt.text.strip())
                or not -0.5 * h <= nxt.box[1] - line.box[3] < 0.8 * h
                or any(line.box[3] <= 0.5 * (ab[1] + ab[3]) <= nxt.box[1] for ab in side_asset_boxes)
            ):
                break
            text += " " + nxt.text
            done.add(j)
            line = nxt
        return text


def _asset_href(file: str) -> str:
    return escape(quote(file, safe="/._-~"), quote=True)


def _asset_html(a: Asset, lines: list[Line]) -> str:
    caption = " ".join(lines[i].text for i in a.caption_lines)
    if a.label == "table" and any(c.strip() for row in a.cells for c in row):
        rows = "".join(
            "<tr>" + "".join(f"<td{_span(a.spans, r, k)}>{escape(c)}</td>" for k, c in enumerate(row)) + "</tr>"
            for r, row in enumerate(a.cells)
        )
        return f"<table>{f'<caption>{escape(caption)}</caption>' if caption else ''}{rows}</table>"
    href = _asset_href(a.file)
    if a.label == "ornament":
        return f'<div class="orn"><img src="assets/{href}" alt=""/></div>'
    figcaption = f"<figcaption>{escape(caption)}</figcaption>" if caption else ""
    figure = f'<figure><img src="assets/{href}" alt="{escape(caption)}"/>{figcaption}</figure>'
    return "\n".join([figure, *(f"<p>{escape(t)}</p>" for t in _figure_text(a, lines))]) if a.text else figure


def _span(spans: list[list[list[int]]], r: int, k: int) -> str:
    if r >= len(spans) or k >= len(spans[r]):
        return ""
    rowspan, colspan = spans[r][k]
    return (f' rowspan="{rowspan}"' if rowspan > 1 else "") + (f' colspan="{colspan}"' if colspan > 1 else "")


def _figure_text(a: Asset, lines: list[Line]) -> list[str]:
    ids = [
        i
        for i, x in enumerate(lines)
        if x.role == Role.FIGURE_TEXT and i not in a.caption_lines and contains_center(a.box, x.box)
    ]
    boxes = [x.box for x in lines]
    hm = line_height([boxes[i] for i in ids])
    out: list[str] = []
    for col in columns(ids, boxes, hm):
        prev = None
        for i in sorted(col, key=lambda i: boxes[i][1]):
            b = boxes[i]
            joined = prev is not None and b[1] - prev[3] < 0.6 * hm and min(b[2], prev[2]) > max(b[0], prev[0])
            if joined:
                out[-1] += " " + lines[i].text
            else:
                out.append(lines[i].text)
            prev = b
    return [t for t in out if re.search(r"\w{2,}", t)]
