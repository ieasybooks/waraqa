"""Page image in, structured Arabic / turath page out.

1. lines      DBNet line detector boxes every text line
2. regions    RT-DETRv2 layout detector finds text, headings, footnotes, matn, sharh, marginalia, pictures, tables...
3. text       Waraqa reads every line; mostly-Latin lines also run through the English fallback reader
4. layout     Rules + detector hints assign roles, reading order, paragraph starts, footnote rule & couplets
5. assets     Picture/table crops, SLANet+ table cells filled with Waraqa's lines, linked captions
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from ..alphabet import ARABIC_WORD_RE, strip_diacritics
from ..ocr import Recognition, Waraqa, flatten_alpha, to_luma_image
from . import decimals, rules
from .book_rules import edge_rows
from .couplets import CoupletModel
from .dense import retry_dense_lines
from .deskew import page_skew, retry_deskewed_lines
from .english import EnglishReader, looks_english, maybe_english
from .footnotes import apply_separator_rule
from .geometry import Box, area, contains_center, iou, line_height
from .layout_detector import LayoutDetector, Region
from .line_crop import line_crop
from .page import AnalysisFrame, Asset, AssetPlacement, Line, Page, Source
from .recovery import recover_lines
from .roles import Role, preferred_hint, resolve_commentary
from .table_marks import local_marks, read_dashes
from .table_structure import reconcile_cells
from .tables import TableMark, TableModel, grid_table, table_cells
from .text_lines import PageLines, TextLineDetector

ASSET_LABELS = {"picture", "table", "formula", "ornament"}
ASSET_MIN_SCORE = 0.5
FIGURE_LABELS = {"picture"}
CODE_LINE = re.compile(r"^[\x20-\x7e“”’‘]*[=()\[\]{}:;#\"'][\x20-\x7e“”’‘]*$")
STATEMENT = re.compile(
    r"^[\x20-\x7e“”’‘]*(\w\s*[-+*/%]?=\s*\S|^\s*(import|from|def|class|return|#include|public|private)\b|;\s*$)"
    r"[\x20-\x7e“”’‘]*$"
)
NEVER_VERSE = {Role.CODE, Role.TABLE, Role.FIGURE_TEXT, Role.PAGE_NUMBER, Role.MARGINALIA}
REGION_ROLE = {
    "text": Role.BODY,
    "list_item": Role.BODY,
    "formula": Role.BODY,
    "code": Role.CODE,
    "section_header": Role.HEADING,
    "title": Role.HEADING,
    "page_header": Role.HEADER,
    "page_footer": Role.PAGE_NUMBER,
    "footnote": Role.FOOTNOTE,
    "caption": Role.CAPTION,
    "table": Role.TABLE,
    "picture": Role.FIGURE_TEXT,
    # Waraqa classical turath layout classes
    "matn": Role.MATN,
    "sharh": Role.SHARH,
    "marginalia": Role.MARGINALIA,
}
WATERMARK_INK = (205, 235)
TEXT_PICTURE_LINES = 8
TEXT_PICTURE_SHARE = 0.6
SNIPPET_LINES = 8
TEXT_COVER = 0.5
TEXT_INK = 0.85
WHOLE_PAGE = 0.85
LETTERS = re.compile(r"[^\W\d_]{2,}")
DIGITS = "[0-9۰-۹٠-٩]+"
PAGE_OF = re.compile(
    rf"^[\s\-–—]*(?:(?:صفحة|صفحه|ص\.?|page)\s*{DIGITS}(?:\s*(?:من|از|of|/)\s*{DIGITS})?|"
    rf"{DIGITS}\s*(?:من|از|of)\s*{DIGITS})[\s\-–—]*$",
    re.IGNORECASE,
)
BARE_NUMBER = re.compile(rf"^[\s\-–—]*{DIGITS}[\s\-–—]*$")


@dataclass(frozen=True)
class PageOptions:
    dense_lines: bool = False
    max_image_side: int | None = None
    recover_lines: bool = False
    deskew_lines: bool = False

    def __post_init__(self) -> None:
        limit = self.max_image_side
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_image_side must be a positive integer")


DEFAULT_OPTIONS = PageOptions()


@dataclass
class Models:
    reader: Waraqa
    lines: TextLineDetector
    layout: LayoutDetector
    couplets: CoupletModel
    english: EnglishReader | None = None
    tables: TableModel | None = None


@dataclass
class AnalyzedPage:
    page: Page
    crops: dict[str, Image.Image]
    asset_bounds: dict[str, Box] = field(default_factory=dict)


@dataclass
class Detections:
    boxes: list[Box]
    texts: list[str]
    visuals: list[str]
    english: set[int]
    regions: list[Region]
    marks: dict[int, TableMark] = field(default_factory=dict)  # keyed by page line index
    primary: list[Recognition] = field(default_factory=list)


def analyze_page(
    models: Models,
    name: str,
    image: Image.Image,
    source: Source | None = None,
    *,
    options: PageOptions = DEFAULT_OPTIONS,
) -> AnalyzedPage:
    image = flatten_alpha(image)
    gray = to_luma_image(image)
    # PDF rendering already applies its own limit and records the scale for the text layer.
    limit = options.max_image_side if source is None else None
    scaled = limit is not None and max(gray.size) > limit
    if scaled:
        gray.thumbnail((limit, limit))
    gray, rows, angle = _auto_orient(models, gray, options)
    det = detect(models, gray, boxes=rows.boxes)
    result = build_page(name, gray, det, models.couplets, source, models.tables, crop_assets=not scaled)
    if options.dense_lines or options.recover_lines or (options.deskew_lines and rows.quads):
        _retry_lines(result.page, models.reader, np.asarray(gray), rows, det, options)
    result.page.rotation = angle
    _restore_image(result, image)
    return result


def _retry_lines(
    page: Page, reader: Waraqa, gray: np.ndarray, rows: PageLines, det: Detections, options: PageOptions
) -> None:
    excluded = [r.box for r in det.regions if r.score >= ASSET_MIN_SCORE and r.label in ASSET_LABELS | {"code"}]
    boxes = det.boxes
    if options.dense_lines:
        # A recovered line can shift the median height used to protect
        # headers in unrelated columns. Preserve the initial edges.
        top, bottom, _ = edge_rows(page)
    if options.recover_lines:
        # Layout filters only discard assets. Their raw bounds still veto retries.
        labels = [(r.box, REGION_ROLE.get(r.label, Role.OTHER)) for r in det.regions if r.label not in ASSET_LABELS]
        additions = recover_lines(page, reader, gray, boxes, rows.weak, excluded, labels)
        boxes = boxes + additions

    # Near upright, an accepted dense crop takes priority. Both retries leave changed readings alone.
    slope = page_skew(rows, page.width) if options.deskew_lines else 0.0
    dense_first = options.dense_lines and abs(slope) < 1.5
    if dense_first:
        retry_dense_lines(page, reader, gray, boxes, det.primary, excluded, top | bottom)
    if slope:
        retry_deskewed_lines(page, reader, gray, rows, det.primary, excluded, slope)
    if options.dense_lines and not dense_first:
        retry_dense_lines(page, reader, gray, boxes, det.primary, excluded, top | bottom)


def _restore_image(result: AnalyzedPage, image: Image.Image) -> None:
    """Keep saved geometry and asset pixels in the original, auto-oriented image frame."""
    page = result.page
    width, height = image.size[::-1] if page.rotation else image.size
    scaled = (width, height) != (page.width, page.height)
    if scaled:
        sx, sy = width / page.width, height / page.height
        frame = AnalysisFrame(page.width, page.height)
        page.analysis = frame
        page.width, page.height = width, height
        for line in page.lines:
            x, y, right, bottom = line.box
            line.box = round(x * sx), round(y * sy), round(right * sx), round(bottom * sy)
        # Layout uses integer asset edges. Projecting those would throw away
        # up to a whole analysis pixel before enlargement and shift the crop.
        for asset in page.assets:
            x, y, right, bottom = result.asset_bounds[asset.file]
            x0 = max(0, min(width - 1, round(x * sx)))
            y0 = max(0, min(height - 1, round(y * sy)))
            native = x0, y0, min(width, max(x0 + 1, round(right * sx))), min(height, max(y0 + 1, round(bottom * sy)))
            if frame.project(native, page) != asset.box:
                grid = (width, height, frame.width, frame.height)
                asset.placement = AssetPlacement(grid, native, asset.box)
            asset.box = native

    is_grayscale = image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16")
    if not page.assets or (is_grayscale and not scaled):
        return
    original = image
    if image.mode not in ("L", "RGB"):
        original = to_luma_image(image) if is_grayscale else image.convert("RGB")
    if page.rotation == 90:
        original = original.transpose(Image.Transpose.ROTATE_90)
    elif page.rotation == 270:
        original = original.transpose(Image.Transpose.ROTATE_270)
    result.crops = {a.file: original.crop(asset_crop_box(a.box, original.size)) for a in page.assets}


def _auto_orient(models: Models, gray: Image.Image, options: PageOptions) -> tuple[Image.Image, PageLines, int]:
    """Detect 90°/270° sideways pages when initial line detection finds vertical/missing lines."""

    def find(pixels: np.ndarray) -> PageLines:
        if options.recover_lines:
            return models.lines.detect_page(pixels)
        if options.deskew_lines:
            return models.lines.detect_page(pixels, recover=False)
        return PageLines(models.lines.detect(pixels), [])

    pixels = np.asarray(gray)
    detected = find(pixels)
    boxes = detected.boxes
    ratios = [(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes]
    tall_vertical = any((b[3] - b[1]) >= 120 and (b[2] - b[0]) / max(1.0, b[3] - b[1]) < 0.25 for b in boxes)
    suspicious = (
        tall_vertical
        or (bool(ratios) and float(np.median(ratios)) < 0.85)
        or (len(boxes) <= 2 and float((pixels < 200).mean()) > 0.015)
    )
    if not suspicious:
        return gray, detected, 0

    def _probe(img: Image.Image, bxs: list[Box]) -> float:
        horiz = [b for b in bxs if (b[2] - b[0]) / max(1.0, b[3] - b[1]) >= 1.2]
        if not horiz:
            return 0.0
        arr = np.asarray(img)
        sample = sorted(horiz, key=lambda b: -(b[2] - b[0]))[:5]
        crops = [line_crop(arr, b, neighbors=bxs) for b in sample]
        reads = models.reader.recognize(crops, crop=False, split=False)
        return float(sum(len(r.text.strip()) * r.confidence for r in reads))

    base_score = _probe(gray, boxes)
    best_gray, best_rows, best_angle, best_score = gray, detected, 0, base_score
    for angle, xform in ((90, Image.Transpose.ROTATE_90), (270, Image.Transpose.ROTATE_270)):
        rot = gray.transpose(xform)
        rotated = find(np.asarray(rot))
        rb = rotated.boxes
        if not any((b[2] - b[0]) / max(1.0, b[3] - b[1]) >= 1.2 for b in rb):
            continue
        sc = _probe(rot, rb)
        if sc >= 6.0 and sc > best_score and (base_score == 0.0 or sc > 1.5 * base_score):
            best_gray, best_rows, best_angle, best_score = rot, rotated, angle, sc
    return best_gray, best_rows, best_angle


def _filtered_regions(det: Detections, gray: np.ndarray) -> tuple[list[Region], set[int]]:
    height, width = gray.shape
    texty = _text_pictures(det.regions, det.boxes, det.texts)
    tabular = (
        _tables_seen_as_pictures(det.regions, det.boxes, det.texts)
        | _covered_by_text(det.regions, det.boxes, det.texts, gray)
        | _prose_seen_as_tables(det.regions, det.boxes)
    )
    regions = [
        r
        for r in det.regions
        if not (id(r) in texty and area(r.box) >= WHOLE_PAGE * width * height) and id(r) not in tabular
    ]
    return regions, texty


def _asset_regions(regions: list[Region]) -> list[Region]:
    kept: list[Region] = []
    for r in sorted(
        (r for r in regions if r.label in ASSET_LABELS and r.score >= ASSET_MIN_SCORE), key=lambda r: -r.score
    ):
        if not any(iou(k.box, r.box) > 0.6 for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.box[1])


def _asset_box(region: Region) -> Box:
    x0, y0, x1, y1 = region.box
    return int(x0), int(y0), int(x1), int(y1)


def detect(models: Models, gray: Image.Image, boxes: list[Box] | None = None) -> Detections:
    pixels = np.asarray(gray)
    if boxes is None:
        boxes = models.lines.detect(pixels)
    regions = models.layout.detect(gray.convert("RGB"))
    crops = [line_crop(pixels, b, neighbors=boxes) for b in boxes]
    reads = models.reader.recognize(crops, crop=False, split=False) if crops else []
    det = _read(models, boxes, regions, crops, reads)
    if any(r.label == "table" and r.score >= ASSET_MIN_SCORE for r in regions):
        det = _table_readings(models.reader, pixels, det, crops, reads)
    det.primary = reads
    return det


def build_page(
    name: str,
    gray: Image.Image,
    det: Detections,
    couplets: CoupletModel,
    source: Source | None = None,
    tables: TableModel | None = None,
    *,
    crop_assets: bool = True,
) -> AnalyzedPage:
    width, height = gray.size
    pixels = np.asarray(gray)
    regions, texty = _filtered_regions(det, pixels)
    layout = structure(det.boxes, det.texts, regions, pixels, couplets)
    roles = _page_numbers(layout.roles, det.texts)
    lines = [
        Line(
            box=tuple(round(v) for v in b),  # type: ignore[arg-type]
            text=t,
            visual=v,
            role=r,
            start=i in layout.starts,
            reader="english" if i in det.english else "waraqa",
        )
        for i, (b, t, v, r) in enumerate(zip(det.boxes, det.texts, det.visuals, roles))
    ]
    assets, crops, bounds = _assets(
        name, gray, regions, det.boxes, det.texts, texty, tables, det.marks, crop_assets=crop_assets
    )
    # Every line suppressed as TABLE or FIGURE_TEXT must belong to a retained asset.
    asset_boxes = {
        Role.TABLE: [a.box for a in assets if a.label == "table"],
        Role.FIGURE_TEXT: [a.box for a in assets if a.label == "picture"],
    }
    for line in lines:
        boxes_for_role = asset_boxes.get(line.role)
        if boxes_for_role is not None and not any(contains_center(box, line.box) for box in boxes_for_role):
            line.role = Role.BODY
    _link_captions(assets, lines, height)
    page = Page(
        name=name,
        width=width,
        height=height,
        lines=lines,
        order=layout.order,
        pairs=layout.pairs,
        entries=layout.entries,
        assets=assets,
        source=source,
    )
    return AnalyzedPage(page, crops, bounds)


@dataclass
class PageStructure:
    roles: list[Role]
    order: list[int]
    starts: set[int]
    pairs: list[tuple[int, int]]
    entries: list[tuple[int, int]]


def structure(
    boxes: list[Box], texts: list[str], regions: list[Region], gray: np.ndarray, couplets: CoupletModel
) -> PageStructure:
    height, width = gray.shape
    hints = {i: _hint(b, regions) for i, b in enumerate(boxes)}
    figures = [r.box for r in regions if r.label in FIGURE_LABELS and r.score >= ASSET_MIN_SCORE]
    base = rules.layout(boxes, texts, width, height, hints, figures)
    roles = [base.roles.get(i, Role.BODY) for i in range(len(boxes))]
    if boxes:
        assets = [r.box for r in regions if r.label in ("table", "picture") and r.score >= ASSET_MIN_SCORE]
        for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:
            found = apply_separator_rule(
                {k: roles[i] for k, i in enumerate(ids)}, [boxes[i] for i in ids], gray, assets
            )
            for k, i in enumerate(ids):
                roles[i] = found[k]
        roles = _drop_watermarks(roles, boxes, gray)
        _extend_code(roles, boxes, texts)
    pairs = _couplets(couplets.pairs(boxes, texts, width, height, regions, base), roles, base, texts)
    paired_ids = {i for pair in pairs for i in pair}
    starts = set(base.starts)
    rejected_starts = {a for a, _ in base.pairs if a not in paired_ids}
    starts -= rejected_starts
    for i, role in enumerate(roles):
        if role == Role.POETRY and i not in paired_ids:
            roles[i] = Role.BODY
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
        starts.add(a)
    has_matn = Role.MATN in roles
    roles = [resolve_commentary(r, has_matn=has_matn) for r in roles]
    order_asset_boxes = {
        Role.TABLE: [r.box for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE],
        Role.FIGURE_TEXT: [r.box for r in regions if r.label == "picture" and r.score >= ASSET_MIN_SCORE],
    }
    order = rules.order_page(boxes, texts, width, height, roles, pairs, base.entries, asset_boxes=order_asset_boxes)
    return PageStructure(roles=roles, order=order, starts=starts, pairs=pairs, entries=base.entries)


def _extend_code(roles: list[Role], boxes: list[Box], texts: list[str]) -> None:
    h = line_height(boxes)

    def stacked(i: int, j: int) -> bool:
        b, c = boxes[i], boxes[j]
        return min(b[2], c[2]) - max(b[0], c[0]) > 0 and max(b[1] - c[3], c[1] - b[3]) < 0.8 * h

    statements = [
        i
        for i, r in enumerate(roles)
        if r in (Role.BODY, Role.FOOTNOTE, Role.CAPTION) and STATEMENT.match(texts[i] or "")
    ]
    for i in statements:
        if any(stacked(i, j) for j in statements if j != i):
            roles[i] = Role.CODE
    grew = True
    while grew:
        grew = False
        code = [i for i, r in enumerate(roles) if r == Role.CODE]
        for i, r in enumerate(roles):
            if r in (Role.CODE, Role.HEADING, Role.PAGE_NUMBER, Role.HEADER, Role.MATN, Role.MARGINALIA):
                continue
            if not CODE_LINE.match(texts[i] or ""):
                continue
            if any(stacked(i, j) for j in code):
                roles[i] = Role.CODE
                grew = True


def _couplets(
    found: list[tuple[int, int]], roles: list[Role], base: rules.Layout, texts: list[str]
) -> list[tuple[int, int]]:
    in_entry = {i for e in base.entries for i in e}
    pairs = [
        p
        for p in found
        if not any(roles[i] in NEVER_VERSE or i in in_entry for i in p)
        and all(len(rules.ARABIC_LETTER.findall(texts[i] or "")) >= 2 for i in p)
    ]
    return [] if rules.is_verse(pairs, texts) is False else pairs


def _read(
    models: Models, boxes: list[Box], regions: list[Region], crops: list[np.ndarray], reads: list[Recognition]
) -> Detections:
    texts = [r.text for r in reads]
    visuals = [r.visual for r in reads]
    english: set[int] = set()
    if models.english is not None:
        for i, r in enumerate(reads):
            if maybe_english(r.visual, r.confidence):
                text, confidence = models.english.read(crops[i])
                if not text:
                    continue
                if looks_english(r.visual):
                    if confidence > r.confidence:
                        texts[i] = visuals[i] = text
                        english.add(i)
                elif looks_english(text) and confidence >= max(0.78, r.confidence + 0.15):
                    texts[i] = visuals[i] = text
                    english.add(i)
    return Detections(boxes, texts, visuals, english, regions)


def _table_readings(
    reader: Waraqa,
    gray: np.ndarray,
    det: Detections,
    crops: list[np.ndarray],
    reads: list[Recognition],
) -> Detections:
    kept, texty = _filtered_regions(det, gray)
    tables = [_asset_box(r) for r in _asset_regions(kept) if r.label == "table"]
    if not tables:
        return det
    indices = []
    for i, b in enumerate(det.boxes):
        if i in det.english or _hint(b, kept) != Role.TABLE:
            continue
        owners = [t for t in tables if contains_center(t, b)]
        if len(owners) == 1 and contains_center(owners[0], tuple(map(round, b))):
            indices.append(i)
    attempts = decimals.decisions(reader, [crops[i] for i in indices], [reads[i] for i in indices])
    replacements = {i: d.reading for i, d in zip(indices, attempts, strict=True) if d.reading}
    # Use the original readings so a decimal retry cannot supply evidence for a dash.
    additions = [
        (mark, r)
        for mark, r in read_dashes(reader, gray, tables, det.boxes, det.texts)
        if _hint(mark.box, kept) == Role.TABLE
    ]
    if not replacements and not additions:
        return det
    updated = Detections(
        det.boxes + [mark.box for mark, _ in additions],
        det.texts + [r.text for _, r in additions],
        det.visuals + [r.visual for _, r in additions],
        det.english,
        det.regions,
        marks={i: mark for i, (mark, _) in enumerate(additions, len(det.boxes))},
    )
    for i, r in replacements.items():
        updated.texts[i], updated.visuals[i] = r.text, r.visual
    # Text coverage and prose filters can change after recognition.
    return updated if _filtered_regions(updated, gray) == (kept, texty) else det


def _hint(box: Box, regions: list[Region]) -> Role:
    hits = [
        (r.box, REGION_ROLE.get(r.label, Role.OTHER))
        for r in regions
        if contains_center(r.box, box) and not (r.label in ("picture", "table") and r.score < ASSET_MIN_SCORE)
    ]
    return preferred_hint(hits)


def _drop_watermarks(roles: list[Role], boxes: list[Box], gray: np.ndarray) -> list[Role]:
    ink = [
        float(np.percentile(gray[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])], 3))
        if b[3] > b[1] and b[2] > b[0]
        else 255.0
        for b in boxes
    ]
    if min(ink) >= 150:
        return roles
    lo, hi = WATERMARK_INK
    return [Role.OTHER if lo < v < hi else r for r, v in zip(roles, ink)]


def _text_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    out = set()
    for r in regions:
        if r.label != "picture" or r.score < ASSET_MIN_SCORE:
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        wordy = sum(len(ARABIC_WORD_RE.findall(strip_diacritics(texts[i] or ""))) >= 2 for i in inside)
        if wordy >= TEXT_PICTURE_LINES and wordy >= TEXT_PICTURE_SHARE * len(inside):
            out.add(id(r))
    return out


def _prose_seen_as_tables(regions: list[Region], boxes: list[Box]) -> set[int]:
    """Ignore false table detections that enclose plain single-column prose paragraphs."""
    out: set[int] = set()
    if not boxes:
        return out
    hm = line_height(boxes)
    for r in regions:
        if r.label != "table":
            continue
        rw = max(1.0, r.box[2] - r.box[0])
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if len(inside) < 4:
            continue
        wide = sum((boxes[i][2] - boxes[i][0]) >= 0.65 * rw for i in inside)
        n_rows = max(1, len(rules.rows(inside, boxes, hm)))
        if wide >= 0.75 * len(inside) and len(inside) / n_rows <= 1.15:
            out.add(id(r))
    return out


def _tables_seen_as_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    tables = [r for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE]
    out = set()
    for r in regions:
        if r.label != "picture" or not any(iou(r.box, t.box) > 0.6 for t in tables):
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if (
            sum(len(ARABIC_WORD_RE.findall(strip_diacritics(texts[i] or ""))) >= 2 for i in inside)
            >= TEXT_PICTURE_LINES
        ):
            out.add(id(r))
    return out


def _covered_by_text(regions: list[Region], boxes: list[Box], texts: list[str], gray: np.ndarray) -> set[int]:
    height, width = gray.shape
    pictures = [r for r in regions if r.label in ("picture", "ornament")]
    if not boxes or not pictures or height > SNIPPET_LINES * line_height(boxes):
        return set()
    ink = gray <= cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    in_lines = np.zeros_like(ink)
    for b in boxes:
        in_lines[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True

    def share(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        total = int(ink[y0:y1, x0:x1].sum())
        return float((ink[y0:y1, x0:x1] & in_lines[y0:y1, x0:x1]).sum()) / total if total else 0.0

    def cover(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        return float(in_lines[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0

    def wordy(r: Region) -> bool:
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        n = sum(bool(LETTERS.search(strip_diacritics(texts[i] or ""))) for i in inside)
        return bool(inside) and n >= TEXT_PICTURE_SHARE * len(inside)

    weak = {id(r) for r in pictures if r.score < ASSET_MIN_SCORE}
    text = [r for r in pictures if (share(r) >= TEXT_INK or cover(r) >= TEXT_COVER) and wordy(r)]
    if not text:
        return weak
    return weak | {
        id(r)
        for r in pictures
        if any(r is t for t in text) or (share(r) >= TEXT_INK and any(_inside(r, t) for t in text))
    }


def _inside(a: Region, b: Region) -> bool:
    return (
        a.box[0] >= b.box[0] - 2 and a.box[1] >= b.box[1] - 2 and a.box[2] <= b.box[2] + 2 and a.box[3] <= b.box[3] + 2
    )


def _page_numbers(roles: list[Role], texts: list[str]) -> list[Role]:
    return [Role.PAGE_NUMBER if PAGE_OF.match(strip_diacritics(t or "")) else r for r, t in zip(roles, texts)]


_SAFE_ASSET = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_asset_stem(name: str) -> str:
    return _SAFE_ASSET.sub("_", name).strip("._-") or "page"


def _assets(
    name: str,
    gray: Image.Image,
    regions: list[Region],
    boxes: list[Box],
    texts: list[str],
    texty: frozenset[int] | set[int] = frozenset(),
    table_model: TableModel | None = None,
    marks: dict[int, TableMark] | None = None,
    *,
    crop_assets: bool = True,
):
    width, height = gray.size
    stem = _safe_asset_stem(name)
    assets: list[Asset] = []
    crops: dict[str, Image.Image] = {}
    bounds: dict[str, Box] = {}
    pixels = None
    for r in _asset_regions(regions):
        x0, y0, x1, y1 = _asset_box(r)
        file = f"{stem}_{len(assets):02d}_{r.label}.png"
        bounds[file] = r.box
        if crop_assets:
            crops[file] = gray.crop(asset_crop_box((x0, y0, x1, y1), (width, height)))
        asset = Asset(label=r.label, box=(x0, y0, x1, y1), file=file, score=round(r.score, 3), text=id(r) in texty)
        if r.label == "table":
            inside = [i for i, b in enumerate(boxes) if contains_center(asset.box, b)]
            line_boxes = [boxes[i] for i in inside]
            line_texts = [texts[i] for i in inside]
            found = None
            if table_model is not None:
                if pixels is None:
                    pixels = np.asarray(gray)
                cells = table_model.cells(pixels, asset.box)
                active = [b for b, t in zip(line_boxes, line_texts) if t.strip()]
                cells = reconcile_cells(cells, pixels, asset.box, active)
                found = grid_table(cells, line_boxes, line_texts, gray=pixels, table_box=asset.box, table_id=file)
            if found is not None:
                asset.cells = found.rows
                asset.spans = [[list(s) for s in row] for row in found.spans]
            else:
                recovered = local_marks(marks, inside) if marks else None
                asset.cells = table_cells(line_boxes, line_texts, marks=recovered)
        assets.append(asset)
    return assets, crops, bounds


def asset_crop_box(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(v) for v in box)
    return max(0, x0 - 4), max(0, y0 - 4), min(size[0], x1 + 4), min(size[1], y1 + 4)


def _link_captions(assets: list[Asset], lines: list[Line], height: int) -> None:
    captions = [
        i for i, line in enumerate(lines) if line.role == Role.CAPTION and not BARE_NUMBER.match(line.text or "")
    ]
    for label in sorted({a.label for a in assets} - {"ornament"}):
        targets = [k for k, a in enumerate(assets) if a.label == label]
        links = _caption_links(captions, targets, assets, lines, height, "near")
        if len(targets) >= 2:
            below = _caption_links(captions, targets, assets, lines, height, "below")
            above = _caption_links(captions, targets, assets, lines, height, "above")
            if len(below) != len(above):
                links = max(below, above, key=len)
        for i, k in links.items():
            assets[k].caption_lines.append(i)
        captions = [i for i in captions if i not in links]
    for a in assets:
        a.caption_lines.sort(key=lambda i: lines[i].box[1])


def _caption_links(captions, targets, assets, lines, height, side: str) -> dict[int, int]:
    out: dict[int, int] = {}
    slack = 0.01 * height
    for i in captions:
        b = lines[i].box
        best = None
        for k in targets:
            a = assets[k].box
            under, over = b[1] - a[3], a[1] - b[3]
            gap = {"below": under, "above": over, "near": min(abs(under), abs(over))}[side]
            overlap = min(b[2], a[2]) - max(b[0], a[0])
            if overlap > 0 and -slack < gap < 0.12 * height and (best is None or gap < best[0]):
                best = (gap, k)
        if best:
            out[i] = best[1]
    return out
