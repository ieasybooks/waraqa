"""Book-level role fixes across all pages of an Arabic / classical turath book.

Detects repeated running headers (via dotless, diacritic-free rasm skeleton matching), publisher/scanner
stamps and credits, book-wide footnote conventions, verse-book section titles, and numbered section headings.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher

from ..alphabet import rasm_skeleton, strip_diacritics
from .page import Line, Page
from .roles import Role

ARABIC_LETTER = "[ء-يپچژکگیٱ]"
NUMBER_LINE = re.compile(r"^[\W_ـ=\-–—]*[0-9۰-۹٠-٩]{1,4}[\W_ـ=\-–—]*$")
SECTION_NUMBER = re.compile(r"^[\W_ـ\-–—]*([0-9۰-۹٠-٩]{1,3})[\W_ـ\-–—]*$")
ENGLISH_NOTE = re.compile(r"^[A-Za-z\"'”“(].*[-–—]\s*[0-9۰-۹٠-٩.]{1,4}\s*$|^\s*[0-9۰-۹٠-٩]{1,4}\s*[-–—]\s*[A-Za-z]")
# Unmistakable digitization, archive, copyright, and ISBN stamps — never book content.
SCANNER_BOILERPLATE = re.compile(
    r"^\W*(?:scanned\s+by|مسح\s+ضوئي|المكتبة\s+الوقفية|موقع\s+الوقفية|الوقفية\s+للكتب|المكتبة\s+الشاملة|"
    r"جميع\s+الحقوق\s+محفوظة|حقوق\s+الطبع\s+محفوظة|ردمك\b|ISBN\b)",
    re.IGNORECASE,
)
# Explicit publisher/colophon/imprint credits (requires clear colophon markers, never bare scholarly nouns).
PUBLISHER_CREDIT = re.compile(
    r"^\W*(?:دار\s+(?:النشر|الكتب|الفكر|السلام|المعارف|الجيل|إحياء|القلم|المعرفة|ابن\s+\S+)|"
    r"مطبعة\s+\S+|الناشر\s*[:\-–—]|مركز\s+البحوث|مؤسسة\s+(?:الرسالة|الريان|الكتب)|"
    r"حققه\s+وعلق|تأليف\s*[:\-–—]|تصنيف\s*[:\-–—]|تحقيق\s*[:\-–—]|"
    r"تعليق\s*[:\-–—]|تخريج\s*[:\-–—]|ترجمة\s*[:\-–—]|تقديم\s*[:\-–—]|"
    r"إعداد\s*[:\-–—]|مراجعة\s*[:\-–—]|تصحيح\s*[:\-–—]|ضبط\s*[:\-–—]|"
    r"الطبعة\s+(?:الأولى|الثانية|الثالثة|الرابعة|الخامسة)|الطبعة\s*:)",
    re.IGNORECASE,
)
DIGIT = re.compile("[0-9۰-۹٠-٩]")
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
WEB = re.compile(r"www\.|https?://|\.(com|org|net|edu|sa|eg|ae|ir)\b|@\w", re.IGNORECASE)


def letters_key(text: str) -> str:
    """Text without diacritics, digits, spaces, tatweel, or punctuation."""
    return re.sub(r"[0-9۰-۹٠-٩\s\W_ـ]", "", strip_diacritics(text or ""))


def fix_book(pages: Sequence[Page]) -> None:
    layout = [p.layout_page() for p in pages]
    fix_roles(layout)
    mark_credits(layout)
    mark_running_headers(layout)
    mark_section_numbers(layout)
    for p, view in zip(pages, layout, strict=True):
        if view is not p:
            # The rules above only change roles and paragraph starts. Keep native boxes.
            for line, classified in zip(p.lines, view.lines, strict=True):
                line.role, line.start = classified.role, classified.start
        p.pairs = [(a, b) for a, b in p.pairs if p.lines[a].role == Role.POETRY and p.lines[b].role == Role.POETRY]


def fix_roles(pages: Sequence[Page]) -> Counter:
    changed: Counter = Counter()
    lines = [line for p in pages for line in p.lines]
    verse_book = sum(line.role == Role.POETRY for line in lines) >= 0.5 * max(1, len(lines))
    top_keys = Counter(k for p in pages for k in {letters_key(x.text) for x in p.lines if x.box[1] / p.height < 0.16})
    english_notes = sum(ENGLISH_NOTE.search(x.text) is not None for x in lines if x.role == Role.FOOTNOTE) >= 3
    for p in pages:
        in_entry = {i for e in p.entries for i in e}
        for i, line in enumerate(p.lines):
            if i in in_entry:
                continue
            t = line.text.strip()
            y0, y1 = line.box[1] / p.height, line.box[3] / p.height
            if (
                line.role in (Role.FOOTNOTE, Role.BODY, Role.SHARH, Role.OTHER, Role.CAPTION, Role.HEADING)
                and NUMBER_LINE.match(t)
                and (y1 > 0.88 or y0 < 0.08)
            ):
                line.role = Role.PAGE_NUMBER
                changed["page number"] += 1
            elif (
                english_notes
                and line.role in (Role.BODY, Role.SHARH, Role.POETRY, Role.OTHER)
                and y0 > 0.6
                and ENGLISH_NOTE.search(t)
            ):
                line.role = Role.FOOTNOTE
                changed["footnote"] += 1
            elif line.role == Role.POETRY and (re.search("[A-Za-z]", t) or _digit_share(t) >= 0.3):
                line.role = Role.BODY
                changed["not verse"] += 1
        if verse_book:
            for i, line in enumerate(p.lines):
                t = line.text.strip()
                narrow = (line.box[2] - line.box[0]) / p.width < 0.45
                if (
                    line.role in (Role.BODY, Role.SHARH)
                    and i not in in_entry
                    and len(re.findall(ARABIC_LETTER, t)) >= 3
                    and "*" not in t
                    and narrow
                    and len(t) < 60
                ):
                    if top_keys[letters_key(t)] >= 3 and line.box[1] / p.height < 0.16:
                        line.role = Role.HEADER
                        changed["header"] += 1
                    else:
                        line.role = Role.HEADING
                        changed["section title"] += 1
    return changed


def is_scanner_stamp(text: str) -> bool:
    t = strip_diacritics(text.strip())
    return len(t) < 70 and (SCANNER_BOILERPLATE.match(t) is not None or WEB.search(t) is not None)


def is_publisher_credit(text: str) -> bool:
    t = strip_diacritics(text.strip())
    return len(t) < 70 and PUBLISHER_CREDIT.match(t) is not None


def is_credit(text: str) -> bool:
    return is_scanner_stamp(text) or is_publisher_credit(text)


def mark_credits(pages: Sequence[Page]) -> int:
    scanner_repeats = Counter(
        k for p in pages for k in {letters_key(x.text) for x in p.lines if is_scanner_stamp(x.text)}
    )
    edge_credit_repeats = Counter(
        k
        for p in pages
        for k in {
            letters_key(x.text)
            for x in p.lines
            if is_publisher_credit(x.text) and (x.box[1] / p.height < 0.14 or x.box[3] / p.height > 0.86)
        }
    )
    changed = 0
    for p in pages:
        for line in p.lines:
            if line.role in (Role.HEADER, Role.PAGE_NUMBER, Role.OTHER):
                continue
            scanner = is_scanner_stamp(line.text)
            publisher = not scanner and is_publisher_credit(line.text)
            if not (scanner or publisher):
                continue
            key = letters_key(line.text)
            at_edge = line.box[1] / p.height < 0.14 or line.box[3] / p.height > 0.86
            suppress = (scanner and scanner_repeats[key] >= 2) or (
                publisher and at_edge and edge_credit_repeats[key] >= 2
            )
            if suppress:
                line.role = Role.OTHER
                changed += 1
                for other in p.lines:
                    if other.role in (Role.HEADING, Role.FIGURE_TEXT) and _touches(other, line):
                        other.role = Role.OTHER
                        changed += 1
            elif line.role == Role.HEADING:
                line.role = Role.BODY
                line.start = True
                changed += 1
    return changed


def mark_running_headers(pages: Sequence[Page], min_pages: int = 3) -> int:
    """Short lines at the top or bottom edge that repeat (by dotless, diacritic-free rasm) on >= min_pages."""
    clusters: list[_Cluster] = []
    away: list[str] = []
    for k, p in enumerate(pages):
        top, bottom, h = edge_rows(p)
        in_entry = {i for e in p.entries for i in e}
        for i, line in enumerate(p.lines):
            key = rasm_skeleton(line.text)
            if len(key) < 2 or len(line.text) > 70 or line.box[2] - line.box[0] > 0.6 * p.width or i in in_entry:
                continue
            if id(line) not in top | bottom or line.box[3] - line.box[1] > 1.4 * h:
                away.append(key)
            elif line.role not in (Role.POETRY, Role.MATN, Role.MARGINALIA) and not is_credit(line.text):
                cluster = next((c for c in clusters if c.matches(key)), None)
                if cluster is None:
                    clusters.append(cluster := _Cluster(key))
                cluster.lines.append(line)
                cluster.pages.append(k)
    changed = 0
    for c in clusters:
        if len(set(c.pages)) < min_pages:
            continue
        if any(x.role == Role.HEADER for x in c.lines) or 3 * sum(map(c.matches, away)) < len(c.lines):
            for n, x in enumerate(c.lines):
                opens_chapter = (
                    n == 0 and x.role == Role.HEADING and c.pages[1] > c.pages[0] and not DIGIT.search(x.text)
                )
                if x.role in (Role.BODY, Role.SHARH, Role.HEADING, Role.OTHER, Role.CAPTION) and not opens_chapter:
                    x.role = Role.HEADER
                    changed += 1
    return changed


class _Cluster:
    def __init__(self, skeleton: str) -> None:
        self.skeleton = skeleton
        self.lines: list[Line] = []
        self.pages: list[int] = []

    def matches(self, key: str) -> bool:
        m = SequenceMatcher(None, key, self.skeleton)
        return m.real_quick_ratio() >= 0.75 and m.ratio() >= 0.75


def mark_section_numbers(pages: Sequence[Page]) -> int:
    found: list[tuple[int, Line]] = []
    for p in pages:
        in_entry = {i for e in p.entries for i in e}
        _, bottom, _ = edge_rows(p)
        heights = sorted(x.box[3] - x.box[1] for x in p.lines if x.role in (Role.BODY, Role.SHARH)) or [1]
        h = heights[len(heights) // 2]
        for i, line in enumerate(p.lines):
            m = SECTION_NUMBER.match(line.text)
            if (
                m
                and i not in in_entry
                and id(line) not in bottom
                and line.role in (Role.BODY, Role.SHARH, Role.HEADING)
                and line.box[2] - line.box[0] < 3 * h
                and _set_apart(p, line, h)
            ):
                found.append((int(m.group(1).translate(DIGITS)), line))
    rising = sum(b > a for (a, _), (b, _) in zip(found, found[1:]))
    if len(found) < 2 or rising < 0.5 * (len(found) - 1):
        return 0
    for _, line in found:
        line.role = Role.HEADING
        line.start = True
    return len(found)


def edge_rows(p: Page) -> tuple[set[int], set[int], float]:
    """Top and bottom line identities in each column, and the typical line height."""
    if not p.lines:
        return set(), set(), 1.0
    heights = sorted(x.box[3] - x.box[1] for x in p.lines)
    h = heights[len(heights) // 2]

    def over(a: Line, b: Line) -> bool:
        overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
        return overlap > 0 and b.box[3] <= a.box[1] + 0.3 * h

    first = {id(a) for a in p.lines if not any(over(a, b) for b in p.lines if b is not a)}
    last = {id(b) for b in p.lines if not any(over(a, b) for a in p.lines if a is not b)}
    return first, last, h


def _set_apart(p: Page, line: Line, h: float) -> bool:
    for other in p.lines:
        if other is line or other.role not in (Role.BODY, Role.SHARH, Role.MATN, Role.POETRY, Role.FOOTNOTE):
            continue
        overlap = min(line.box[2], other.box[2]) - max(line.box[0], other.box[0])
        gap = max(other.box[1] - line.box[3], line.box[1] - other.box[3])
        if overlap > -2 * h and gap < 0.5 * h:
            return False
    return True


def _touches(a: Line, b: Line) -> bool:
    h = max(a.box[3] - a.box[1], b.box[3] - b.box[1])
    overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    gap = max(a.box[1] - b.box[3], b.box[1] - a.box[3])
    return overlap > 0 and gap < 0.5 * h


def _digit_share(text: str) -> float:
    return len(re.findall("[0-9۰-۹٠-٩]", text)) / max(1, len(text.replace(" ", "")))
