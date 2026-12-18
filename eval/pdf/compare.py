"""Compare the same logical OCR records to a pair of searchable PDFs."""

import argparse
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from waraqa.alphabet import strip_diacritics
from waraqa.book import load_pages


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.category(c) != "Cf")).split())


def windows(text, n):
    words = text.split()
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def ordered_matches(expected, actual):
    """Longest common subsequence of digit runs, including repeated values."""
    # Bit-parallel LCS keeps even a full book copied without page breaks tractable.
    # A set bit marks a column where the prefix match length increases by one.
    positions = {}
    for i, value in enumerate(expected):
        positions[value] = positions.get(value, 0) | (1 << i)
    row = 0
    for value in actual:
        candidates = row | positions.get(value, 0)
        row = candidates & ~(candidates - ((row << 1) | 1))
    return row.bit_count()


def get_text(path):
    import pymupdf
    import pypdfium2

    with pymupdf.open(path) as pdf:
        pages = [page.get_text() for page in pdf]
    yield "MuPDF", pages
    with pypdfium2.PdfDocument(path) as doc:
        items = []
        for page in doc:
            tp = page.get_textpage()
            items.append(tp.get_text_bounded())
            tp.close()
            page.close()
    yield "PDFium", items
    yield "Poppler", subprocess.check_output(["pdftotext", str(path), "-"]).decode().split("\f")[:-1]
    js = Path(__file__).with_name("extract.mjs")
    yield "PDF.js", json.loads(subprocess.check_output(["node", str(js), str(path)]).splitlines()[-1])


def metrics(text):
    normalized = normalize(text)
    words = windows(normalized, 1)
    numbers = re.findall("[٠-٩]+", text)
    counts = {
        "words": words,
        "marked words": Counter({w: n for w, n in words.items() if strip_diacritics(w[0]) != w[0]}),
        "words without marks": windows(strip_diacritics(normalized), 1),
        "six words": windows(normalized, 6),
        "numbers": Counter(numbers),
    }
    return counts, numbers


def compare(refs, before, after):
    totals = Counter()
    for ref, x, y in zip(refs, before, after, strict=True):
        (expected, numbers), (left, old), (right, new) = map(metrics, (ref, x, y))
        for name, values in expected.items():
            a = left[name] & values
            b = right[name] & values
            totals[name, "before"] += a.total()
            totals[name, "after"] += b.total()
            totals[name, "total"] += values.total()
            totals[name, "lost"] += (a - b).total()
        if numbers:
            totals["exact number order", "total"] += 1
            totals["exact number order", "before"] += old == numbers
            totals["exact number order", "after"] += new == numbers
            totals["exact number order", "lost"] += old == numbers and new != numbers
        for label, got, runs in [("before", left, old), ("after", right, new)]:
            totals["ordered numbers", label] += ordered_matches(numbers, runs)
            totals["extra numbers", label] += (got["numbers"] - expected["numbers"]).total()
    return totals


def report(reader, refs, before, after):
    print(reader)
    totals = compare(refs, before, after)
    for name, field in totals:
        if field != "before":
            continue
        summary = f"{name} {totals[name, 'before']} -> {totals[name, 'after']}"
        if name == "ordered numbers":
            summary += f" / {totals['numbers', 'total']}"
        elif name != "extra numbers":
            summary += f" / {totals[name, 'total']} lost {totals[name, 'lost']}"
        print(summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--copied", action="store_true", help="Compare two UTF-8 clipboard files as whole documents")
    p.add_argument("ocr", type=Path, help="OCR cache directory or a UTF-8 reference for a single page")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args(argv)
    if args.ocr.is_file():
        refs = [args.ocr.read_text(encoding="utf-8-sig")]
    else:
        refs = [" ".join(line.text for line in page.in_order()) for page in load_pages(args.ocr)]
    if not refs or not any(text.strip() for text in refs):
        p.error("The OCR reference has no text")
    if args.copied:
        report(
            "Clipboard",
            ["\n".join(refs)],
            [args.before.read_text(encoding="utf-8-sig")],
            [args.after.read_text(encoding="utf-8-sig")],
        )
        return
    for (reader, old), (_, new) in zip(get_text(args.before), get_text(args.after), strict=True):
        report(reader, refs, old, new)


if __name__ == "__main__":
    main()
