"""Draw the reference grid and record its RTL starts independently of OCR."""

from __future__ import annotations

import json
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

import arabic_reshaper
import numpy as np
import pypdfium2 as pdfium
from bidi.algorithm import get_display
from fontTools.ttLib import TTFont as FontInfo
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from waraqa.book.source import DPI, MAX_SIDE

from . import CASES

W, H = A4
SCALE = min(DPI / 72, MAX_SIDE / max(A4))
YEARS = [
    ["السنة", "عدد الطلاب", "عدد المعلمين", "النسبة"],
    ["٢٠٢١", "١٢٤٠", "٦٨", "٥٫٤"],
    ["٢٠٢٢", "١٣٥٦", "٧١", "٥٫٢"],
    ["٢٠٢٣", "١٤٨٩", "٧٤", "٥٫٠"],
    ["٢٠٢٤", "١٥٣٢", "٧٩", "٥٫٢"],
    ["٢٠٢٥", "١٦٠٤", "٨٢", "٥٫١"],
]
PRICES = [
    ["الصنف", "العدد", "السعر", "المبلغ"],
    ["أقلام", "٣٠٠", "١٢", "٣٦٠٠"],
    ["دفاتر", "١٥٠", "٦٠", "٩٠٠٠"],
    ["ملفات", "٢٥٠", "٩", "٢٢٥٠"],
    ["المجموع", "", "—", "١٤٨٥٠"],
]
COURSES = [
    ["المقرر", "الوصف", "الساعات"],
    ["الرياضيات", "مقرر الفصل الأول\nساعتان أسبوعيا", "٤"],
    ["العلوم", "مقرر الفصل الثاني\nثلاث ساعات", "٦"],
    ["اللغة العربية", "مقرر سنوي\nأربع ساعات", "٨"],
]
LAYOUTS = {
    "a": ("جدول أعداد الطلبة والمعلمين", YEARS, [110, 130, 130, 105], 40),
    "b": ("جدول المشتريات", PRICES, [120, 90, 110, 155], 38),
    "c": ("جدول المقررات وساعاتها", COURSES, [150, 210, 90], 56),
}


def _shape(text):
    return get_display(arabic_reshaper.reshape(text), base_dir="R")


def _footprints(drawings):
    """Measure each string alone. Rules and tight leading cannot enlarge its ink bounds."""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(300, 60), invariant=1)
    for _, text in drawings:
        canvas.setFont("Amiri", 13)
        canvas.drawRightString(280, 25, text)
        canvas.showPage()
    canvas.save()
    with pdfium.PdfDocument(stream.getvalue()) as doc:
        for i, (line, _) in enumerate(drawings):
            page = doc[i]
            bitmap = page.render(scale=SCALE)
            y, x = np.where(np.asarray(bitmap.to_pil().convert("L")) < 180)
            x0, y0 = line.pop("anchor")
            line["box"] = [
                round(float(v), 3)
                for v in (
                    x0 - 280 + x.min() / SCALE,
                    y0 - 35 + y.min() / SCALE,
                    x0 - 280 + (x.max() + 1) / SCALE,
                    y0 - 35 + (y.max() + 1) / SCALE,
                )
            ]
            bitmap.close()
            page.close()


def _draw(
    path, *, baseline=20, angle=0, leading=18, merge=False, broken=False, fragments=False, covered=False, controls=None
):
    title, rows, widths, height = LAYOUTS[path.stem[0]]
    if controls:
        index = 3 if path.stem.startswith("a-") else 2
        rows = [r.copy() for r in rows]
        for r, symbol in enumerate(controls, 1):
            rows[r][index] = symbol
    xs = [W - 60]
    for width in widths:
        xs.append(xs[-1] - width)
    ys = [140 + i * height for i in range(len(rows) + 1)]
    canvas = Canvas(str(path), pagesize=A4, invariant=1)
    if angle:
        canvas.translate(W / 2, H / 2)
        canvas.rotate(angle)
        canvas.translate(-W / 2, -H / 2)
    canvas.setFont("Amiri", 16)
    canvas.drawRightString(W - 60, H - 90, _shape(title))
    for i, y in enumerate(ys):
        if broken and i == 1:
            mid = (xs[0] + xs[-1]) / 2
            canvas.line(xs[0], H - y, mid + 0.5, H - y)
            canvas.line(mid - 0.5, H - y, xs[-1], H - y)
        elif not (covered and i == 2):
            canvas.line(xs[0], H - y, xs[-1], H - y)
    for i, x in enumerate(xs):
        end = ys[-2] if merge and i == 1 else ys[-1]
        canvas.line(x, H - ys[0], x, H - end)
    cells = []
    drawings = []
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if (merge and r == len(rows) - 1 and c == 1) or (covered and r == 2):
                continue
            cs = 2 if merge and r == len(rows) - 1 and c == 0 else 1
            rs = 2 if covered and r == 1 else 1
            cell = dict(row=r, col=c, span=[rs, cs], box=[xs[c + cs], ys[r], xs[c], ys[r + rs]], lines=[])
            cells.append(cell)
            if not value:
                continue
            pieces = [(v, 0, k * leading) for k, v in enumerate(value.splitlines())]
            if fragments and (r, c) == (1, 1):
                pieces = [("١-", 0, 0), ("مقرر الفصل الأول", 32, 0), ("ساعتان أسبوعيا", 0, leading)]
            for i, (text, dx, dy) in enumerate(pieces):
                x, y = xs[c] - 8 - dx, ys[r] + baseline + dy
                line = dict(id=f"{r}.{c}.{i}", text=text, anchor=(x, y))
                cell["lines"].append(line)
                shaped = _shape(text)
                drawings.append((line, shaped))
                canvas.setFont("Amiri", 13)
                canvas.drawRightString(x, H - y, shaped)
    canvas.showPage()
    canvas.save()
    _footprints(drawings)
    return dict(
        name=path.stem,
        split="development",
        page=A4,
        angle=angle,
        scale=SCALE,
        cells=cells,
        pdf_sha256=sha256(path.read_bytes()).hexdigest(),
    )


def generate(directory: Path, font: Path):
    directory.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont("Amiri", str(font)))
    cases = [_draw(directory / f"{name}.pdf", **opts) for name, opts in CASES.items()]
    with FontInfo(font) as info:
        font_version = info["name"].getDebugName(5)
    truth = dict(
        schema=1,
        source="synthetic",
        font_version=font_version,
        font_sha256=sha256(font.read_bytes()).hexdigest(),
        generator_versions={
            name: version(name) for name in ("reportlab", "arabic-reshaper", "python-bidi", "fonttools", "pypdfium2")
        },
        cases=cases,
    )
    (directory / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
