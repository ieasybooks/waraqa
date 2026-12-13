"""Synthetic Arabic & classical turath printed text-line generator (HarfBuzz/libraqm + scan degradation).

Key accuracy principles mirrored from Ketab OCR:
- Zero tofu guarantee: inspects each font's TrueType ``cmap`` via ``fontTools`` and only pairs a
  text line with fonts that natively cover 100% of its non-space characters.
- Full HarfBuzz Arabic shaping via Pillow + libraqm (``direction="rtl"``, ``language="ar"``) so
  ligatures, cursive connections, kashida, and stacked tashkeel render authentically.
- Realistic printed-book degradations: small-print downsampling (10-18 px text height), ink bleed
  (erosion), faint/broken strokes (dilation), uneven paper illumination, subtle bleed-through,
  mild rotation, blur, grain, JPEG compression, and occasional binary scan thresholding.
- Framing matches ``waraqa.ocr.line_crops`` (margins ~0.2h vertical, ~0.4h horizontal).

Usage:
    python data/synth_lines.py --fonts-dir data/fonts --out data/synth_preview --count 100
    python data/synth_lines.py --fonts-dir data/fonts --corpus corpus.txt --out data/val_lines --count 1000
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, features

from waraqa.alphabet import DEFAULT_ALPHABET, normalize_label, strip_diacritics
from waraqa.bidi import paragraph_base

# Curated sample sentences covering modern Arabic, classical turath, heavy tashkeel,
# Quranic brackets/marks, honorifics, footnotes, Arabic-Indic & Western digits, and mixed Latin.
BUILTIN_SAMPLE_LINES: tuple[str, ...] = (
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى رَسُولِ اللَّهِ ﷺ.",
    "قَالَ اللَّهُ تَعَالَى: ﴿إِنَّا نَحْنُ نَزَّلْنَا الذِّكْرَ وَإِنَّا لَهُ لَحَافِظُونَ﴾.",
    "عَنْ عُمَرَ بْنِ الْخَطَّابِ ؓ قَالَ: سَمِعْتُ رَسُولَ اللَّهِ ﷺ يَقُولُ: «إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ».",
    "قال الإمام البخاري ؒ في صحيحه: باب كيف كان بدء الوحي إلى رسول الله ﷺ.",
    "(١) أخرجه البخاري (رقم ١)، ومسلم (رقم ١٩٠٧) من حديث عمر بن الخطاب.",
    "الباب الثالث: في أحكام البيوع والمعاملات المالية في الفقه الإسلامي.",
    "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
    "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
    "فى كتابه المشهور الذى ألفه بالقاهرة سنة ١٣٤٨ هـ / ١٩٢٩ م.",
    "بلغت نسبة النمو الاقتصادي ٤٫٧٥٪ خلال الربع الثالث من عام ٢٠٢٥.",
    "تعتمد تقنية ONNX Runtime على معالجة النماذج بسرعة عالية على CPU.",
    "الفصل الثاني: مقدمة في علم النحو والصرف — صفحة ١٤٢ من ٣٨٠.",
    "المسألة الرابعة: حكم الجمع بين الصلاتين في السفر والمرض والمطر.",
    "والله ﷻ أعلم بالصواب، وإليه المرجع والمآب.",
    "رقم الهاتف: ٠١٠٢٣٤٥٦٧٨٩ — السعر: ٢٥٠٫٠٠ جنيهاً مصرياً.",
)

# Extra tokens used to augment raw corpora so rare digits, marks, and turath symbols stay well represented.
TURATH_AUGMENTS: tuple[str, ...] = (
    "ﷺ",
    "ﷻ",
    "ؓ",
    "ؒ",
    "﴿",
    "﴾",
    "«",
    "»",
    "٠",
    "١",
    "٢",
    "٣",
    "٤",
    "٥",
    "٦",
    "٧",
    "٨",
    "٩",
)


# Font sampling weights: strong coverage for classical Naskh book fonts, modern publishing fonts,
# AND calligraphic/Kufi/Ruqaa/Nastaliq styles (fixes Kufi/Ruqaa/Nastaliq regressions on Hindawi & PATS),
# while keeping extreme novelty/pixel display faces at modest weight.
NOVELTY_FONT_HINTS = ("rakkas", "lalezar", "unifont", "freemono", "handjet", "jomhuria", "kawkabmono", "vibes")
CALLIGRAPHIC_FONT_HINTS = (
    "ruqaa",
    "gulzar",
    "nastaliq",
    "reemkufi",
    "kufam",
    "notokufi",
    "ruwudu",
    "katibeh",
    "marhey",
    "qahiri",
    "elmessiri",
    "lemonada",
)
BOOK_FONT_HINTS = (
    "amiri",
    "scheherazade",
    "notonaskh",
    "lateef",
    "harmattan",
    "markazi",
    "mirza",
    "alkalami",
    "beiruti",
    "fustat",
)
MODERN_PDF_FONT_HINTS = (
    "notosans",
    "ibmplex",
    "cairo",
    "tajawal",
    "almarai",
    "readex",
    "vazirmatn",
    "alexandria",
    "baloo",
    "changa",
    "mada",
)


@dataclass
class FontSpec:
    path: Path
    cmap: frozenset[int]
    name: str
    weight: float = 1.0

    def covers(self, text: str) -> bool:
        for ch in text:
            if ch in (" ", "\u200c", "\u200d"):
                continue
            if ord(ch) not in self.cmap:
                return False
        return True


def _font_weight(name: str) -> float:
    low = name.lower()
    if any(k in low for k in NOVELTY_FONT_HINTS):
        return 0.35
    if any(k in low for k in BOOK_FONT_HINTS):
        return 2.2
    if any(k in low for k in MODERN_PDF_FONT_HINTS):
        return 1.9
    if any(k in low for k in CALLIGRAPHIC_FONT_HINTS):
        return 1.25
    return 1.4


def discover_fonts(fonts_dir: Path | None = None) -> list[FontSpec]:
    """Find Arabic-capable TrueType/OpenType fonts in ``fonts_dir`` (falling back to system fonts)."""
    candidates: list[Path] = []
    if fonts_dir and fonts_dir.exists():
        for ext in ("*.ttf", "*.otf"):
            candidates.extend(sorted(fonts_dir.rglob(ext)))
    if not candidates:
        for sys_dir in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".local/share/fonts"):
            if sys_dir.exists():
                for ext in ("*.ttf", "*.otf"):
                    candidates.extend(sorted(sys_dir.rglob(ext)))
    specs: list[FontSpec] = []
    required = (0x0627, 0x0628, 0x0633, 0x0645, 0x0646, 0x064A)
    for path in candidates:
        try:
            tt = TTFont(str(path), fontNumber=0)
            cmap = frozenset((tt.getBestCmap() or {}).keys())
            if all(cp in cmap for cp in required):
                specs.append(FontSpec(path=path, cmap=cmap, name=path.stem, weight=_font_weight(path.stem)))
        except Exception:
            continue
    return specs


def augment_arabic_text(text: str, rng: random.Random) -> str:
    """Create realistic printed-page variants while keeping text and visual rendering 100% consistent."""
    s = normalize_label(text)
    r = rng.random()
    # 15%: strip tashkeel to ensure strong balance between vocalized and unvocalized text
    if r < 0.15:
        s = strip_diacritics(s)
    # 10%: Egyptian/classical dotless final alef-maksura style (فى، التى، على، إلى، الذى)
    elif r < 0.25:
        words = s.split(" ")
        converted = [w[:-1] + "ى" if len(w) >= 2 and w.endswith("ي") else w for w in words]
        s = " ".join(converted)
    # 10%: convert Western digits to Arabic-Indic or vice versa (strictly reflected in label!)
    elif r < 0.35:
        if rng.random() < 0.7:
            s = s.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
        else:
            s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    # 8%: inject realistic modern report/turath numbers, percentages, or citations (strictly rendered!)
    elif r < 0.43 and len(s) < 90:
        snips = (
            f" ({rng.randint(1, 25)}/ {rng.randint(10, 450)})",
            f" عام {rng.randint(1950, 2026)}",
            f" بنسبة {rng.randint(1, 99)}.{rng.randint(0, 9)}%",
            f" ({rng.randint(1, 999)})",
            f" {rng.randint(1, 30)},{rng.randint(100, 999)}",
        )
        s = s + rng.choice(snips)
    # 8%: when text has harakat, explicitly add kasra under bare إ (e.g. إِذا، إِلى) matching classical print
    if "إ" in s and rng.random() < 0.25 and any("\u064b" <= c <= "\u0652" for c in s):
        out_ch = []
        for idx, ch in enumerate(s):
            out_ch.append(ch)
            if ch == "إ" and (idx + 1 >= len(s) or s[idx + 1] != "\u0650"):
                out_ch.append("\u0650")
        s = "".join(out_ch)
    return normalize_label(s)


def degrade_scan(gray: np.ndarray, rng: random.Random, allow_small_print: bool = True) -> np.ndarray:
    """Apply realistic scanned-book, 72-DPI PDF, antique print, and watermark degradations."""
    img = gray.astype(np.float32)
    h, w = img.shape
    low_res = False
    antique = False

    # 1. Small-print / 72-DPI PDF simulation (downscale to 14-28 px tall, then upscale back)
    if allow_small_print and rng.random() < 0.30 and h > 22:
        small_h = rng.randint(14, min(28, h - 2))
        small_w = max(8, round(w * small_h / h))
        tiny = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        img = cv2.resize(tiny, (w, h), interpolation=rng.choice((cv2.INTER_LINEAR, cv2.INTER_CUBIC)))
        low_res = small_h <= 18

    # 1b. Horizontal aspect-ratio jitter (covers condensed & wide unseen publishing fonts)
    if rng.random() < 0.40 and w > 16:
        sx = rng.uniform(0.84, 1.18)
        new_w = max(12, round(w * sx))
        img = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape

    # 1c. Antique hollow-ink / broken letterpress simulation (10% of non-low-res lines)
    if not low_res and h >= 30 and rng.random() < 0.10:
        antique = True
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        # Punch sparse microscopic white pores inside heavy dark strokes (hollow-ink letterpress)
        ink_mask = img < 120.0
        if ink_mask.any():
            pores = np_rng.random(img.shape) < rng.uniform(0.08, 0.20)
            # Keep stroke edges intact via erosion so letters stay legible while cores look hollow/porous
            core = cv2.erode(ink_mask.astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1).astype(bool)
            holes = (core & pores) | (ink_mask & (np_rng.random(img.shape) < 0.04))
            img = np.where(holes, rng.uniform(165.0, 230.0), img)

    # 1d. Occasional baseline underline or light watermark bar (5% of lines, matches scanned PDFs)
    if h >= 28 and w >= 40 and rng.random() < 0.05:
        if rng.random() < 0.6:
            uy = min(h - 2, max(2, int(rng.uniform(0.76, 0.88) * h)))
            uy1 = min(h, uy + rng.randint(1, 2))
            ux0 = rng.randint(0, w // 4)
            ux1 = rng.randint(max(ux0 + 16, w // 2), w)
            img[uy:uy1, ux0:ux1] = np.minimum(img[uy:uy1, ux0:ux1], rng.uniform(40.0, 120.0))
        else:
            # Faint grey diagonal watermark stripe behind text
            yy, xx = np.mgrid[0:h, 0:w]
            band = np.abs((xx * 0.35 + yy) - rng.uniform(0.2 * w, 0.8 * w)) < rng.uniform(6.0, 18.0)
            img = np.where(band, np.minimum(img, rng.uniform(175.0, 215.0)), img)

    # 2. Slight baseline rotation (±1.2 deg)
    if rng.random() < 0.35:
        angle = rng.uniform(-1.2, 1.2)
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        bg = float(np.percentile(img, 95))
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    # 3. Ink spread (erosion) or gentle stroke thinning (blended dilation — never erases thin stems/tashkeel!)
    morph_p = rng.random()
    if morph_p < 0.16 and not low_res and not antique:
        k = np.ones((2, 2), np.uint8)
        eroded = cv2.erode(img, k, iterations=1)
        alpha = rng.uniform(0.45, 1.0)
        img = (1.0 - alpha) * img + alpha * eroded
    elif morph_p < 0.28 and not low_res and not antique and h >= 40:
        k = np.ones((2, 2), np.uint8)
        thinned = cv2.dilate(img, k, iterations=1)
        alpha = rng.uniform(0.30, 0.55)
        img = (1.0 - alpha) * img + alpha * thinned

    # 4. Optical defocus / scanner blur (capped on low-res lines so diacritics remain legible)
    if rng.random() < 0.35:
        sigma = rng.uniform(0.25, 0.65) if low_res else rng.uniform(0.30, 0.95)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # 5. Paper brightness, ink darkness & uneven gutter illumination gradient
    paper_base = rng.uniform(195.0, 235.0) if antique else rng.uniform(215.0, 255.0)
    faint = (not low_res) and (rng.random() < 0.18)
    ink_level = rng.uniform(80.0, 125.0) if faint else rng.uniform(5.0, 75.0)
    norm = img / 255.0
    img = ink_level + norm * (paper_base - ink_level)
    if rng.random() < 0.45:
        gx = np.linspace(rng.uniform(-22, 10), rng.uniform(-10, 22), w, dtype=np.float32)[None, :]
        gy = np.linspace(rng.uniform(-10, 10), rng.uniform(-10, 10), h, dtype=np.float32)[:, None]
        img = img + gx + gy

    # 6. Faint paper bleed-through ghosting (horizontal shifted low-opacity mirror)
    if rng.random() < 0.14 and not faint:
        base_ghost = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR) if gray.shape != (h, w) else gray
        ghost = np.fliplr(255.0 - base_ghost.astype(np.float32))
        shift_y = rng.randint(-max(1, h // 4), max(1, h // 4))
        ghost = np.roll(ghost, shift_y, axis=0)
        img = img - rng.uniform(0.03, 0.08) * ghost

    # 7. Paper grain / sensor noise (bounded on faint/low-res lines to avoid fog)
    if rng.random() < 0.65:
        max_sigma = 4.5 if (faint or low_res) else 8.5
        sigma = rng.uniform(1.5, max_sigma)
        img = img + np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, img.shape).astype(np.float32)

    out = np.clip(img, 0, 255).astype(np.uint8)

    # 8. Occasional JPEG compression or hard xerox binarization
    art = rng.random()
    if art < 0.25:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(40, 88)])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif art < 0.34 and not low_res and not faint:
        # Binarized legacy PDF scan (common on Archive.org / Waqfeya)
        _, out = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    return out


class ArabicLineRenderer:
    """Renders printed Arabic lines with verified font coverage and realistic scan degradations."""

    def __init__(self, fonts_dir: Path | None = None, alphabet: list[str] | None = None):
        if not features.check("raqm"):
            raise RuntimeError("Pillow was built without libraqm (HarfBuzz/FriBidi); Arabic shaping requires libraqm.")
        self.fonts = discover_fonts(fonts_dir)
        if not self.fonts:
            raise RuntimeError(f"No Arabic-capable fonts found in {fonts_dir or 'system font paths'}.")
        self.alphabet = set(alphabet or DEFAULT_ALPHABET)
        self._font_cache: dict[tuple[Path, int], ImageFont.FreeTypeFont] = {}

    def _get_font(self, path: Path, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(str(path), size=size)
        return self._font_cache[key]

    def pick_font(self, text: str, rng: random.Random) -> FontSpec | None:
        compatible = [f for f in self.fonts if f.covers(text)]
        if not compatible:
            return None
        return rng.choices(compatible, weights=[f.weight for f in compatible], k=1)[0]

    def render_line(
        self,
        text: str,
        *,
        rng: random.Random | None = None,
        font_size: int | None = None,
        degrade: bool = True,
    ) -> np.ndarray | None:
        """Render ``text`` to a grayscale uint8 numpy array framed like ``line_crops``."""
        rng = rng or random.Random()
        text = normalize_label(text)
        if not text:
            return None
        spec = self.pick_font(text, rng)
        if spec is None:
            return None
        size = font_size or rng.randint(24, 52)
        font = self._get_font(spec.path, size)
        direction = "rtl" if paragraph_base(text) else "ltr"
        lang = "en" if direction == "ltr" else "ar"

        # Measure accurately with HarfBuzz shaping
        dummy = Image.new("L", (16, 16), 255)
        draw = ImageDraw.Draw(dummy)
        try:
            bbox = draw.textbbox((0, 0), text, font=font, direction=direction, language=lang)
        except Exception:
            return None
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw < 4 or th < 4:
            return None

        pad_v = max(4, round(rng.uniform(0.16, 0.28) * th))
        pad_h = max(6, round(rng.uniform(0.30, 0.55) * th))
        cw = math.ceil(tw) + 2 * pad_h
        ch = math.ceil(th) + 2 * pad_v
        canvas = Image.new("L", (cw, ch), 255)
        draw = ImageDraw.Draw(canvas)
        draw.text((pad_h - bbox[0], pad_v - bbox[1]), text, fill=0, font=font, direction=direction, language=lang)
        arr = np.asarray(canvas, dtype=np.uint8)
        if arr.min() > 240:  # nothing drawn
            return None
        if degrade:
            arr = degrade_scan(arr, rng)
        return arr


def generate_dataset(
    out_dir: Path,
    count: int,
    *,
    fonts_dir: Path | None = None,
    corpus_path: Path | None = None,
    seed: int = 0,
    degrade: bool = True,
) -> Path:
    """Write ``count`` synthetic Arabic line PNGs + ``labels.tsv`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    renderer = ArabicLineRenderer(fonts_dir=fonts_dir)

    if corpus_path and corpus_path.exists():
        pool = [normalize_label(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        pool = list(BUILTIN_SAMPLE_LINES)

    rows: list[str] = []
    attempts = 0
    while len(rows) < count and attempts < count * 5:
        attempts += 1
        raw = rng.choice(pool)
        text = augment_arabic_text(raw, rng) if corpus_path else normalize_label(raw)
        img = renderer.render_line(text, rng=rng, degrade=degrade)
        if img is None:
            continue
        name = f"images/line_{len(rows):06d}.png"
        Image.fromarray(img).save(out_dir / name)
        rows.append(f"{name}\t{text}")

    labels_path = out_dir / "labels.tsv"
    labels_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return labels_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Arabic printed text lines + labels.tsv.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--fonts-dir", type=Path, default=Path("data/fonts"))
    parser.add_argument("--corpus", type=Path, help="optional UTF-8 text file of Arabic lines (1 per line)")
    parser.add_argument("--no-degrade", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    labels = generate_dataset(
        args.out,
        args.count,
        fonts_dir=args.fonts_dir,
        corpus_path=args.corpus,
        seed=args.seed,
        degrade=not args.no_degrade,
    )
    print(f"wrote {labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
