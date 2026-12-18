"""Render shaped Arabic into separate ink layers and independent unvocalized controls."""

from __future__ import annotations

from dataclasses import dataclass

import freetype
import numpy as np
import uharfbuzz as hb

PHRASES = (
    "كَتَبَ سَعِيدٌ دَرْسَهُ وَوَضَعَ الْكِتَابَ عَلَى مَكْتَبِهِ",
    "رَأَيْتُ طَائِرًا صَغِيرًا يَطِيرُ فَوْقَ شَجَرَةٍ كَبِيرَةٍ",
    "قَرَأَ الْمُعَلِّمُ نَصًّا جَمِيلًا فِي مَجْلِسِ الْعِلْمِ",
    "سَارَ الْمُسَافِرُونَ إِلَى قَرْيَةٍ قَرِيبَةٍ مِنَ الْبَحْرِ",
    "وَقَفَ الرَّجُلُ عِنْدَ بَابِ الدَّارِ يَنْتَظِرُ وَلَدَهُ",
    "هَلْ سَمِعْتَ صَوْتَ الْمَطَرِ عَلَى سَطْحِ الْبَيْتِ",
)
SIGNS = "١ح٣م۞عﷺۖۗۘۙۚۛۜ"
MARKS = frozenset("ًٌٍَُِّْ")


@dataclass
class Mask:
    text: str
    top: int
    pixels: np.ndarray


@dataclass
class Print:
    base: np.ndarray
    marks: np.ndarray
    notes: np.ndarray
    rows: list[Mask]
    signs: list[Mask]

    def image(self):
        return 255 - np.maximum(np.maximum(self.base, self.marks), self.notes)


class Face:
    def __init__(self, path, size):
        self.font = hb.Font(hb.Face(path.read_bytes()))
        self.font.scale = size * 64, size * 64
        self.face = freetype.Face(str(path))
        self.face.set_pixel_sizes(0, size)
        self.glyphs = {}

    def shape(self, text):
        buffer = hb.Buffer()
        # Keep marks distinct from their base character even when the font substitutes alternates.
        buffer.cluster_level = hb.BufferClusterLevel.CHARACTERS
        buffer.add_codepoints(list(map(ord, text)))
        buffer.direction, buffer.script, buffer.language = "rtl", "arab", "ar"
        hb.shape(self.font, buffer)
        return list(zip(buffer.glyph_infos, buffer.glyph_positions, strict=True))

    def width(self, text):
        return round(sum(pos.x_advance for _, pos in self.shape(text)) / 64)

    def glyph(self, gid):
        if gid not in self.glyphs:
            self.face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            slot = self.face.glyph
            bitmap = slot.bitmap
            ink = np.asarray(bitmap.buffer, np.uint8).reshape(bitmap.rows, bitmap.pitch)[:, : bitmap.width]
            self.glyphs[gid] = slot.bitmap_left, slot.bitmap_top, ink
        return self.glyphs[gid]

    def paint(self, text, right, baseline, base, marks):
        glyphs = self.shape(text)
        pen = 64 * right - sum(pos.x_advance for _, pos in glyphs)
        clusters = sorted({info.cluster for info, _ in glyphs} | {len(text)})
        spans = {a: text[a:b] for a, b in zip(clusters, clusters[1:])}
        for info, pos in glyphs:
            if not info.codepoint:
                raise ValueError(f"Font cannot render {text!r}")
            left, top, ink = self.glyph(info.codepoint)
            x = round((pen + pos.x_offset) / 64) + left
            y = baseline - round(pos.y_offset / 64) - top
            pen += pos.x_advance
            if not ink.size:
                continue
            h, w = ink.shape
            if x < 0 or y < 0 or x + w > base.shape[1] or y + h > base.shape[0]:
                raise ValueError(f"Clipped glyph in {text!r}")
            # A mixed cluster, spacing glyph, hamza or dot stays with the protected ink.
            target = pos.x_advance == 0 and all(c in MARKS for c in spans[info.cluster])
            layer = marks if target else base
            dest = layer[y : y + h, x : x + w]
            np.maximum(dest, ink, out=dest)


def _row(face, text, right, y, px, base, marks):
    top = y - 2 * px
    region = slice(top, top + 4 * px)
    layer = np.zeros_like(base[region])
    vowels = np.zeros_like(layer)
    face.paint(text, right, 2 * px, layer, vowels)
    if not (layer >= 128).any():
        raise ValueError(f"Empty reference mask for {text!r}")
    np.maximum(base[region], layer, out=base[region])
    np.maximum(marks[region], vowels, out=marks[region])
    # Use the full ink height for spacing, but only body pixels for row coverage.
    ys = np.flatnonzero(np.maximum(layer, vowels).max(axis=1) >= 128)
    start, stop = int(ys[0]), int(ys[-1]) + 1
    return Mask(text, top + start, layer[start:stop] >= 128)


def _sign(face, text, x, bottom, px, notes):
    # A pause sign can have zero advance and a large vertical offset. Place
    # its actual ink above both rows, independent of the font's baseline.
    tile = np.zeros((4 * px, notes.shape[1]), np.uint8)
    face.paint(text, x, 2 * px, tile, tile)
    ys = np.flatnonzero(tile.any(axis=1))
    if not (tile >= 128).any():
        raise ValueError(f"Empty annotation mask for {text!r}")
    ink = tile[ys[0] : ys[-1] + 1]
    top = bottom - len(ink)
    if top < 0 or notes[top:bottom].any():
        raise ValueError(f"No room for annotation {text!r}")
    notes[top:bottom] = ink
    return Mask(text, top, ink >= 128)


def render(path, kind, px, pitch):
    face = Face(path, px)
    small_px = round(0.55 * px)
    small = Face(path, small_px) if kind == "annotated" else None
    if kind == "book":
        width, height = 1556, 2200
        count = int((height - 5 * px) // (pitch * px)) + 1
    elif kind in ("short", "annotated"):
        width = max(map(face.width, PHRASES)) + 4 * px
        height = round(5 * px + 13 * pitch * px)
        count = 14
    else:
        raise ValueError(f"Unknown page kind {kind}")
    right = width - 2 * px
    base = np.zeros((height, width), np.uint8)
    marks, notes, plain = np.zeros_like(base), np.zeros_like(base), np.zeros_like(base)
    rows, controls, signs = [], [], []
    for i in range(count):
        y = round((2.3 + i * pitch) * px)
        j = i % len(PHRASES)
        text = PHRASES[j]
        if kind == "book":
            words = " ".join(PHRASES[j:] + PHRASES[:j]).split()
            while len(words) > 1 and face.width(" ".join(words)) > width - 4 * px:
                words.pop()
            text = " ".join(words)
        rows.append(_row(face, text, right, y, px, base, marks))
        stripped = "".join(c for c in text if c not in MARKS)
        controls.append(_row(face, stripped, right, y, px, plain, plain))
        if small is not None:
            sign = SIGNS[i % len(SIGNS)]
            x = right - int(face.width(text) * (0.25 + 0.1 * (i % 5)))
            bottom = min(rows[-1].top, controls[-1].top) - 2
            signs.append(_sign(small, sign, x, bottom, small_px, notes))
    if small is not None and any(np.any(layer[notes != 0]) for layer in (base, marks, plain)):
        raise ValueError("Annotation overlaps a printed row")
    return Print(base, marks, notes, rows, signs), Print(plain, np.zeros_like(marks), notes, controls, signs)
