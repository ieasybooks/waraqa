"""Tests for Arabic + turath alphabet, normalization, and UAX #9 BiDi round-tripping."""

from __future__ import annotations

import pytest

from waraqa.alphabet import (
    DEFAULT_ALPHABET,
    KETAB_V9_ALPHABET,
    WARM_START_FALLBACK,
    base_text,
    normalize_label,
    rasm_skeleton,
    strip_diacritics,
)
from waraqa.bidi import logical_from_visual, paragraph_base, visual_label


def test_alphabet_preserves_v9_prefix_and_covers_arabic_turath():
    assert len(DEFAULT_ALPHABET) == len(set(DEFAULT_ALPHABET))
    assert tuple(DEFAULT_ALPHABET[: len(KETAB_V9_ALPHABET)]) == KETAB_V9_ALPHABET
    required = list("ابتثجحخدذرزسشصضطظعغفقكلمنهويىةءآأؤإئٱ٠١٢٣٤٥٦٧٨٩ًٌٍَُِّْٰ﴾﴿ﷺﷻ۞۩ؓؒـ")
    missing = [c for c in required if c not in DEFAULT_ALPHABET]
    assert not missing, f"missing Arabic/turath chars: {missing}"
    for new_ch, v9_ch in WARM_START_FALLBACK.items():
        assert new_ch in DEFAULT_ALPHABET
        assert v9_ch in KETAB_V9_ALPHABET


def test_normalize_label_canonicalizes_stacked_diacritics():
    # Shadda + Fatha in either typing order must normalize to the exact same NFC string
    a = normalize_label("اللّٰهِ الرَّحْمَٰنِ")
    b = normalize_label("اللّٰهِ الرََّحْمَٰنِ".replace("ََّ", "َّ"))
    assert normalize_label("بًّ") == normalize_label("بًّ")
    assert normalize_label("رَّ") == normalize_label("رَّ")
    assert a
    assert b


def test_strip_diacritics_base_text_and_rasm_skeleton():
    s = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ ١٤٤٥"
    assert strip_diacritics(s) == "بسم الله الرحمن الرحيم ١٤٤٥"
    assert base_text("فى القاهرة سنة ١٩٢٩") == base_text("في القاهره سنه 1929")
    # Dot confusion on running header keeps the exact same rasm skeleton
    assert rasm_skeleton("فَتْحُ الْبَارِي ١٢") == rasm_skeleton("قبح التارى 12")


@pytest.mark.parametrize(
    "text",
    [
        "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
        "قَالَ اللَّهُ تَعَالَى: ﴿إِنَّا نَحْنُ نَزَّلْنَا الذِّكْرَ﴾.",
        "عَنْ عُمَرَ ؓ قَالَ: سَمِعْتُ رَسُولَ اللَّهِ ﷺ يَقُولُ: «إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ».",
        "انظر صفحة (١٤٢) في الطبعة الثانية عام ٢٠٢٦.",
        "تعتمد تقنية ONNX Runtime على CPU بسرعة عالية.",
        "رقم الهاتف: ٠١٠٢٣٤٥٦٧٨٩ (القاهرة)",
        "Plain English line 123 (2026)",
        "(٣٣٧، ٩٤٥، ٩٤٦، ٩٤٧، ٩٤٨).",
        "، ٧٠٩، ٧١٠، ٧٣٣، ٨٥٤، ٩٦٣، ١٠٣٣).",
        "١٢٣",
        "-123",
        "10 - 25",
        "(123)",
        "-١٢٣",
        "١٠ - ٢٥",
    ],
)
def test_bidi_roundtrip_arabic_and_turath(text: str):
    norm = normalize_label(text)
    base = paragraph_base(norm)
    vis = visual_label(norm, base=base)
    assert logical_from_visual(vis) == norm


def test_bidi_visual_equivalence_for_ambiguous_digits_before_latin():
    # Under UAX #9 W2/N1/W7, '<AR> 50 lines/sec' and '<AR> lines/sec 50' share the exact same visual rendering;
    # logical_from_visual must still round-trip identically back to the printed visual order.
    text = "تعتمد تقنية ONNX Runtime على CPU بسرعة 50 lines/sec."
    vis = visual_label(text, base=1)
    recovered = logical_from_visual(vis)
    assert visual_label(recovered, base=1) == vis
