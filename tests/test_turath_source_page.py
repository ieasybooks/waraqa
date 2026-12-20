"""Tests for grayscale source-page cleanup and framed classical margin separation."""

from __future__ import annotations

import numpy as np
from PIL import Image

from waraqa.book.framed import (
    detect_page_frame,
    framed_marginalia_hints,
    split_boxes_at_frame,
    suppress_detached_vowel_boxes,
)
from waraqa.book.page_clean import (
    clean_page_image,
    clean_scan_borders,
    despeckle_preserve_nuqat,
    dewarp_curved_baselines,
    normalize_illumination_gray,
)
from waraqa.book.roles import Role
from waraqa.book.rules import layout


def test_clean_scan_borders_masks_outer_black_bars_without_touching_text():
    page = np.full((600, 440), 242, dtype=np.uint8)
    page[:14, :] = 18  # top black scanner bar
    page[:, -12:] = 22  # right dark spine gutter
    page[180:204, 80:360] = 35  # interior ink line

    cleaned, changed = clean_scan_borders(page)
    assert changed is True
    assert int(cleaned[:14, :].min()) >= 235
    assert int(cleaned[:, -12:].min()) >= 235
    assert np.array_equal(cleaned[180:204, 80:360], page[180:204, 80:360])


def test_normalize_illumination_evens_gutter_shadow_and_skips_clean_digital_white():
    clean_white = np.full((400, 320), 252, dtype=np.uint8)
    clean_white[120:140, 60:260] = 30
    unchanged, did_norm = normalize_illumination_gray(clean_white)
    assert did_norm is False
    assert np.array_equal(unchanged, clean_white)

    # Shaded yellowed scan: paper dims from 235 on the left down to 145 near the right spine
    x_grad = np.linspace(235.0, 145.0, 360, dtype=np.float32)[None, :]
    shaded = np.broadcast_to(x_grad, (480, 360)).astype(np.uint8).copy()
    shaded[150:170, 50:310] = 28  # text stroke with soft grayscale anti-aliased edge
    shaded[149, 50:310] = 110

    normed, did_norm_shaded = normalize_illumination_gray(shaded)
    assert did_norm_shaded is True
    # Spine background lifts close to clean paper while anti-aliased intermediate gray remains non-binary
    assert float(np.median(normed[60:110, 310:345])) >= 235.0
    unique_tones = set(np.unique(normed[148:172, 50:310]).tolist())
    assert len(unique_tones) > 2  # strictly 8-bit grayscale, never 1-bit binarized


def test_despeckle_removes_1px_dust_while_preserving_3px_arabic_nuqat():
    page = np.full((320, 320), 245, dtype=np.uint8)
    # Isolated 1px and 2px scanner dust specks
    page[50, 60] = 25
    page[90, 140:142] = 30
    # Genuine 3x3 Arabic dot (nuqtah = 9 px) and 2x2 faint sukun (4 px)
    page[160:163, 180:183] = 35
    page[200:202, 210:212] = 45

    cleaned, removed = despeckle_preserve_nuqat(page, max_speck_area=2)
    assert removed == 2
    assert int(cleaned[50, 60]) >= 240
    assert int(cleaned[90, 140]) >= 240
    assert int(cleaned[161, 181]) == 35
    assert int(cleaned[200, 210]) == 45


def test_dewarp_curved_baselines_flattens_bowed_lines_and_leaves_straight_lines_unchanged():
    h, w = 720, 560
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    true_bow = (14.0 * (4.0 * (xs - 0.5) ** 2 - 0.5)).astype(np.float32)

    bowed = np.full((h, w), 246, dtype=np.uint8)
    straight = np.full((h, w), 246, dtype=np.uint8)
    for base_y in range(130, 590, 42):
        for col in range(70, w - 70):
            if (col // 19) % 5 == 0:
                continue  # word gaps
            yb = int(round(base_y + float(true_bow[col])))
            bowed[yb : yb + 9, col] = 32
            straight[base_y : base_y + 9, col] = 32

    _, straight_bow = dewarp_curved_baselines(straight)
    assert straight_bow == 0.0

    flattened, detected_bow = dewarp_curved_baselines(bowed)
    assert detected_bow >= 8.0
    # After dewarping, residual bow on a second pass drops near zero
    _, residual_bow = dewarp_curved_baselines(flattened)
    assert residual_bow < detected_bow * 0.45

    pil_clean, stats = clean_page_image(Image.fromarray(bowed, mode="L"))
    assert pil_clean.mode == "L"
    assert pil_clean.size == (w, h)
    assert stats.dewarp_bow_px >= 8.0


def test_detect_page_frame_splits_bulaq_double_borders_and_orders_matn_before_hawashi():
    h, w = 1000, 760
    page = np.full((h, w), 245, dtype=np.uint8)

    # Double-rule Bulaq inner frame enclosing x=130..630, y=110..890
    for dx in (0, 8):
        page[110:890, 130 + dx : 133 + dx] = 30
        page[110:890, 622 + dx : 625 + dx] = 30
    for dy in (0, 7):
        page[110 + dy : 113 + dy, 130:630] = 30
        page[883 + dy : 886 + dy, 130:630] = 30

    # Simulated interior matn ink lines + outer marginalia ink
    for y in range(155, 845, 48):
        page[y : y + 14, 165:595] = 38
    for y in range(180, 760, 95):
        page[y : y + 10, 650:735] = 45
        page[y : y + 10, 25:110] = 45

    frame = detect_page_frame(page)
    assert frame is not None
    assert 125 <= frame.x_left_outer < frame.x_left_inner <= 145
    assert 618 <= frame.x_right_inner < frame.x_right_outer <= 638

    # A DBNet box fused across the right vertical border splits cleanly into matn + right hawashi
    raw_boxes = [
        (330, 55, 430, 82),  # 0: top header above frame
        (165, 180, 735, 206),  # 1: fused across right frame border -> splits into [matn_row1, right_gloss1]
        (165, 240, 595, 266),  # 2: pure inner matn row 2
        (25, 240, 110, 262),  # 3: left outer margin gloss
    ]
    split = split_boxes_at_frame(raw_boxes, frame)
    assert len(split) == 5

    texts = ["كتاب الإيمان", "حدثنا عبد الله بن يوسف", "حاشية يمنى", "قال أخبرنا مالك", "حاشية يسرى"]
    # Even if layout detector mistakenly hinted outer glosses as BODY, framed_marginalia_hints isolates them
    bad_hints = {0: Role.HEADER, 1: Role.BODY, 2: Role.BODY, 3: Role.BODY, 4: Role.BODY}
    fixed_hints = framed_marginalia_hints(split, frame, bad_hints)
    assert fixed_hints[0] == Role.HEADER
    assert fixed_hints[1] == Role.BODY
    assert fixed_hints[2] == Role.MARGINALIA
    assert fixed_hints[3] == Role.BODY
    assert fixed_hints[4] == Role.MARGINALIA

    ordered = layout(split, texts, w, h, hints=fixed_hints)
    ordered_texts = [texts[i] for i in ordered.order]
    assert ordered_texts == [
        "كتاب الإيمان",
        "حدثنا عبد الله بن يوسف",
        "قال أخبرنا مالك",
        "حاشية يمنى",
        "حاشية يسرى",
    ]


def test_detect_page_frame_ignores_unframed_pages_and_bordered_tables():
    # 1. Plain unframed prose page -> None
    unframed = np.full((900, 680), 248, dtype=np.uint8)
    for y in range(120, 780, 44):
        unframed[y : y + 14, 90:590] = 35
    assert detect_page_frame(unframed) is None

    # 2. Multi-column data table with interior vertical & horizontal grid lines -> None
    table_page = np.full((900, 680), 248, dtype=np.uint8)
    for x in (80, 260, 460, 600):
        table_page[150:750, x : x + 3] = 25
    for y in range(150, 751, 75):
        table_page[y : y + 3, 80:603] = 25
    assert detect_page_frame(table_page) is None


def test_suppress_detached_vowel_boxes_drops_floating_harakat_micro_boxes():
    boxes = [
        (100, 200, 620, 242),  # main Arabic line (w=520, h=42)
        (310, 189, 342, 203),  # tiny detached shadda+fatha halo hugging top of main line (w=32, h=14)
        (100, 265, 620, 307),  # next main Arabic line
    ]
    kept = suppress_detached_vowel_boxes(boxes)
    assert kept == [(100, 200, 620, 242), (100, 265, 620, 307)]
