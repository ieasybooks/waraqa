"""Tests for line preprocessing, contrast normalization, dark-mode inversion, and line cropping."""

from __future__ import annotations

import numpy as np

from waraqa.ocr import (
    LINE_HEIGHT,
    _batches,
    line_crops,
    normalize_contrast,
    preprocess,
    scale_to_height,
    trim_margins,
)


def test_normalize_contrast_inverts_dark_background():
    # Light strokes on a dark background -> dark strokes on a light paper background
    img = np.full((40, 200), 25, dtype=np.uint8)
    img[14:26, 20:180] = 235
    norm = normalize_contrast(img, gentle=True)
    assert norm[0, 0] > 180
    assert norm[20, 100] < 80
    # preprocess(crop=False) must also invert dark-background lines so paper≈0 and ink≈1
    ink = preprocess(img, crop=False)
    assert ink[0, 0] < 0.2
    assert ink[ink.shape[0] // 2, ink.shape[1] // 2] > 0.7


def test_line_crops_preserves_thin_1px_strokes_at_low_dpi():
    # 72-DPI tiny line (h=22px) with a 1px vertical stem (e.g. Arabic Alef) near the right edge
    img = np.full((22, 120), 255, dtype=np.uint8)
    img[5:17, 15:90] = 20
    img[5:17, 108] = 20  # isolated 1px Alef stem on the right
    crops = line_crops(img, split=False)
    assert len(crops) == 1
    # Ensure the isolated 1px Alef was not erased by median blur or cropped away
    assert crops[0].shape[1] >= 95


def test_line_crops_preserves_isolated_1px_strokes_above_median_threshold():
    # Taller line (h=48px >= 36px where medianBlur(3) runs) with an isolated 1px Alef far to the right
    # and a single-pixel dust speckle far to the left that should still be ignored.
    img = np.full((48, 220), 255, dtype=np.uint8)
    img[24, 5] = 10  # 1px speckle noise (must stay ignored)
    img[12:36, 40:120] = 20  # main word body
    img[12:36, 175] = 20  # isolated 1px vertical Alef stem (55px away from main body)
    crops = line_crops(img, split=False)
    assert len(crops) == 1
    # Crop must span from main body through the isolated Alef at x=175 (width >= 135) without pulling in x=5.
    assert crops[0].shape[1] >= 135
    assert crops[0].shape[1] < 205


def test_line_crops_splits_multiline_and_keeps_margins():
    canvas = np.full((120, 240), 245, dtype=np.uint8)
    # Two distinct horizontal text bands
    canvas[20:40, 20:220] = 20
    canvas[75:95, 30:210] = 20
    crops = line_crops(canvas, split=True)
    assert len(crops) == 2
    for c in crops:
        scaled = scale_to_height(c, LINE_HEIGHT)
        assert scaled.shape[0] == LINE_HEIGHT
        assert scaled.dtype == np.float32
        assert scaled.max() > 0.5


def test_trim_margins_and_batches():
    canvas = np.full((200, 400), 250, dtype=np.uint8)
    canvas[90:110, 150:250] = 10
    trimmed = trim_margins(canvas)
    assert trimmed.shape[0] < canvas.shape[0]
    assert trimmed.shape[1] < canvas.shape[1]

    inputs = [np.zeros((48, w), np.float32) for w in (100, 400, 120, 380, 1000)]
    groups = list(_batches(inputs))
    assert sorted(i for g in groups for i in g) == list(range(len(inputs)))


def test_text_line_detector_small_image_scale_145_to_159():
    from waraqa.book.text_lines import MARGIN, TextLineDetector

    det = TextLineDetector.__new__(TextLineDetector)
    # Stub _detect to return a known box in padded/resized coords (at x=50..250, y=40..90 in original image)
    det._detect = lambda big: [(50.0 + MARGIN, 40.0 + MARGIN, 250.0 + MARGIN, 90.0 + MARGIN)]  # type: ignore[method-assign]

    for h in (145, 150, 159):
        gray = np.full((h, 400), 255, dtype=np.uint8)
        boxes = det.detect(gray)
        assert boxes == [(50.0, 40.0, 250.0, 90.0)], f"height={h} distorted box: {boxes}"


def test_16bit_grayscale_images_scale_instead_of_clipping_to_white(tmp_path):
    from PIL import Image

    from waraqa.book.source import colour_or_gray, iter_pages
    from waraqa.ocr import to_gray

    arr16 = np.full((60, 160), 60000, dtype=np.uint16)
    arr16[15:45, 25:135] = 4000  # dark 16-bit ink (> 255, previously clipped to solid white 255!)
    im16 = Image.fromarray(arr16)
    png16 = tmp_path / "scan16.png"
    im16.save(png16)

    for g in (
        to_gray(png16),
        to_gray(arr16),
        np.asarray(colour_or_gray(im16)),
        np.asarray(next(iter_pages(png16)).image),
    ):
        assert g.dtype == np.uint8
        assert g[5, 5] >= 225, f"paper should stay bright, got {g[5, 5]}"
        assert g[30, 80] <= 25, f"16-bit ink should scale to dark gray, got {g[30, 80]}"


def test_recognize_streams_in_bounded_windows_and_caps_batch_size():
    from waraqa.ocr import MAX_BATCH_SIZE, RECOGNIZE_WINDOW, Recognition, Waraqa

    # 1. _batches caps batch count even for hundreds of tiny narrow lines.
    tiny = [np.zeros((64, 8), np.float32) for _ in range(200)]
    batches = list(_batches(tiny))
    assert all(len(b) <= MAX_BATCH_SIZE for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(200))

    # 2. recognize() starts running _recognize_lines before exhausting a large generator.
    ocr = Waraqa.__new__(Waraqa)
    ocr.finder = None
    ocr.line_height = 64
    ocr.max_width = 2048

    yielded = 0
    yielded_at_first_infer: list[int] = []
    max_window_seen = 0

    def _fake_recognize_lines(inputs):
        nonlocal max_window_seen
        if not yielded_at_first_infer:
            yielded_at_first_infer.append(yielded)
        max_window_seen = max(max_window_seen, len(inputs))
        return [Recognition(f"w={arr.shape[1]}", f"w={arr.shape[1]}", 1.0) for arr in inputs]

    ocr._recognize_lines = _fake_recognize_lines  # type: ignore[method-assign]

    def _gen():
        nonlocal yielded
        for k in range(150):
            yielded += 1
            yield np.full((32, 80 + (k % 10)), 255, dtype=np.uint8)

    out = ocr.recognize(_gen(), crop=False, split=False)
    assert len(out) == 150
    assert yielded_at_first_infer == [RECOGNIZE_WINDOW]
    assert max_window_seen <= RECOGNIZE_WINDOW


def test_recognize_flushes_mid_image_when_single_input_yields_many_crops(monkeypatch):
    import waraqa.ocr as ocr_mod
    from waraqa.ocr import RECOGNIZE_WINDOW, Recognition, Waraqa

    ocr = Waraqa.__new__(Waraqa)
    ocr.finder = None
    ocr.line_height = 64
    ocr.max_width = 2048

    many_crops = [np.full((24, 60), 255, dtype=np.uint8) for _ in range(RECOGNIZE_WINDOW * 3 + 5)]
    monkeypatch.setattr(ocr_mod, "line_crops", lambda *args, **kwargs: many_crops)

    window_sizes: list[int] = []

    def _fake_recognize_lines(inputs):
        window_sizes.append(len(inputs))
        return [Recognition(f"L{idx}", f"L{idx}", 0.5) for idx in range(len(inputs))]

    ocr._recognize_lines = _fake_recognize_lines  # type: ignore[method-assign]
    out = ocr.recognize([np.full((200, 100), 255, dtype=np.uint8)], crop=True, split=True)
    assert len(out) == 1
    assert len(out[0].text.splitlines()) == len(many_crops)
    assert max(window_sizes) <= RECOGNIZE_WINDOW
    assert len(window_sizes) >= 4
