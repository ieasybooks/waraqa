from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, features

from waraqa import cli
from waraqa.book import PageOptions, load_pages
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.layout_detector import Region
from waraqa.book.page import Source
from waraqa.ocr import Recognition

LIMIT = PageOptions(max_image_side=200)


def _models(seen, *, turn=0):
    def detect(pixels):
        seen.append(pixels.shape)
        # Orientation probes try the original, then 90 and 270 degrees.
        if turn and len(seen) != (2 if turn == 90 else 3):
            return [(8, 10, 18, 190)]
        return [(10, 10, 190, 24), (10, 30, 190, 46), (10, 51, 190, 67)]

    def recognize(images, **kwargs):
        return [Recognition("هذه عبارة كاملة", "ةلماك ةرابع هذه", 0.94) for image in images]

    return Models(
        reader=SimpleNamespace(recognize=recognize),
        lines=SimpleNamespace(detect=detect),
        layout=SimpleNamespace(detect=lambda image: [Region("picture", (37, 74, 202, 137), 0.99)]),
        couplets=SimpleNamespace(pairs=lambda *args: []),
    )


def _pattern():
    y, x = np.indices((271, 403))
    return Image.fromarray(np.stack([x, y, x + y], axis=2).astype(np.uint8))


@pytest.mark.parametrize("mode", ["L", "RGB", "1", "RGBA", "I;16"])
@pytest.mark.parametrize("turn", [0, 90, 270])
def test_original_oriented_geometry_and_full_resolution_pixels(mode, turn):
    original = _pattern().convert(mode)
    if mode == "RGBA":
        alpha = Image.new("L", original.size, 120)
        original.putalpha(alpha)
        expected = Image.new("RGB", original.size, "white")
        expected.paste(original, mask=alpha)
    elif mode == "I;16":
        expected = _pattern().convert("L")
        original = Image.fromarray(np.array(expected, dtype=np.uint16) * 257)
    else:
        expected = original.convert("RGB" if mode == "RGB" else "L")
    image = original.rotate(-turn, expand=True)
    before = image.tobytes()
    seen = []
    result = analyze_page(_models(seen, turn=turn), "scan", image, options=LIMIT)
    assert image.tobytes() == before
    assert seen[0] == ((200, 134) if turn else (134, 200))
    page = result.page
    assert (page.width, page.height, page.rotation) == (403, 271, turn)
    assert page.lines[1].box == (20, 61, 383, 93)
    (asset,) = page.assets
    assert asset.box == (75, 150, 403, 271)
    assert result.crops[asset.file] == expected.crop((71, 146, 403, 271))


def test_maximum_size_does_not_enlarge_or_resize_pdf_pages():
    for image, source in [(_pattern(), Source("source.pdf", 0, 1.0)), (_pattern().resize((201, 135)), None)]:
        seen = []
        capped = analyze_page(_models(seen), "scan", image, source, options=PageOptions(max_image_side=220))
        default = analyze_page(_models([]), "scan", image, source)
        assert seen == [image.size[::-1]]
        assert capped.page.to_dict() == default.page.to_dict() and capped.crops == default.crops


@pytest.mark.parametrize("invalid", [0, -1, True, 1.2, "200"])
def test_limit_requires_a_positive_number_of_pixels(invalid):
    with pytest.raises(ValueError, match="max_image_side"):
        PageOptions(max_image_side=invalid)


@pytest.mark.parametrize("workers", [1, 2])
def test_cli_limit_survives_image_conversion_and_reload(monkeypatch, tmp_path, workers):
    import concurrent.futures
    import importlib

    conv = importlib.import_module("waraqa.book.convert")
    path = tmp_path / "large.png"
    original = _pattern()
    original.save(path)
    out = tmp_path / "book"
    seen = []
    monkeypatch.setattr(conv, "resolve_model_paths", lambda **kwargs: object())
    monkeypatch.setattr(conv, "load_models_from_paths", lambda paths, **kwargs: _models(seen))
    monkeypatch.setattr(conv, "_WORKER_MODELS", _models(seen))
    monkeypatch.setattr(conv, "_worker_init", lambda paths: None)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    assert cli.main([str(path), "--page", "--max-image-side", "200", "--workers", str(workers), "-o", str(out)]) == 0
    (page,) = load_pages(out)
    assert seen == [(134, 200)]
    assert page.lines[1].box == (20, 61, 383, 93)
    assert page.image_path == str(path)
    with Image.open(out / "assets" / page.assets[0].file) as crop:
        assert np.array_equal(crop, original.crop((71, 146, 403, 271)))


def test_invalid_limit_fails_before_loading_weights(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--page", str(tmp_path / "input.png"), "--max-image-side", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize(("bounds", "edge", "inside"), [((45, 54), 50, False), ((45, 57), 51, True)])
def test_scaling_keeps_text_on_the_same_side_of_picture_boundaries(tmp_path, bounds, edge, inside):
    from waraqa.book import convert
    from waraqa.book.geometry import contains_center
    from waraqa.book.render import BookRenderer

    path = tmp_path / "source.png"
    Image.new("RGB", (250, 250), "white").save(path)
    models = _models([])
    models.lines.detect = lambda image: [(10, bounds[0], 140, bounds[1]), (4, 5, 20, 11), (4, 12, 20, 18)]
    models.layout.detect = lambda image: [Region("picture", (0, edge, 180, 180), 0.99)]
    texts = ["كلام لا يضيع", "سطر أول", "سطر ثان"]
    models.reader.recognize = lambda *a, **kw: [Recognition(t, t[::-1], 0.95) for t in texts]
    out = tmp_path / "book"
    result = convert(path, out, models=models, options=LIMIT)
    (saved,) = load_pages(out)
    for page in [result.pages[0], saved]:
        layout = page.layout_page()
        assert contains_center(layout.assets[0].box, layout.lines[0].box) == inside
        rendered = " ".join(BookRenderer().render([page]))
        assert (texts[0] in rendered) is not inside
    for f in (result.markdown, result.html):
        assert (texts[0] in f.read_text()) is not inside


@pytest.mark.skipif(not features.check("littlecms2"), reason="Pillow needs LittleCMS for LAB conversion")
def test_capped_lab_tiff_keeps_native_rgb_pixels(tmp_path):
    from waraqa.book import convert

    path = tmp_path / "scan.tif"
    _pattern().convert("LAB").save(path)
    with Image.open(path) as image:
        expected = image.convert("RGB").crop((71, 146, 403, 271))
    out = tmp_path / "out"
    (page,) = convert(path, out, models=_models([]), options=LIMIT).pages
    with Image.open(out / "assets" / page.assets[0].file) as crop:
        assert np.array_equal(crop, expected)


def test_distant_asset_cannot_shift_line_on_a_shared_axis():
    image = Image.new("L", (300, 300), 255)
    models = _models([])
    models.lines.detect = lambda pixels: [(5, 10, 145, 30), (5, 40, 145, 60), (5, 70, 145, 90)]
    models.layout.detect = lambda pixels: [Region("picture", (75, 110, 180, 195), 0.99)]
    page = analyze_page(models, "scan", image, options=LIMIT).page
    assert page.assets and page.lines[0].box == (8, 15, 218, 45)


def test_small_color_accent_yields_the_same_asset_with_or_without_a_limit(tmp_path):
    from waraqa.book import convert

    path = tmp_path / "small-accent.png"
    image = Image.new("RGB", (400, 400), "white")
    image.paste("red", (90, 180, 96, 186))
    image.save(path)
    saved = []
    for limit in (None, 400, 200):
        out = tmp_path / str(limit)
        models = _models([])
        models.layout.detect = lambda page: [
            Region("picture", (page.width * 0.15, page.height * 0.4, page.width * 0.65, page.height * 0.8), 0.99)
        ]
        (page,) = convert(path, out, models=models, options=PageOptions(max_image_side=limit)).pages
        with Image.open(out / "assets" / page.assets[0].file) as crop:
            saved.append(crop.copy())
    assert saved[0] == saved[1] == saved[2]


@pytest.mark.parametrize("label", ["picture", "table", "formula", "ornament"])
@pytest.mark.parametrize(
    "top,region", [(1916, (242, 1850, 900, 2010)), (1917, (180, 1850, 900, 1926))], ids=["beside", "below"]
)
def test_asset_boundary_does_not_turn_body_text_into_a_page_number(tmp_path, top, region, label):
    from waraqa.book import convert
    from waraqa.book.geometry import contains_center

    path = tmp_path / "scan.png"
    Image.new("L", (1875, 2750), 255).save(path)
    models = _models([])
    models.lines.detect = lambda image: [
        (204, top, 279, 1936),
        (100, 200, 1350, 230),
        (100, 650, 1350, 680),
        (100, 2100, 1350, 2130),
    ]
    models.layout.detect = lambda image: [Region(label, region, 0.99)]
    texts = ["١٢٣٤", "السطر الأول", "السطر الثاني", "السطر الأخير"]
    models.reader.recognize = lambda *a, **kw: [Recognition(t, t[::-1], 0.95) for t in texts]
    out = tmp_path / "book"
    result = convert(path, out, models=models, options=PageOptions(max_image_side=2200))
    (saved,) = load_pages(out)
    line = saved.lines[0]
    layout = saved.layout_page()
    assert not contains_center(layout.assets[0].box, layout.lines[0].box)
    assert line.box[3] == 2420 and line.role == "body"
    for file in (result.html, result.markdown, result.text):
        assert texts[0] in file.read_text(encoding="utf-8")


def test_adjusted_line_stays_inside_native_image_at_the_right_edge():
    from waraqa.book.geometry import contains_center

    models = _models([])
    models.lines.detect = lambda image: [(10, 70, 180, 86), (2, 5, 110, 20), (2, 28, 110, 44)]
    models.layout.detect = lambda image: [Region("picture", (95, 60, 185, 175), 0.99)]
    result = analyze_page(models, "scan", Image.new("L", (221, 221), 255), options=PageOptions(max_image_side=180))
    (asset,) = result.page.assets
    line = result.page.lines[0]
    layout = result.page.layout_page()
    assert contains_center(layout.assets[0].box, layout.lines[0].box)
    assert line.box[2] == asset.box[2] == result.page.width


@pytest.mark.parametrize("fraction", [0, 0.95])
def test_native_padding_applies_after_projection_of_fractional_bounds(fraction):
    image = Image.new("L", (1600, 1600), 255)
    image.putpixel((1023, 1151), 0)
    models = _models([])
    region = (15, 75, 127 + fraction, 143 + fraction)
    models.layout.detect = lambda page: [Region("picture", region, 0.99)]
    result = analyze_page(models, "scan", image, options=LIMIT)
    (asset,) = result.page.assets
    assert asset.box == (120, 600, 1016 + round(fraction * 8), 1144 + round(fraction * 8))
    assert result.crops[asset.file].getextrema() == ((0, 255) if fraction else (255, 255))


def test_native_box_uses_the_original_fractional_region():
    models = _models([])
    models.layout.detect = lambda page: [Region("picture", (15.05, 75.05, 15.98, 88.97), 0.99)]
    result = analyze_page(models, "p", Image.new("L", (1600, 1600), 255), options=LIMIT)
    (asset,) = result.page.assets
    assert asset.box == (120, 600, 128, 712)


def test_book_rules_use_the_detection_grid_even_without_assets():
    from waraqa.book import Role
    from waraqa.book.book_rules import fix_book

    models = _models([])
    models.lines.detect = lambda pixels: [
        (204, 1917, 279, 1936),
        (100, 200, 1350, 230),
        (100, 650, 1350, 680),
        (100, 2100, 1350, 2130),
    ]
    models.layout.detect = lambda page: []
    texts = ["١٢٣٤", "السطر الأول", "السطر الثاني", "السطر الأخير"]
    models.reader.recognize = lambda *a, **kw: [Recognition(t, t[::-1], 0.95) for t in texts]
    page = analyze_page(models, "p", Image.new("L", (1875, 2751), 255), options=PageOptions(max_image_side=2200)).page
    assert page.lines[0].box[3] / page.height > 0.88
    fix_book([page])
    assert page.lines[0].role == Role.BODY and texts[0] in page.text


@pytest.mark.parametrize("change", [{"width": 0}, {"height": 1000}, {"width": True}])
def test_malformed_analysis_frame_is_rejected_on_reload(change):
    from waraqa.book import Page

    data = analyze_page(_models([]), "scan", _pattern(), options=LIMIT).page.to_dict()
    data["analysis"].update(change)
    with pytest.raises(ValueError, match="analysis"):
        Page.from_dict(data)


@pytest.mark.parametrize("operation", ["add", "rename", "move", "remove"])
def test_rebuild_uses_current_asset_placements(tmp_path, operation):
    from waraqa.book import Asset, build_outputs, convert

    path, out = tmp_path / "scan.png", tmp_path / "out"
    _pattern().save(path)
    convert(path, out, models=_models([]), options=LIMIT)
    (page,) = load_pages(out)
    expected = [(37, 74, 202, 137)]
    if operation in ("add", "rename"):
        Image.new("RGB", (16, 16), "orange").save(out / "assets" / "logo.png")
    if operation == "add":
        page.assets.insert(0, Asset("picture", (100, 60, 140, 100), "logo.png", 1.0))
        expected.insert(0, (50, 30, 69, 49))
    elif operation == "rename":
        page.assets[0].file = "logo.png"
    elif operation == "move":
        page.assets[0].box = (0, 0, 380, 120)
        expected = [(0, 0, 189, 59)]
    else:
        page.assets.clear()
        expected.clear()
    rebuilt = build_outputs([page], out, "updated")
    (saved,) = load_pages(out)
    assert saved.to_dict()["assets"] == page.to_dict()["assets"]
    if operation == "move":
        assert saved.assets[0].placement is None
    assert [a.box for a in saved.layout_page().assets] == expected
    assert ("هذه عبارة كاملة" in rebuilt.html.read_text()) == (operation != "move")


def test_plain_text_follows_the_analysis_grid_at_a_table_edge():
    from waraqa.book import Page

    models = _models([])
    models.lines.detect = lambda pixels: [(10, 45, 140, 54), (10, 65, 140, 74), (10, 145, 140, 154)]
    models.layout.detect = lambda image: [Region("table", (0, 50, 180, 130), 0.99)]
    words = ["السابق", "الخانة", "اللاحق"]
    models.reader.recognize = lambda crops, **kw: [Recognition(t, t[::-1], 0.95) for t in words[: len(crops)]]
    page = analyze_page(models, "scan", Image.new("L", (250, 250), 255), options=LIMIT).page
    for current in (page, Page.from_dict(page.to_dict())):
        assert current.text.splitlines() == words


@pytest.mark.parametrize(
    ("region", "native"),
    [
        ((205, 84, 215, 96), (399, 168, 400, 192)),
        ((8, 200.1, 50, 201), (16, 399, 100, 400)),
        ((13.05, 75.05, 13.2, 75.2), (26, 150, 27, 151)),
    ],
)
def test_collapsed_or_outlying_asset_keeps_one_native_pixel(region, native):
    models = _models([])
    models.layout.detect = lambda page: [Region("picture", region, 0.99)]
    result = analyze_page(models, "p", Image.new("L", (400, 400), 255), options=LIMIT)
    assert result.page.assets[0].box == native


def test_pages_with_different_picture_bounds_on_the_layout_grid_compare_unequal():
    def sample(region):
        models = _models([])
        models.layout.detect = lambda im: [Region("picture", region, 0.99)]
        return analyze_page(models, "p", Image.new("L", (250, 250), 255), options=LIMIT).page

    a = sample((59.18, 78, 60.46, 132))
    b = sample((58.87, 78, 61.17, 132))
    assert a.assets[0].box == b.assets[0].box
    assert a.layout_page().assets[0].box != b.layout_page().assets[0].box
    assert a != b


def test_coincident_native_rectangles_keep_independent_layout_after_rebuild(tmp_path):
    from waraqa.book import build_outputs, convert

    path, out = tmp_path / "scan.png", tmp_path / "book"
    Image.new("L", (250, 250), 255).save(path)
    models = _models([])
    models.lines.detect = lambda im: [(10, 96, 112, 112), (10, 8, 168, 22), (10, 29, 168, 42)]
    models.layout.detect = lambda im: [
        Region("picture", (59.18, 78, 60.46, 132), 0.99),
        Region("formula", (58.87, 78, 61.17, 132), 0.98),
    ]
    words = ["بقي النص ظاهرا", "أول الكلام", "ثاني الكلام"]
    models.reader.recognize = lambda *args, **kwargs: [Recognition(t, t[::-1], 0.95) for t in words]
    result = convert(path, out, models=models, options=LIMIT)
    assert words[0] in result.html.read_text()
    (page,) = load_pages(out)
    assert page.assets[0].box == page.assets[1].box == (74, 98, 76, 165)
    page.assets.reverse()
    rebuilt = build_outputs([page], out, "edited")
    (saved,) = load_pages(out)
    assert {a.label: a.box for a in saved.layout_page().assets} == {
        "picture": (59, 78, 60, 132),
        "formula": (58, 78, 61, 132),
    }
    assert all(words[0] in f.read_text() for f in (rebuilt.html, rebuilt.markdown, rebuilt.text))


@pytest.mark.parametrize(("side", "cap"), [(800, 200), (400, 100)])
def test_copying_a_picture_between_grids_cannot_hide_text(tmp_path, side, cap):
    from copy import deepcopy

    from waraqa.book import build_outputs, convert

    src, dest = tmp_path / "src.png", tmp_path / "dest.png"
    Image.new("L", (400, 400), 255).save(src)
    Image.new("L", (side, side), 255).save(dest)
    models = _models([])
    models.layout.detect = lambda im: [Region("picture", (50.9, 50.9, 150.9, 150.9), 0.99)]
    convert(src, tmp_path / "source", models=models, options=LIMIT)
    (original,) = load_pages(tmp_path / "source")
    picture = deepcopy(original.assets[0])
    assert picture.box == (102, 102, 302, 302) and picture.placement is not None

    models.layout.detect = lambda im: []
    models.lines.detect = lambda im: [(50, 78, 90, 96), (5, 8, 90, 20), (5, 35, 90, 46)]
    words = ["النص المحفوظ", "الأول", "الثاني"]
    models.reader.recognize = lambda *a, **kw: [Recognition(t, t[::-1], 0.95) for t in words]
    out = tmp_path / "target"
    convert(dest, out, models=models, options=PageOptions(max_image_side=cap))
    (page,) = load_pages(out)
    page.assets.append(picture)
    with Image.open(tmp_path / "source" / "assets" / picture.file) as crop:
        (out / "assets").mkdir(exist_ok=True)
        crop.save(out / "assets" / picture.file)
    result = build_outputs([page], out, "edited")
    (saved,) = load_pages(out)
    assert saved.layout_page().assets[0].box == (26, 26, 76, 76)
    assert saved.assets[0].placement is None
    assert all(words[0] in f.read_text() for f in (result.html, result.markdown, result.text))


def test_removing_an_asset_from_saved_json_has_no_parallel_list_to_edit():
    from waraqa.book import Page

    data = analyze_page(_models([]), "scan", _pattern(), options=LIMIT).page.to_dict()
    assert data["schema_version"] == 2 and data["analysis"] == {"width": 200, "height": 134}
    assert "placement" in data["assets"][0]
    data["assets"].clear()
    assert not Page.from_dict(data).layout_page().assets
    del data["analysis"]
    with pytest.raises(ValueError, match="schema_version"):
        Page.from_dict(data)


def test_reversible_asset_needs_no_extra_geometry():
    models = _models([])
    models.layout.detect = lambda page: [Region("picture", (45, 70, 160, 145), 0.99)]
    result = analyze_page(models, "scan", Image.new("L", (400, 400), 255), options=LIMIT)
    assert "placement" not in result.page.to_dict()["assets"][0]


@pytest.mark.parametrize("value", [[], {}, {"grid": [12]}])
def test_invalid_saved_asset_placement_is_rejected(value):
    from waraqa.book import Page

    data = analyze_page(_models([]), "scan", _pattern(), options=LIMIT).page.to_dict()
    data["assets"][0]["placement"] = value
    with pytest.raises(ValueError, match="placement"):
        Page.from_dict(data)
