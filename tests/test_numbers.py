"""The optional second reading of numbers: what it changes, and above all what it must leave alone."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from waraqa import cli
from waraqa.numbers import MIN_CONFIDENCE, NumberReader
from waraqa.ocr import Waraqa, scale_to_height

STRIDE = 4


def picture(text: str, font: ImageFont.FreeTypeFont | None = None) -> np.ndarray:
    font = font or ImageFont.load_default(32)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (int(right - left) + 24, int(bottom - top) + 20), 255)
    ImageDraw.Draw(image).text((12 - left, 10 - top), text, font=font)
    return 1 - np.asarray(image, np.float32) / 255


def sure(ink: np.ndarray) -> str:
    text, confidence = NumberReader(threads=1).read(ink)
    return text if confidence >= MIN_CONFIDENCE else ""


def ctc_steps(text: str, alphabet: str) -> np.ndarray:
    """What a line reader returns for ``text`` with one step per character and a blank after each."""
    steps = np.full((2 * len(text), len(alphabet) + 1), -9.0, np.float32)
    steps[1::2, 0] = 0
    steps[np.arange(0, len(steps), 2), [alphabet.index(c) + 1 for c in text]] = 0
    return steps


def corrected(visual: str, answer: str) -> tuple[str, list[tuple[int, int]]]:
    """``visual`` corrected by a number reader that answers ``answer`` every time, and the columns it was shown."""
    reader, seen = NumberReader.__new__(NumberReader), []
    reader.read = reader.read_line = lambda ink: (
        seen.append((int(ink[0, 0]), int(ink[0, -1]) + 1)) or (answer, 1.0 if answer else 0.0)
    )
    steps = ctc_steps(visual, "".join(sorted(set(visual))))
    columns = np.tile(np.arange(len(steps) * STRIDE, dtype=np.float32), (8, 1))
    return reader.correct(columns, visual, steps, STRIDE), seen


@pytest.mark.parametrize("text", ["2024-05-17", "98.6%", "10:45", "36.75"])
def test_the_shipped_model_reads_western_numbers(text):
    assert sure(picture(text)) == text


@pytest.fixture
def amiri() -> Path:
    path = next(Path("/usr/share/fonts").rglob("Amiri-Regular.ttf"), None)
    return path or pytest.skip("Amiri is not installed")


@pytest.mark.parametrize("text", ["١٥/٠٣/١٤٤٥", "٥٫٢", "٣٦", "٤"])
def test_the_shipped_model_reads_arabic_numbers(text, amiri):
    font = ImageFont.truetype(str(amiri), 32, layout_engine=ImageFont.Layout.BASIC)
    assert sure(picture(text, font)) == text


@pytest.mark.parametrize("text", ["Street", "of"])
def test_words_and_blank_paper_are_no_numbers(text):
    assert sure(picture(text)) == ""
    assert sure(np.zeros((64, 90), np.float32)) == ""


@pytest.mark.parametrize("visual", ["٥ ٢", "٣/٨٩ ٥٢١٫٦٢", "و", "..", "٪٤١٫٦"])
def test_a_line_that_is_only_a_number_is_read_whole(visual):
    assert corrected(visual, "٩") == ("٩", [(0, 2 * len(visual) * STRIDE)])


def test_a_number_in_a_sentence_is_cut_in_the_space_or_half_way_to_a_sign():
    # Characters stand 8 columns apart from column 2 on.
    assert corrected("ab 1 2. cd", "12") == ("ab 12. cd", [(18, 46)])
    assert corrected("ab 1 cd 2 ef", "7") == ("ab 7 cd 7 ef", [(58, 74), (18, 34)])


@pytest.mark.parametrize(
    "answers, expected",
    [
        ([("7.3", 0.6), ("7.3", 0.95)], ("7.3", 0.95)),
        ([("73", 0.99), ("7.3", 0.5)], ("", 0.0)),  # the point is lost in one view
        ([("٤١", 0.8), ("١٤١", 0.97)], ("", 0.0)),  # a rule looks like a one in the other
        ([("", 0.0), ("", 0.0)], ("", 0.0)),
    ],
)
def test_two_views_of_a_whole_line_must_agree(answers, expected):
    reader, left = NumberReader.__new__(NumberReader), iter(answers)
    reader.read = lambda _ink: next(left)
    assert reader.read_line(np.zeros((64, 90), np.float32)) == expected


@pytest.mark.parametrize(
    "visual",
    # Unknown signs, letters, Persian digits, dots between two numbers, empty brackets, words.
    ["12×5", "a 12×5 b", "$12", "3m", "5²", "٣أ", "۴۵", "ab 1 ..... 2", "()", "نعم هو", "", " "],
)
def test_what_the_model_does_not_know_is_left_alone(visual):
    assert corrected(visual, "125")[0] == visual


def test_the_dots_beside_a_page_number_stay_dots():
    text, seen = corrected("٤ . .. .. ....", "٧")
    assert text == "٧ . .. .. ...." and seen == [(0, 10)]


def test_an_unsure_reading_changes_nothing():
    assert corrected("ab 12 cd", "")[0] == "ab 12 cd"
    assert corrected("12", "")[0] == "12"


def test_only_a_reader_that_asked_for_numbers_uses_them():
    line = scale_to_height(np.uint8(255 * (1 - picture("36.75"))))
    alphabet = "0123456789. "

    class _Session:
        def run(self, _outputs, inputs):
            # One step for every four columns, as the line reader has; it lost the point.
            steps = np.full((inputs["image"].shape[3] // STRIDE, len(alphabet) + 1), -9.0, np.float32)
            said = ctc_steps("36 75", alphabet)
            steps[:, 0] = 0
            steps[: len(said)] = said
            return steps[None], inputs["widths"] // STRIDE

    ocr = Waraqa.__new__(Waraqa)
    ocr.session, ocr.alphabet, ocr.line_height = _Session(), list(alphabet), 64
    ocr.numbers = None
    before = ocr._recognize_lines([line])[0]
    ocr.numbers = NumberReader(threads=1)
    after = ocr._recognize_lines([line])[0]
    assert (before.text, after.text, after.visual) == ("36 75", "36.75", "36.75")
    assert before.confidence == after.confidence


@pytest.mark.parametrize("flags, expected", [([], False), (["--numbers"], True)])
def test_the_flag_reaches_the_line_reader_and_the_book_reader(monkeypatch, tmp_path, flags, expected):
    asked = []

    class _Reader:
        def __init__(self, *_args, numbers=False, **_kwargs):
            asked.append(numbers)

        def read_many(self, inputs, **_kwargs):
            return [""] * len(inputs)

    monkeypatch.setattr(cli, "Waraqa", _Reader)
    (tmp_path / "v1.onnx").touch()
    assert cli.main(["line.png", "--model-dir", str(tmp_path), "--version", "v1", *flags]) == 0

    convert = importlib.import_module("waraqa.book.convert")
    monkeypatch.setattr(convert, "Waraqa", _Reader)
    for name in ("TextLineDetector", "LayoutDetector", "CoupletModel"):
        monkeypatch.setattr(convert, name, lambda *_args, **_kwargs: None)
    convert.load_models_from_paths(convert.ModelPaths("r", "l", "la", "c", numbers=expected))
    assert asked == [expected, expected]
