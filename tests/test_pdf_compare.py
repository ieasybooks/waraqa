"""A reader can preserve every digit but still reverse the list."""

import pytest

from eval.pdf.compare import compare, main

LIST = "٤٧٨٣ ، ٥٦٣٩ ، ٥٩٧٩ ، ٦٣٦٥"


@pytest.mark.parametrize(
    "reference, copied, found, ordered, extra",
    [
        (LIST, " ، ".join(reversed(LIST.split(" ، "))), 4, 1, 0),
        ("١ ٢ ١ ٣", "١ ١ ٢ ٣", 4, 3, 0),
        ("١ ٢ ٣", "١ ٣", 2, 2, 0),
        ("٨٥ ١", "٥٨ ١", 1, 1, 1),
        ("١ ٢", "١ ١ ٢", 2, 2, 1),
    ],
)
def test_numbers_keep_order_and_multiplicity(reference, copied, found, ordered, extra):
    counts = compare([reference], [reference], [copied])
    assert counts["numbers", "after"] == found
    assert counts["ordered numbers", "after"] == ordered
    assert counts["extra numbers", "after"] == extra
    assert counts["exact number order", "lost"] == 1


def test_numbers_cannot_move_between_pages():
    reference = ["١ ٢", "٣", "بَابٌ"]
    counts = compare(reference, reference, ["١", "٢ ٣", "٤"])
    assert counts["ordered numbers", "after"] == 2
    assert counts["extra numbers", "after"] == 2
    assert counts["exact number order", "total"] == 2
    assert counts["exact number order", "after"] == 0
    with pytest.raises(ValueError):
        compare(reference, reference, ["١ ٢ ٣"])


def test_copy_without_page_breaks_distinguishes_shifted_marks_from_missing_words(tmp_path, capsys):
    expected, before, after = (tmp_path / name for name in ["ocr.txt", "before.txt", "after.txt"])
    expected.write_text(f"قَالَ عَبْدُ\n{LIST}", encoding="utf8")
    before.write_text("قاَل عبَدْ ٦٣٦٥ ، ٥٩٧٩ ، ٥٦٣٩ ، ٤٧٨٣", encoding="utf-8-sig")
    after.write_text(f"قَالَ عَبْدُ {LIST}", encoding="utf8")
    main(["--copied", str(expected), str(before), str(after)])
    result = capsys.readouterr().out
    assert "marked words 0 -> 2 / 2" in result
    assert "words without marks 9 -> 9 / 9" in result
    assert "ordered numbers 1 -> 4 / 4" in result
