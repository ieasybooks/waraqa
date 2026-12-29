"""Regression tests for CLI stream encoding on non-UTF-8 code pages."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def _run_cli_script(script: str, io_encoding: str) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = io_encoding
    return subprocess.run([sys.executable, "-c", script], env=env, capture_output=True)


@pytest.mark.parametrize(
    ("io_encoding", "expected_text"),
    [
        ("cp1252", "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ ١٤٤٥"),
        ("cp1256", "بسم الله ١٢٣"),
    ],
)
def test_line_mode_outputs_utf8_under_legacy_code_page(io_encoding: str, expected_text: str):
    script = f"""
from unittest.mock import patch
from waraqa import cli

class FakeReader:
    def read_many(self, inputs, crop=True, split=True):
        return [{expected_text!r} for _ in inputs]

with patch.object(cli, "_load_line_reader", return_value=FakeReader()):
    raise SystemExit(cli.main(["line.png"]))
"""
    proc = _run_cli_script(script, io_encoding)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert proc.stdout.decode("utf-8").strip() == expected_text


def test_book_mode_outputs_utf8_paths_and_progress_under_cp1252():
    script = r"""
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from waraqa import cli

book_convert = importlib.import_module("waraqa.book.convert")

out = Path("ناتج") / "كتاب"
fake_result = SimpleNamespace(
    epub=out / "book.epub",
    docx=out / "book.docx",
    markdown=out / "book.md",
    text=out / "book.txt",
    jsonl=out / "book.jsonl",
    searchable_pdf=out / "searchable.pdf",
)

def fake_convert(inputs, out_dir, **kwargs):
    progress = kwargs.get("progress")
    if progress is not None:
        progress(0, SimpleNamespace(name="صفحة.png"))
    return fake_result

with (
    patch.object(book_convert, "resolve_model_paths", return_value=None),
    patch.object(book_convert, "convert", side_effect=fake_convert),
):
    raise SystemExit(cli.main(["book.pdf", "-o", str(out)]))
"""
    proc = _run_cli_script(script, "cp1252")
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    stdout = proc.stdout.decode("utf-8")
    stderr = proc.stderr.decode("utf-8")
    assert "ناتج" in stdout and "كتاب" in stdout
    assert "صفحة.png" in stderr
