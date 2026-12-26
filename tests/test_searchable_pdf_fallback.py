"""Regression tests for graceful searchable.pdf fallback on pikepdf.PdfError (#42)."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path

import pikepdf
import pytest

from waraqa.book.page import Line, Page
from waraqa.book.roles import Role

convert_mod = importlib.import_module("waraqa.book.convert")


def _sample_page(name: str = "p0001") -> Page:
    text = "بسم الله الرحمن الرحيم"
    line = Line(box=(100, 100, 500, 140), text=text, visual=text[::-1], role=Role.BODY, start=True)
    return Page(name=name, width=800, height=1000, lines=[line], order=[0], pairs=[], assets=[])


def test_build_outputs_skips_searchable_pdf_on_pikepdf_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _fail_pdf(pages, image_dir, out_pdf, **kwargs):
        Path(out_pdf).write_bytes(b"%PDF-partial")
        raise pikepdf.PdfError("/Pages structure too deeply nested (getAllPages)")

    monkeypatch.setattr(convert_mod, "write_searchable_pdf", _fail_pdf)
    out_dir = tmp_path / "out"

    with caplog.at_level(logging.WARNING, logger="waraqa.book.convert"):
        result = convert_mod.build_outputs([_sample_page()], out_dir, title="اختبار")

    assert result.searchable_pdf is None
    assert not (out_dir / "searchable.pdf").exists()
    for name in ("book.epub", "book.html", "book.md", "book.docx", "book.jsonl", "book.txt", "manifest.json"):
        path = out_dir / name
        assert path.exists() and path.stat().st_size > 0, name
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "searchable.pdf" not in manifest["artifact_digests"]
    assert any("searchable.pdf skipped" in rec.message for rec in caplog.records)


def test_build_outputs_does_not_swallow_non_pdf_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_value(pages, image_dir, out_pdf, **kwargs):
        raise ValueError("source content changed")

    monkeypatch.setattr(convert_mod, "write_searchable_pdf", _fail_value)

    with pytest.raises(ValueError, match="source content changed"):
        convert_mod.build_outputs([_sample_page()], tmp_path / "out", title="اختبار")
