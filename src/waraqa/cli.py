"""Command line interface for Waraqa.

waraqa book.pdf -o out/             whole book -> out/book.epub, book.docx, book.md, book.html, searchable.pdf
waraqa book.pdf --workers 4         parallel multi-core whole-book conversion
waraqa book.pdf --pages 1-20        some pages only
waraqa line1.png line2.png          single text lines -> text
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .book.export import DEFAULT_PAGE_SEPARATOR
from .ocr import DEFAULT_VERSION, Waraqa

LINE_HELP = "images of single text lines are read as lines; PDFs (or --page images) are converted as books"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="waraqa",
        description="Arabic OCR for modern and classical (turath) text lines, pages, and whole books.",
        epilog=LINE_HELP,
    )
    parser.add_argument("inputs", nargs="+", help="PDF files, page images, or line images")
    parser.add_argument("-o", "--out", type=Path, help="output folder for books (default: next to the first input)")
    parser.add_argument("--pages", help="PDF pages to convert, e.g. 1-20,25 (default: all)")
    parser.add_argument("--page", action="store_true", help="treat images as whole pages, not single lines")
    parser.add_argument(
        "--dense-lines", action="store_true", help="books: retry uncertain Arabic text in tightly spaced rows"
    )
    parser.add_argument(
        "--recover-lines", action="store_true", help="books: look for missed Arabic rows in regular gaps"
    )
    parser.add_argument(
        "--deskew-lines", action="store_true", help="books: retry sloping printed Arabic lines on a leveled image"
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        metavar="PIXELS",
        help="limit the longer side for page image analysis only (no effect on PDFs or single lines)",
    )
    parser.add_argument("--title", help="book title in the EPUB/DOCX (default: file name)")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=f"reader model version (e.g. v1, v1-int8; default: {DEFAULT_VERSION})",
    )
    parser.add_argument("--model", type=Path, help="path to a local reader .onnx model")
    parser.add_argument("--layout-model", type=Path, help="path to a local turath layout .onnx model")
    parser.add_argument("--model-dir", type=Path, help="directory containing local models/ and book/ ONNX files")
    parser.add_argument(
        "--workers", type=int, default=1, help="books: parallel worker processes for multi-core CPU conversion"
    )
    parser.add_argument(
        "--page-breaks",
        action="store_true",
        help="books: keep strict physical page boundaries in EPUB, DOCX, Markdown, and HTML",
    )
    parser.add_argument(
        "--page-separator",
        default=DEFAULT_PAGE_SEPARATOR,
        help="books: per-page separator template for book.txt (supports {page} and {printed_page}; empty disables)",
    )
    parser.add_argument("--no-crop", action="store_true", help="lines: do not auto-crop margins")
    parser.add_argument("--no-split", action="store_true", help="lines: read as one line without splitting")
    parser.add_argument("--no-english", action="store_true", help="books: disable secondary English reader")
    parser.add_argument("-V", action="version", version=f"waraqa {__version__}")
    args = parser.parse_args(argv)

    if args.max_image_side is not None and args.max_image_side < 1:
        parser.error("--max-image-side must be positive")
    is_book = args.page or any(Path(p).suffix.lower() == ".pdf" for p in args.inputs)
    if is_book:
        return _book(args)
    ocr = _load_line_reader(args)
    texts = ocr.read_many(args.inputs, crop=not args.no_crop, split=not args.no_split)
    for path, text in zip(args.inputs, texts):
        print(text if len(args.inputs) == 1 else f"{path}\t{text}")
    return 0


def _load_line_reader(args: argparse.Namespace) -> Waraqa:
    if not args.model and not args.model_dir:
        return Waraqa.from_hub(args.version)
    lines_path: Path | None = None
    if args.model_dir:
        for candidate in (args.model_dir / "book" / "lines.onnx", args.model_dir / "lines.onnx"):
            if candidate.exists():
                lines_path = candidate
                break
    if args.model:
        return Waraqa(args.model, lines=lines_path)
    for candidate in (
        args.model_dir / "models" / f"{args.version}.onnx",
        args.model_dir / f"{args.version}.onnx",
    ):
        if candidate.exists():
            return Waraqa(candidate, lines=lines_path)
    raise FileNotFoundError(f"reader model '{args.version}.onnx' not found in {args.model_dir}")


def _book(args: argparse.Namespace) -> int:
    from .book import PageOptions
    from .book.convert import convert, resolve_model_paths
    from .book.source import parse_page_range

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    first = Path(args.inputs[0])
    out = args.out or first.with_suffix("")
    pages = parse_page_range(args.pages) if args.pages is not None else None
    model_paths = resolve_model_paths(
        version=args.version,
        model_dir=args.model_dir,
        reader_path=args.model,
        layout_path=args.layout_model,
        english=not args.no_english,
    )

    def progress(k: int, page) -> None:
        print(f"\rpage {k + 1}: {page.name}", end="", file=sys.stderr, flush=True)

    result = convert(
        args.inputs,
        out,
        pages=pages,
        title=args.title,
        options=PageOptions(
            dense_lines=args.dense_lines,
            max_image_side=args.max_image_side,
            recover_lines=args.recover_lines,
            deskew_lines=args.deskew_lines,
        ),
        model_paths=model_paths,
        workers=max(1, args.workers),
        page_breaks=args.page_breaks,
        page_separator=args.page_separator,
        progress=progress,
    )
    print(file=sys.stderr)
    print(result.epub)
    print(result.docx)
    print(result.markdown)
    print(result.text)
    print(result.jsonl)
    if result.searchable_pdf:
        print(result.searchable_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
