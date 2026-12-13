"""PDF or page images -> EPUB, Word (.docx), Markdown, HTML, searchable PDF and per-page JSON."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from ..ocr import AUX_HUB_REPO, DEFAULT_VERSION, HUB_REPO, Waraqa, hub_config
from .analyze import Models, analyze_page
from .book_rules import fix_book
from .couplets import CoupletModel
from .english import EnglishReader
from .epub import write_epub
from .export import DEFAULT_PAGE_SEPARATOR, write_docx, write_jsonl, write_markdown, write_text
from .layout_detector import LayoutDetector
from .page import Page
from .render import CSS, BookRenderer
from .searchable_pdf import write_searchable_pdf
from .source import iter_pages
from .tables import TableModel
from .text_lines import TextLineDetector
from .toc import table_of_contents

log = logging.getLogger(__name__)
BOOK_MODELS = {
    "lines": "book/lines.onnx",
    "layout": "book/layout.onnx",
    "couplets": "book/couplets.onnx",
    "english": "book/english.onnx",
    "tables": "book/tables.onnx",
}


@dataclass
class Result:
    epub: Path
    html: Path
    searchable_pdf: Path | None
    pages: list[Page]
    markdown: Path | None = None
    docx: Path | None = None
    jsonl: Path | None = None
    text: Path | None = None
    manifest: Path | None = None


@dataclass(frozen=True)
class ModelPaths:
    reader: str
    lines: str
    layout: str
    couplets: str
    english: str | None = None
    tables: str | None = None


def resolve_model_paths(
    version: str = DEFAULT_VERSION,
    repo_id: str = HUB_REPO,
    aux_repo_id: str = AUX_HUB_REPO,
    model_dir: str | Path | None = None,
    reader_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    english: bool = True,
) -> ModelPaths:
    """Resolve local or Hugging Face Hub ONNX paths (auxiliary book models may fall back to ``aux_repo_id``)."""

    def resolve(name: str, preferred_repo: str = repo_id, *, allow_aux_fallback: bool = False) -> str:
        if model_dir is not None:
            local = Path(model_dir) / name
            if local.exists():
                return str(local)
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(preferred_repo, name)
        except Exception:
            if allow_aux_fallback and preferred_repo != aux_repo_id:
                return hf_hub_download(aux_repo_id, name)
            raise

    if model_dir is None:
        hub_config(repo_id)

    reader_file = (
        str(reader_path) if reader_path else resolve(f"models/{version}.onnx", repo_id, allow_aux_fallback=False)
    )
    layout_file = str(layout_path) if layout_path else resolve(BOOK_MODELS["layout"], repo_id, allow_aux_fallback=True)
    lines_file = resolve(BOOK_MODELS["lines"], repo_id, allow_aux_fallback=True)
    couplets_file = resolve(BOOK_MODELS["couplets"], repo_id, allow_aux_fallback=True)
    english_file = resolve(BOOK_MODELS["english"], repo_id, allow_aux_fallback=True) if english else None
    tables_file = _optional(lambda: resolve(BOOK_MODELS["tables"], repo_id, allow_aux_fallback=True))
    return ModelPaths(
        reader=reader_file,
        lines=lines_file,
        layout=layout_file,
        couplets=couplets_file,
        english=english_file,
        tables=tables_file,
    )


def load_models_from_paths(paths: ModelPaths, threads: int | None = None) -> Models:
    """Instantiate ONNX Runtime sessions from already-resolved model file paths."""
    return Models(
        reader=Waraqa(paths.reader, threads=threads),
        lines=TextLineDetector(paths.lines, threads=threads),
        layout=LayoutDetector(paths.layout, threads=threads),
        couplets=CoupletModel(paths.couplets, threads=threads),
        english=EnglishReader(paths.english, threads=threads) if paths.english else None,
        tables=_optional(lambda: TableModel(paths.tables, threads=threads)) if paths.tables else None,
    )


def load_models(
    version: str = DEFAULT_VERSION,
    repo_id: str = HUB_REPO,
    aux_repo_id: str = AUX_HUB_REPO,
    model_dir: str | Path | None = None,
    reader_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    english: bool = True,
    threads: int | None = None,
) -> Models:
    """Load ONNX models from ``model_dir`` / explicit overrides, falling back to Hugging Face Hub."""
    paths = resolve_model_paths(
        version=version,
        repo_id=repo_id,
        aux_repo_id=aux_repo_id,
        model_dir=model_dir,
        reader_path=reader_path,
        layout_path=layout_path,
        english=english,
    )
    return load_models_from_paths(paths, threads=threads)


def _optional(load: Callable):
    try:
        return load()
    except Exception as e:
        log.info("table model not loaded (%s): tables from text positions", e)
        return None


_WORKER_MODELS: Models | None = None


def _worker_init(paths: ModelPaths) -> None:
    global _WORKER_MODELS
    import cv2

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    _WORKER_MODELS = load_models_from_paths(paths, threads=1)


def _page_id(idx: int, total: int) -> str:
    """Globally unique, ASCII-safe, lexicographically sortable page ID."""
    width = max(4, len(str(max(1, total))))
    return f"p{idx + 1:0{width}d}"


def _worker_run_chunk(args: tuple[str, list[int] | None, str, list[int], int]) -> list[tuple[int, dict]]:
    path_str, page_nums, out_str, indices, total = args
    assert _WORKER_MODELS is not None
    out = Path(out_str)
    results: list[tuple[int, dict]] = []
    for idx, item in zip(indices, iter_pages(path_str, page_nums)):
        page_id = _page_id(idx, total)
        result = analyze_page(_WORKER_MODELS, page_id, item.image, item.source)
        result.page.source_name = item.name
        result.page.source_path = item.source_path or (item.source.pdf if item.source else None)
        for name, crop in result.crops.items():
            crop.save(out / "assets" / name)
        data = result.page.to_dict()
        (out / "pages" / f"{page_id}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        if item.source is not None and item.source.scan:
            item.image.save(out / "pages" / f"{page_id}.jpg", quality=80)
        results.append((idx, data))
    return results


def _plan_chunks(paths: Sequence[Path], pages: Sequence[int] | None, chunk_size: int = 4):
    """Build lightweight (path, page_nums, global_indices) tasks without pre-rendering images."""
    import pypdfium2 as pdfium

    if pages is not None and len(pages) == 0:
        raise ValueError("page selection must not be empty")
    tasks: list[tuple[str, list[int] | None, list[int]]] = []
    cursor = 0
    for path in paths:
        if path.suffix.lower() == ".pdf":
            pdf = pdfium.PdfDocument(path)
            try:
                nums = list(range(1, len(pdf) + 1)) if pages is None else list(pages)
            finally:
                pdf.close()
            for start in range(0, len(nums), chunk_size):
                sub = nums[start : start + chunk_size]
                idxs = list(range(cursor, cursor + len(sub)))
                cursor += len(sub)
                tasks.append((str(path), sub, idxs))
        else:
            tasks.append((str(path), None, [cursor]))
            cursor += 1
    return tasks, cursor


def convert(
    inputs: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    pages: Sequence[int] | None = None,
    title: str | None = None,
    models: Models | None = None,
    model_paths: ModelPaths | None = None,
    workers: int = 1,
    page_breaks: bool = False,
    page_separator: str = DEFAULT_PAGE_SEPARATOR,
    progress: Callable[[int, Page], None] | None = None,
) -> Result:
    paths = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    out = Path(out_dir)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)

    tasks, total = _plan_chunks(paths, pages)
    if workers > 1 and models is None:
        resolved = model_paths or resolve_model_paths()
        ordered: list[Page | None] = [None] * total
        completed = 0
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init, initargs=(resolved,)
        ) as pool:
            futs = [pool.submit(_worker_run_chunk, (p, nums, str(out), idxs, total)) for p, nums, idxs in tasks]
            for fut in concurrent.futures.as_completed(futs):
                for idx, page_dict in fut.result():
                    page_obj = Page.from_dict(page_dict)
                    ordered[idx] = page_obj
                    if progress:
                        progress(completed, page_obj)
                    completed += 1
        analyzed = [p for p in ordered if p is not None]
        return build_outputs(
            analyzed, out, title or paths[0].stem, page_breaks=page_breaks, page_separator=page_separator
        )

    models = models or (load_models_from_paths(model_paths) if model_paths else load_models())
    analyzed = []
    for k, item in enumerate(_page_images(paths, pages)):
        page_id = _page_id(k, total)
        result = analyze_page(models, page_id, item.image, item.source)
        result.page.source_name = item.name
        result.page.source_path = item.source_path or (item.source.pdf if item.source else None)
        for name, crop in result.crops.items():
            crop.save(out / "assets" / name)
        (out / "pages" / f"{page_id}.json").write_text(
            json.dumps(result.page.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        if item.source is not None and item.source.scan:
            item.image.save(out / "pages" / f"{page_id}.jpg", quality=80)
        analyzed.append(result.page)
        if progress:
            progress(k, result.page)
    return build_outputs(analyzed, out, title or paths[0].stem, page_breaks=page_breaks, page_separator=page_separator)


def build_outputs(
    pages: list[Page],
    out: str | Path,
    title: str,
    *,
    page_breaks: bool = False,
    page_separator: str = DEFAULT_PAGE_SEPARATOR,
) -> Result:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages_dir = out / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    fix_book(pages)
    for p in pages:
        (pages_dir / f"{p.name}.json").write_text(json.dumps(p.to_dict(), ensure_ascii=False), encoding="utf-8")
    page_numbers = [p.page_number if p.page_number is not None else idx for idx, p in enumerate(pages, start=1)]
    renderer = BookRenderer(page_breaks=page_breaks)
    chunks = renderer.render(pages)
    toc = table_of_contents(renderer.headings, len(chunks))
    used = {a.file for p in pages for a in p.assets}
    assets = {name: (out / "assets" / name).read_bytes() for name in sorted(used) if (out / "assets" / name).exists()}
    write_epub(out / "book.epub", title, chunks, toc, assets)
    html = (
        f'<html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>{escape(title)}</title>'
        f"<style>{CSS}</style></head><body>"
    )
    if page_breaks:
        body_html = "".join(
            f'<div class="page-marker" data-page="{pnum}">صفحة {pnum}</div>\n{chunk}'
            for pnum, chunk in zip(page_numbers, chunks)
        )
    else:
        body_html = "<hr/>".join(chunks)
    (out / "book.html").write_text(html + body_html + "</body></html>", encoding="utf-8")
    write_markdown(out / "book.md", chunks, toc, title, page_breaks=page_breaks, page_numbers=page_numbers)
    write_docx(out / "book.docx", chunks, toc, title, out, page_breaks=page_breaks, page_numbers=page_numbers)
    write_jsonl(out / "book.jsonl", pages)
    write_text(out / "book.txt", pages, page_separator=page_separator)
    manifest_path = out / "manifest.json"
    manifest = {
        "pages": [
            {
                "id": p.name,
                "file": f"pages/{p.name}.json",
                "source_name": p.source_name,
                "source_path": p.source_path,
                "source_page": p.page_number,
            }
            for p in pages
        ]
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pdf_path = out / "searchable.pdf"
    written = write_searchable_pdf(pages, out / "pages", pdf_path)
    log.info("%s: %d pages, %d headings, %d searchable PDF pages", out, len(pages), len(renderer.headings), written)
    return Result(
        out / "book.epub",
        out / "book.html",
        pdf_path if written else None,
        pages,
        out / "book.md",
        out / "book.docx",
        out / "book.jsonl",
        out / "book.txt",
        manifest_path,
    )


def load_pages(out_dir: str | Path) -> list[Page]:
    return [
        Page.from_dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(Path(out_dir).glob("pages/*.json"))
    ]


def _page_images(paths: Iterable[Path], pages: Sequence[int] | None):
    for path in paths:
        yield from iter_pages(path, pages if path.suffix.lower() == ".pdf" else None)
