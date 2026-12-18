"""Reproducible, resumable Waraqa evaluation runner against pinned Hugging Face datasets.

Design invariants:
  1. Loads ONLY exact pinned (hf_repo, commit_sha, parquet_files, row_indices) from
     ``eval/datasets.lock.json`` and verifies parquet SHA-256 + streaming content digests.
     Never globs ``*.parquet`` (prevents upstream ``arocrbench_khattparagraph`` ``old`` split leakage).
  2. Single frozen geometry-only router identical to ``nuqta.preprocess.is_page`` (adopted 2026-12-16):
     ``max(w, h) / max(min(w, h), 1) <= 2.0 and min(w, h) >= 450`` -> isolated single-page pipeline;
     otherwise -> ``Waraqa.read(image, crop=True, split=True)`` with pinned ``book/lines.onnx``.
     Zero dataset names are passed to the geometry router; output format (plain text vs Markdown) is
     selected by track recipe (``kitab`` vs ``misraj``), symmetric with ``nuqta-ocr/benchmarks/run.py``.
  3. Strict 1-page isolation: every page item is processed individually via
     ``analyze_page(models, "p0001", img)`` + ``fix_book([page])`` so unrelated benchmark pages
     cannot alter one another via cross-page ``book_rules`` statistics.
  4. Faithful shipped outputs: on ``recipe == "misraj"``, primary ``hyp`` is Waraqa's exact shipped
     ``export.markdown(blocks(chunks), heading_levels(toc), title=None)`` (matching ``convert.py``);
     verbatim ``hyp_render_html``, ``hyp_plain``, ``hyp_noheaders``, and clearly labeled diagnostic
     ``hyp_diag_plain_tables`` are also stored for transparent sensitivity reporting.
  5. Immutable provenance & safe defaults: writes ``run_config.json`` atomically BEFORE inference,
     binds every JSONL row to ``dataset``, ``dataset_commit_sha``, ``image_sha256``, and
     ``model_reader_sha256``, omits non-redistributable references by default, recovers truncated
     final JSONL lines explicitly, and catches per-sample exceptions as structured error rows.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pyarrow.parquet as pq  # noqa: E402
from PIL import Image  # noqa: E402

from waraqa import __version__ as WARAQA_VERSION  # noqa: E402
from waraqa.book import export as book_export  # noqa: E402
from waraqa.book.analyze import Models, analyze_page  # noqa: E402
from waraqa.book.book_rules import fix_book  # noqa: E402
from waraqa.book.couplets import CoupletModel  # noqa: E402
from waraqa.book.english import EnglishReader  # noqa: E402
from waraqa.book.layout_detector import LayoutDetector  # noqa: E402
from waraqa.book.page import Asset, Page  # noqa: E402
from waraqa.book.render import BookRenderer  # noqa: E402
from waraqa.book.tables import TableModel  # noqa: E402
from waraqa.book.text_lines import TextLineDetector  # noqa: E402
from waraqa.book.toc import table_of_contents  # noqa: E402
from waraqa.ocr import Waraqa  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_LOCK_PATH = EVAL_DIR / "datasets.lock.json"

DATASET_GROUPS: dict[str, list[str]] = {
    "kitab_printed": [
        "kitab_arabicocr",
        "kitab_hindawi",
        "kitab_synthesizear",
        "kitab_patsocr",
        "kitab_isippt",
    ],
    "kitab_oos": [
        "kitab_khatt",
        "kitab_khattparagraph",
        "kitab_onlinekhatt",
        "kitab_adab",
        "kitab_muharaf",
        "kitab_historyar",
        "kitab_historicalbooks",
        "kitab_evarest",
    ],
    "mixed": [
        "misraj_dococr",
        "kitab_pdf2md_reviewed",
    ],
    "turath": [
        "al_ghayah_50",
    ],
}
DATASET_GROUPS["kitab"] = DATASET_GROUPS["kitab_printed"] + DATASET_GROUPS["kitab_oos"]
DATASET_GROUPS["external"] = DATASET_GROUPS["kitab"] + DATASET_GROUPS["mixed"]
DATASET_GROUPS["all"] = DATASET_GROUPS["external"] + DATASET_GROUPS["turath"]


@dataclass(frozen=True)
class LockedSample:
    id: str
    image_bytes: bytes
    image_sha256: str
    reference: str
    dataset: str
    commit_sha: str
    recipe: str


@dataclass(frozen=True)
class ResolvedModels:
    paths: dict[str, Path]
    metadata: dict[str, dict[str, Any]]
    total_bytes: int
    resolved_variant: str = "fp16"
    custom_reader: bool = False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> dict[str, Any]:
    return json.loads(lock_path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write strict RFC-8259 JSON (no NaN/Inf) atomically via temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def expand_dataset_names(requested: list[str], lock: dict[str, Any]) -> list[str]:
    datasets = lock["datasets"]
    out: list[str] = []
    seen: set[str] = set()
    for name in requested:
        items = DATASET_GROUPS.get(name, [name])
        for ds in items:
            if ds not in datasets:
                raise ValueError(
                    f"unknown dataset or group {ds!r}; choose from {sorted(DATASET_GROUPS)} or {sorted(datasets)}"
                )
            if ds not in seen:
                seen.add(ds)
                out.append(ds)
    return out


def _resolve_parquet_path(
    repo: str,
    commit_sha: str,
    rel_file: str,
    expected_sha256: str,
    data_dir: Path | None = None,
    dataset_name: str | None = None,
) -> Path:
    if data_dir is not None and dataset_name is not None:
        candidate = data_dir / dataset_name / rel_file
        if candidate.exists():
            actual = sha256_file(candidate)
            if actual != expected_sha256:
                raise RuntimeError(
                    f"parquet SHA-256 mismatch for {candidate}: expected {expected_sha256}, got {actual}"
                )
            return candidate
    from huggingface_hub import hf_hub_download

    downloaded = Path(hf_hub_download(repo, rel_file, repo_type="dataset", revision=commit_sha))
    actual = sha256_file(downloaded)
    if actual != expected_sha256:
        raise RuntimeError(
            f"parquet SHA-256 mismatch for {repo}@{commit_sha}:{rel_file}: expected {expected_sha256}, got {actual}"
        )
    return downloaded


def iter_locked_samples(
    dataset_name: str,
    lock: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
    verify_digests: bool = True,
    limit: int | None = None,
) -> Iterator[LockedSample]:
    """Stream samples of a locked dataset one-by-one (never buffering all dataset images in RAM).

    Verifies exact parquet SHA-256s up front, and verifies exact ``row_count``, ``ids_sha256``,
    ``refs_sha256``, and ``images_sha256`` upon completing a full stream.
    """
    lock = lock or load_lock()
    spec = lock["datasets"][dataset_name]
    repo: str = spec["hf_repo"]
    commit_sha: str = spec["commit_sha"]
    parquet_files: list[str] = spec["parquet_files"]
    parquet_hashes: dict[str, str] = spec["parquet_sha256"]
    text_cols: list[str] = spec["text_cols"]
    row_indices: list[int] | None = spec.get("row_indices")
    row_filter = set(row_indices) if row_indices is not None else None
    recipe: str = spec["recipe"]

    # Resolve & verify ALL parquet file hashes before yielding anything.
    resolved_parquets = [
        (
            rel_file,
            _resolve_parquet_path(
                repo,
                commit_sha,
                rel_file,
                parquet_hashes[rel_file],
                data_dir=data_dir,
                dataset_name=dataset_name,
            ),
        )
        for rel_file in parquet_files
    ]

    ids: list[str] = []
    ref_pairs: list[list[str]] = []
    img_pairs: list[list[str]] = []
    yielded = 0
    global_idx = 0

    for rel_file, p in resolved_parquets:
        pf = pq.ParquetFile(p)
        cols = ["image", *text_cols]
        stem = Path(rel_file).stem
        for batch in pf.iter_batches(batch_size=32, columns=cols):
            img_list = batch.column("image").to_pylist()
            text_lists = [batch.column(c).to_pylist() for c in text_cols]
            for offset in range(len(img_list)):
                img = img_list[offset]
                data = img.get("bytes") if isinstance(img, dict) else img
                if len(text_cols) == 1:
                    ref = text_lists[0][offset]
                else:
                    parts = [(tl[offset] or "").strip() for tl in text_lists]
                    ref = "\n".join(x for x in parts if x) if any(parts) else None
                if data is None or ref is None:
                    continue
                sid = f"{stem}:{global_idx}"
                if row_filter is None or global_idx in row_filter:
                    img_sha = sha256_bytes(data)
                    if verify_digests and limit is None:
                        ids.append(sid)
                        ref_pairs.append([sid, ref])
                        img_pairs.append([sid, img_sha])
                    yield LockedSample(sid, data, img_sha, ref, dataset_name, commit_sha, recipe)
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
                global_idx += 1

    if limit is None:
        if yielded != spec["row_count"]:
            raise RuntimeError(f"{dataset_name}: expected {spec['row_count']} rows, loaded {yielded}")
        if verify_digests:
            ids_sha = sha256_bytes("\n".join(ids).encode("utf-8"))
            refs_sha = sha256_bytes(json.dumps(ref_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            imgs_sha = sha256_bytes(json.dumps(img_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if ids_sha != spec["ids_sha256"]:
                raise RuntimeError(f"{dataset_name}: ids_sha256 mismatch ({ids_sha} != {spec['ids_sha256']})")
            if refs_sha != spec["refs_sha256"]:
                raise RuntimeError(f"{dataset_name}: refs_sha256 mismatch ({refs_sha} != {spec['refs_sha256']})")
            if imgs_sha != spec["images_sha256"]:
                raise RuntimeError(f"{dataset_name}: images_sha256 mismatch ({imgs_sha} != {spec['images_sha256']})")


def load_locked_metadata(
    dataset_name: str,
    lock: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
    include_image_hashes: bool = False,
    out_sizes: dict[str, tuple[int, int]] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load canonical ``({id: ref}, {id: image_sha256})`` from locked parquets, verifying content digests."""
    lock = lock or load_lock()
    spec = lock["datasets"][dataset_name]
    repo: str = spec["hf_repo"]
    commit_sha: str = spec["commit_sha"]
    parquet_files: list[str] = spec["parquet_files"]
    parquet_hashes: dict[str, str] = spec["parquet_sha256"]
    text_cols: list[str] = spec["text_cols"]
    row_indices: list[int] | None = spec.get("row_indices")
    row_filter = set(row_indices) if row_indices is not None else None

    refs: dict[str, str] = {}
    img_hashes: dict[str, str] = {}
    ref_pairs: list[list[str]] = []
    img_pairs: list[list[str]] = []
    global_idx = 0
    for rel_file in parquet_files:
        p = _resolve_parquet_path(
            repo,
            commit_sha,
            rel_file,
            parquet_hashes[rel_file],
            data_dir=data_dir,
            dataset_name=dataset_name,
        )
        pf = pq.ParquetFile(p)
        cols = ["image", *text_cols]
        stem = Path(rel_file).stem
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            img_list = batch.column("image").to_pylist()
            text_lists = [batch.column(c).to_pylist() for c in text_cols]
            for offset in range(len(img_list)):
                img = img_list[offset]
                data = img.get("bytes") if isinstance(img, dict) else img
                if len(text_cols) == 1:
                    ref = text_lists[0][offset]
                else:
                    parts = [(tl[offset] or "").strip() for tl in text_lists]
                    ref = "\n".join(x for x in parts if x) if any(parts) else None
                if data is None or ref is None:
                    continue
                sid = f"{stem}:{global_idx}"
                if row_filter is None or global_idx in row_filter:
                    refs[sid] = ref
                    ref_pairs.append([sid, ref])
                    if include_image_hashes:
                        ih = sha256_bytes(data)
                        img_hashes[sid] = ih
                        img_pairs.append([sid, ih])
                    if out_sizes is not None:
                        with Image.open(io.BytesIO(data)) as im:
                            out_sizes[sid] = im.size
                global_idx += 1

    if len(refs) != spec["row_count"]:
        raise RuntimeError(f"{dataset_name}: expected {spec['row_count']} refs, got {len(refs)}")
    refs_sha = sha256_bytes(json.dumps(ref_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if refs_sha != spec["refs_sha256"]:
        raise RuntimeError(f"{dataset_name}: refs_sha256 mismatch ({refs_sha} != {spec['refs_sha256']})")
    if include_image_hashes:
        imgs_sha = sha256_bytes(json.dumps(img_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if imgs_sha != spec["images_sha256"]:
            raise RuntimeError(f"{dataset_name}: images_sha256 mismatch ({imgs_sha} != {spec['images_sha256']})")
    return refs, img_hashes


def load_locked_references(
    dataset_name: str,
    lock: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
) -> dict[str, str]:
    refs, _ = load_locked_metadata(dataset_name, lock, data_dir=data_dir, include_image_hashes=False)
    return refs


# --------------------------------------------------------------------------- geometry router
def is_page(width: int, height: int) -> bool:
    """Exact geometry predicate from ``nuqta.preprocess.is_page``: aspect <= 2.0 and short side >= 450 px."""
    short = min(width, height)
    long = max(width, height)
    return short >= 450 and (long / max(short, 1)) <= 2.0


def route_image(width: int, height: int, force_mode: str = "router") -> str:
    """Decide Waraqa execution branch purely from image geometry (or explicit diagnostic override)."""
    if force_mode == "router":
        return "page" if is_page(width, height) else "line-split"
    if force_mode in ("page", "line-split", "line-nosplit"):
        return force_mode
    raise ValueError(f"unsupported force_mode: {force_mode!r}")


# --------------------------------------------------------------------------- faithful page serializations
def _table_to_pipe_markdown(asset: Asset) -> str:
    """Diagnostic helper: render detected table asset as Markdown pipe table using shipped ``export.grid``."""
    spans = [[(int(s[0]), int(s[1])) for s in row] for row in asset.spans] if asset.spans else []
    grid_rows = book_export.grid(asset.cells, spans)
    if not grid_rows:
        return ""
    rows: list[list[str]] = []
    for r in grid_rows:
        cells = [" ".join((slot.text if slot.top and slot.left else "").replace("|", " ").split()) for slot in r]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "|" + " --- |" * width,
    ]
    lines.extend("| " + " | ".join(r) + " |" for r in padded[1:])
    return "\n".join(lines)


def render_page_with_pipe_tables(page: Page, *, include_headers: bool = True) -> str:
    """Diagnostic-only serialization: ``Page.plain_text`` reading order with tables formatted as pipe tables."""
    non_empty_tables: list[tuple[int, str]] = []
    swapped_assets: list[Asset] = []
    for idx, asset in enumerate(page.assets):
        if asset.label == "table" and any(c.strip() for row in asset.cells for c in row):
            sentinel = f"\ue000WARAQA_TABLE_{idx}\ue001"
            rendered = _table_to_pipe_markdown(asset)
            non_empty_tables.append((idx, rendered))
            swapped_assets.append(replace(asset, cells=[[sentinel]]))
        else:
            swapped_assets.append(asset)
    if not non_empty_tables:
        return page.plain_text(include_headers=include_headers)
    proxy = replace(page, assets=swapped_assets)
    text = proxy.plain_text(include_headers=include_headers)
    for idx, rendered in non_empty_tables:
        sentinel = f"\ue000WARAQA_TABLE_{idx}\ue001"
        text = text.replace(sentinel, rendered)
    return text


def serialize_page(page: Page, recipe: str) -> dict[str, Any]:
    """Produce faithful shipped Waraqa page serializations plus clearly labeled diagnostic variants.

    - ``recipe == "kitab"`` primary ``hyp``: verbatim ``page.plain_text(include_headers=True)``.
    - ``recipe == "misraj"`` primary ``hyp``: verbatim shipped ``export.markdown`` with exact
      ``table_of_contents`` heading levels (matching ``convert.py:878-901``, ``title=None``, ``page_breaks=False``).
    - Also saves ``hyp_render_html`` (verbatim ``BookRenderer`` HTML), ``hyp_plain``, ``hyp_noheaders``,
      and ``hyp_diag_plain_tables`` (diagnostic only, never primary headline).
    """
    hyp_plain = page.plain_text(include_headers=True)
    hyp_noheaders = page.plain_text(include_headers=False)
    renderer = BookRenderer(page_breaks=False)
    chunks = renderer.render([page])
    toc = table_of_contents(renderer.headings, len(chunks))
    levels = book_export.heading_levels(toc)
    hyp_render_html = "\n".join(chunks)
    hyp_export_md = book_export.markdown(book_export.blocks(chunks), levels, title=None)
    hyp_diag_plain_tables = render_page_with_pipe_tables(page, include_headers=True)
    n_tables = sum(1 for a in page.assets if a.label == "table" and any(c.strip() for row in a.cells for c in row))
    primary = hyp_export_md if recipe == "misraj" else hyp_plain
    return {
        "hyp": primary,
        "hyp_export_md": hyp_export_md,
        "hyp_render_html": hyp_render_html,
        "hyp_plain": hyp_plain,
        "hyp_noheaders": hyp_noheaders,
        "hyp_diag_plain_tables": hyp_diag_plain_tables,
        "n_tables": n_tables,
        "n_lines": len(page.lines),
    }


# --------------------------------------------------------------------------- strict model resolution & loading
def resolve_pinned_models(
    lock: dict[str, Any],
    *,
    variant: str = "fp16",
    model_dir: Path | None = None,
    reader_path: Path | None = None,
    verify_pinned_hashes: bool = True,
) -> ResolvedModels:
    """Resolve and SHA-256-verify all 6 ONNX models with zero silent fallback.

    When ``reader_path`` is supplied (e.g., evaluating a future v2 checkpoint), only the reader
    bypasses the v1 pinned hash check; all 5 auxiliary book models STILL enforce pinned SHA-256s.
    """
    wm = lock["waraqa_models"]
    repo: str = wm["hf_repo"]
    commit_sha: str = wm["commit_sha"]
    pinned: dict[str, dict[str, Any]] = wm["files"]

    if variant not in ("fp16", "int8"):
        raise ValueError(f"unsupported variant {variant!r}; choose 'fp16' or 'int8'")
    reader_key = "models/v1.onnx" if variant == "fp16" else "models/v1-int8.onnx"

    required = {
        "reader": reader_key,
        "lines": "book/lines.onnx",
        "layout": "book/layout.onnx",
        "couplets": "book/couplets.onnx",
        "english": "book/english.onnx",
        "tables": "book/tables.onnx",
    }

    pinned_reader_by_sha = {
        pinned["models/v1.onnx"]["sha256"]: ("fp16", "models/v1.onnx"),
        pinned["models/v1-int8.onnx"]["sha256"]: ("int8", "models/v1-int8.onnx"),
    }
    resolved_variant = variant
    custom_reader = False

    paths: dict[str, Path] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for role, rel in required.items():
        if role == "reader" and reader_path is not None:
            p = Path(reader_path).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"explicit reader model not found: {p}")
            actual_sha = sha256_file(p)
            matched = pinned_reader_by_sha.get(actual_sha)
            if matched is not None:
                matched_var, matched_key = matched
                if matched_var != variant:
                    raise ValueError(
                        f"--reader-path {p} matches pinned {matched_var!r} reader ({actual_sha[:12]}), "
                        f"conflicting with --variant {variant!r}; pass --variant {matched_var}"
                    )
                resolved_variant = matched_var
                custom_reader = False
                pinned_key: str | None = matched_key
            else:
                resolved_variant = "custom"
                custom_reader = True
                pinned_key = None
            paths[role] = p
            metadata[role] = {
                "file": str(p),
                "pinned_key": pinned_key,
                "custom_reader": custom_reader,
                "size_bytes": p.stat().st_size,
                "sha256": actual_sha,
            }
            continue

        if model_dir is not None:
            local = Path(model_dir) / rel
            if not local.is_file():
                raise FileNotFoundError(f"required model {rel!r} missing under --model-dir {model_dir}")
            p = local.resolve()
        else:
            from huggingface_hub import hf_hub_download

            p = Path(hf_hub_download(repo, rel, revision=commit_sha))

        actual_sha = sha256_file(p)
        expected = pinned[rel]["sha256"]
        if verify_pinned_hashes and actual_sha != expected:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual_sha}")
        paths[role] = p
        metadata[role] = {
            "file": rel,
            "hf_repo": repo,
            "commit_sha": commit_sha,
            "size_bytes": p.stat().st_size,
            "sha256": actual_sha,
        }

    total_bytes = sum(m["size_bytes"] for m in metadata.values())
    return ResolvedModels(
        paths=paths,
        metadata=metadata,
        total_bytes=total_bytes,
        resolved_variant=resolved_variant,
        custom_reader=custom_reader,
    )


def load_strict_models(resolved: ResolvedModels, *, threads: int | None = None) -> Models:
    """Instantiate all 6 ONNX models explicitly, reusing ONE shared ``TextLineDetector`` session."""
    lines = TextLineDetector(resolved.paths["lines"], threads=threads)
    reader = Waraqa(resolved.paths["reader"], threads=threads, lines=None)
    reader.finder = lines
    layout = LayoutDetector(resolved.paths["layout"], threads=threads)
    couplets = CoupletModel(resolved.paths["couplets"], threads=threads)
    english = EnglishReader(resolved.paths["english"], threads=threads)
    tables = TableModel(resolved.paths["tables"], threads=threads)
    return Models(
        reader=reader,
        lines=lines,
        layout=layout,
        couplets=couplets,
        english=english,
        tables=tables,
    )


def run_sample(
    models: Models,
    sample: LockedSample,
    *,
    force_mode: str = "router",
    reader_sha256: str = "",
    waraqa_version: str = WARAQA_VERSION,
    git_sha: str = "",
) -> dict[str, Any]:
    """Run one sample with strict 1-page isolation; catch runtime exceptions into structured error rows."""
    t0 = time.perf_counter()
    width = height = 0
    route = "error"
    try:
        with Image.open(io.BytesIO(sample.image_bytes)) as im:
            im.load()
            width, height = im.size
            route = route_image(width, height, force_mode=force_mode)
            if route == "page":
                ap = analyze_page(models, "p0001", im)
                fix_book([ap.page])
                payload: dict[str, Any] = serialize_page(ap.page, sample.recipe)
            elif route == "line-split":
                line_text = models.reader.read(im, crop=True, split=True)
                payload = {
                    "hyp": line_text,
                    "hyp_export_md": line_text,
                    "hyp_render_html": line_text,
                    "hyp_plain": line_text,
                    "hyp_noheaders": line_text,
                    "hyp_diag_plain_tables": line_text,
                }
            elif route == "line-nosplit":
                line_text = models.reader.read(im, crop=True, split=False)
                payload = {
                    "hyp": line_text,
                    "hyp_export_md": line_text,
                    "hyp_render_html": line_text,
                    "hyp_plain": line_text,
                    "hyp_noheaders": line_text,
                    "hyp_diag_plain_tables": line_text,
                }
            else:
                raise ValueError(f"unknown route {route!r}")
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        payload = {"hyp": f"<<ERROR {err_msg}>>", "error": err_msg}

    elapsed_s = time.perf_counter() - t0
    rec: dict[str, Any] = {
        "id": sample.id,
        "dataset": sample.dataset,
        "dataset_commit_sha": sample.commit_sha,
        "image_sha256": sample.image_sha256,
        "model_reader_sha256": reader_sha256,
        "waraqa_version": waraqa_version,
        "ref": sample.reference,
        **payload,
        "route": route,
        "width": width,
        "height": height,
        "elapsed_s": round(elapsed_s, 6),
    }
    if git_sha:
        rec["git_sha"] = git_sha
    return rec


# --------------------------------------------------------------------------- strict JSONL reading & resume recovery
def load_existing_jsonl_for_resume(
    path: Path,
    *,
    dataset_name: str,
    expected_force_mode: str,
    expected_reader_sha256: str,
    expected_omit_ref: bool,
    expected_commit_sha: str | None = None,
    expected_waraqa_version: str | None = None,
    expected_git_sha: str | None = None,
) -> tuple[set[str], int]:
    """Read an existing JSONL strictly on ``\\n``, recovering a single truncated EOF line if needed.

    Validates provenance on every existing row (dataset, commit SHA, reader SHA-256, code version,
    exact geometry route vs force_mode, and ref policy), appends a missing trailing ``\\n`` after a
    valid final row, and fails loudly on mid-file corruption or incompatible rows.
    """
    if not path.exists():
        return set(), 0

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return set(), 0

    # Split strictly on ASCII LF (0x0A) — NEVER str.splitlines(), which splits on U+2028/U+2029 inside strings.
    raw_lines = raw_bytes.split(b"\n")
    had_trailing_nl = raw_bytes.endswith(b"\n")
    if had_trailing_nl:
        raw_lines = raw_lines[:-1]

    done_ids: set[str] = set()
    valid_byte_end = 0
    truncated_tail = 0

    for idx, line_bytes in enumerate(raw_lines):
        is_last = idx == len(raw_lines) - 1
        line_no = idx + 1
        if not line_bytes.strip():
            valid_byte_end += len(line_bytes) + 1
            continue
        try:
            rec = json.loads(line_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if is_last and not had_trailing_nl:
                # Recover a single half-written EOF line left by an interrupted write.
                truncated_tail = 1
                with path.open("r+b") as fh:
                    fh.truncate(valid_byte_end)
                    fh.flush()
                    os.fsync(fh.fileno())
                break
            raise RuntimeError(f"corrupt JSONL line {line_no} in {path}: {exc}") from exc

        sid = str(rec["id"])
        if sid in done_ids:
            raise RuntimeError(f"duplicate id {sid!r} at line {line_no} in {path}")
        if rec.get("dataset") != dataset_name:
            raise RuntimeError(
                f"{path}:{line_no}: dataset provenance mismatch ({rec.get('dataset')!r} != {dataset_name!r})"
            )
        if expected_commit_sha is not None and rec.get("dataset_commit_sha") != expected_commit_sha:
            raise RuntimeError(
                f"{path}:{line_no}: dataset_commit_sha mismatch "
                f"({rec.get('dataset_commit_sha')!r} != {expected_commit_sha!r})"
            )
        if rec.get("model_reader_sha256") != expected_reader_sha256:
            raise RuntimeError(
                f"{path}:{line_no}: reader SHA-256 mismatch "
                f"({rec.get('model_reader_sha256')!r} != {expected_reader_sha256!r})"
            )
        if expected_waraqa_version is not None and rec.get("waraqa_version") != expected_waraqa_version:
            raise RuntimeError(
                f"{path}:{line_no}: waraqa_version mismatch "
                f"({rec.get('waraqa_version')!r} != {expected_waraqa_version!r})"
            )
        if expected_git_sha is not None and rec.get("git_sha") != expected_git_sha:
            raise RuntimeError(f"{path}:{line_no}: git_sha mismatch ({rec.get('git_sha')!r} != {expected_git_sha!r})")
        has_ref = "ref" in rec and rec["ref"] is not None
        if expected_omit_ref and has_ref:
            raise RuntimeError(f"{path}:{line_no}: existing row contains raw 'ref' under omit_ref=True policy")
        if not expected_omit_ref and not has_ref:
            raise RuntimeError(f"{path}:{line_no}: existing row missing 'ref' under --include-ref mode")

        row_route = rec.get("route")
        hyp_s = str(rec.get("hyp") or "")
        is_true_failure = hyp_s.startswith("<<ERROR") or (bool(rec.get("error")) and not hyp_s.strip())
        if is_true_failure:
            if row_route not in ("error", "page", "line-split", "line-nosplit"):
                raise RuntimeError(f"{path}:{line_no}: invalid route {row_route!r} on error row")
        elif expected_force_mode != "router":
            if row_route != expected_force_mode:
                raise RuntimeError(
                    f"{path}:{line_no}: route {row_route!r} incompatible with force_mode={expected_force_mode!r}"
                )
        else:
            w_val = rec.get("width")
            h_val = rec.get("height")
            if not isinstance(w_val, int) or not isinstance(h_val, int) or w_val <= 0 or h_val <= 0:
                raise RuntimeError(
                    f"{path}:{line_no}: non-error router row missing positive width/height ({w_val!r}x{h_val!r})"
                )
            expected_route = route_image(w_val, h_val, force_mode="router")
            if row_route != expected_route:
                raise RuntimeError(
                    f"{path}:{line_no}: route {row_route!r} incompatible with geometry {w_val}x{h_val} "
                    f"(expected {expected_route!r})"
                )

        done_ids.add(sid)
        valid_byte_end += len(line_bytes) + 1

    # If the final line was valid JSON without a trailing LF, append LF + fsync before resuming writes!
    if not had_trailing_nl and not truncated_tail:
        with path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    return done_ids, truncated_tail


def iter_jsonl_strict(path: Path) -> Iterator[dict[str, Any]]:
    """Iterate JSON objects in a JSONL file splitting strictly on ``\\n`` (safe for U+2028/U+2029)."""
    with path.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.rstrip(b"\r\n")
            if not stripped:
                continue
            try:
                yield json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL record: {exc}") from exc


# --------------------------------------------------------------------------- provenance & system info
def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EVAL_DIR.parent, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=EVAL_DIR.parent, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024), 2)


def _configure_threads(threads: int | None) -> None:
    if threads is None:
        return
    import cv2

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    cv2.setNumThreads(threads)


def run_determinism_check(
    lock_path: Path,
    *,
    variant: str = "fp16",
    model_dir: Path | None = None,
    reader_path: Path | None = None,
    data_dir: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Compare 50 items (25 Hindawi pages + 25 PATS lines) across threads=1 vs threads=4 in isolated subprocesses."""
    script = Path(__file__).resolve()
    plan = [("kitab_hindawi", 25), ("kitab_patsocr", 25)]
    expected_total = sum(n for _, n in plan)
    runs: dict[int, dict[str, str]] = {}
    for n_threads in (1, 4):
        cmd = [
            sys.executable,
            str(script),
            "--_determinism-worker",
            "--lock",
            str(lock_path),
            "--threads",
            str(n_threads),
            "--variant",
            variant,
        ]
        if model_dir is not None:
            cmd += ["--model-dir", str(model_dir)]
        if reader_path is not None:
            cmd += ["--reader-path", str(reader_path)]
        if data_dir is not None:
            cmd += ["--data-dir", str(data_dir)]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        parsed = json.loads(proc.stdout)
        if not isinstance(parsed, dict) or len(parsed) != expected_total:
            got_desc = len(parsed) if isinstance(parsed, dict) else "non-dict"
            raise RuntimeError(
                f"determinism worker (threads={n_threads}) returned {got_desc} items (expected {expected_total})"
            )
        err_keys = [k for k, v in parsed.items() if str(v).startswith("<<ERROR")]
        if err_keys:
            raise RuntimeError(
                f"determinism worker (threads={n_threads}) encountered {len(err_keys)} sample errors "
                f"(e.g. {err_keys[0]}: {parsed[err_keys[0]]!r})"
            )
        runs[n_threads] = parsed

    t1, t4 = runs[1], runs[4]
    if set(t1.keys()) != set(t4.keys()):
        raise RuntimeError(
            f"determinism worker ID set mismatch: only_in_1={sorted(set(t1) - set(t4))[:5]}, "
            f"only_in_4={sorted(set(t4) - set(t1))[:5]}"
        )
    all_keys = sorted(t1.keys())
    diffs = [{"id": k, "threads_1": t1[k], "threads_4": t4[k]} for k in all_keys if t1[k] != t4[k]]
    report = {
        "plan": plan,
        "total_items": len(all_keys),
        "identical_items": len(all_keys) - len(diffs),
        "bit_identical": len(diffs) == 0,
        "diffs": diffs[:20],
    }
    if out_path is not None:
        atomic_write_json(out_path, report)
    return report


def _determinism_worker(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    _configure_threads(args.threads)
    resolved = resolve_pinned_models(
        lock,
        variant=args.variant,
        model_dir=args.model_dir,
        reader_path=args.reader_path,
        verify_pinned_hashes=True,
    )
    models = load_strict_models(resolved, threads=args.threads)
    reader_sha = resolved.metadata["reader"]["sha256"]
    out: dict[str, str] = {}
    for ds_name, count in (("kitab_hindawi", 25), ("kitab_patsocr", 25)):
        for sample in iter_locked_samples(ds_name, lock, data_dir=args.data_dir, verify_digests=False, limit=count):
            rec = run_sample(models, sample, force_mode="router", reader_sha256=reader_sha)
            if rec.get("error") or str(rec.get("hyp") or "").startswith("<<ERROR"):
                raise RuntimeError(f"determinism worker failed on {ds_name}/{sample.id}: {rec.get('error')}")
            out[f"{ds_name}/{sample.id}"] = rec["hyp"]
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["external"], help=f"groups {sorted(DATASET_GROUPS)} or dataset names")
    ap.add_argument("--out", type=Path, help="output directory (one <dataset>.jsonl + immutable run_config.json)")
    ap.add_argument("--variant", choices=["fp16", "int8"], default="fp16", help="pinned Waraqa reader variant")
    ap.add_argument("--reader-path", type=Path, help="override reader ONNX path (e.g., future v2 model)")
    ap.add_argument("--model-dir", type=Path, help="local model directory containing models/ and book/")
    ap.add_argument("--data-dir", type=Path, help="optional local mirror <data-dir>/<dataset>/<parquet>")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH, help="path to datasets.lock.json")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime & OpenCV thread count")
    ap.add_argument(
        "--force-mode",
        choices=["router", "page", "line-split", "line-nosplit"],
        default="router",
        help="default 'router' uses frozen nuqta is_page geometry rule; others are appendix diagnostics only",
    )
    ap.add_argument("--limit", type=int, help="optional first N samples per set (smoke testing only)")
    ap.add_argument(
        "--include-ref",
        action="store_true",
        help=(
            "include raw 'ref' in local JSONL for debugging "
            "(default omits refs for safe redistribution; always omitted on CC BY-NC-ND sets)"
        ),
    )
    ap.add_argument(
        "--determinism-check",
        type=Path,
        metavar="OUT_JSON",
        help="run 50-item threads=1 vs threads=4 determinism check and write report JSON",
    )
    ap.add_argument("--_determinism-worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    lock_sha = sha256_file(args.lock)
    if args._determinism_worker:
        _determinism_worker(args, lock)
        return 0

    det_ok = True
    if args.determinism_check is not None:
        rep = run_determinism_check(
            args.lock,
            variant=args.variant,
            model_dir=args.model_dir,
            reader_path=args.reader_path,
            data_dir=args.data_dir,
            out_path=args.determinism_check,
        )
        det_ok = bool(rep["bit_identical"])
        print(f"Determinism check: {rep['identical_items']}/{rep['total_items']} identical (bit_identical={det_ok})")
        if args.out is None:
            return 0 if det_ok else 1

    if args.out is None:
        ap.error("--out is required unless only running --determinism-check")

    import onnxruntime as ort

    _configure_threads(args.threads)
    names = expand_dataset_names(args.sets, lock)
    resolved = resolve_pinned_models(
        lock,
        variant=args.variant,
        model_dir=args.model_dir,
        reader_path=args.reader_path,
        verify_pinned_hashes=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out / "run_config.json"
    existing_jsonls = sorted(args.out.glob("*.jsonl"))
    if existing_jsonls and not cfg_path.exists():
        raise RuntimeError(
            f"refusing to run in {args.out}: found orphaned prediction files "
            f"{[p.name for p in existing_jsonls[:5]]} without run_config.json; use a fresh --out directory"
        )

    git_sha, git_dirty = _git_info()
    omit_ref_default = not bool(args.include_ref)
    reader_sha = resolved.metadata["reader"]["sha256"]
    immutable_keys = {
        "schema_version": 2,
        "provenance_kind": "fresh_run",
        "model_family": "waraqa",
        "variant": resolved.resolved_variant,
        "custom_reader": resolved.custom_reader,
        "force_mode": args.force_mode,
        "threads": args.threads,
        "reader_sha256": reader_sha,
        "models_sha256": {k: v["sha256"] for k, v in resolved.metadata.items()},
        "router": lock["geometry_router"]["name"],
        "lock_sha256": lock_sha,
        "omit_ref": omit_ref_default,
        "primary_misraj_serialization": "export_markdown_v1",
        "primary_kitab_serialization": "plain_text_include_headers_v1",
        "waraqa_version": WARAQA_VERSION,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "onnxruntime_version": ort.__version__,
        "python_version": platform.python_version(),
    }

    existing_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        existing_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mismatches = [
            f"{k}: existing={existing_cfg.get(k)!r} vs new={v!r}"
            for k, v in immutable_keys.items()
            if existing_cfg.get(k) != v
        ]
        if mismatches:
            raise RuntimeError(f"refusing to resume {args.out} with mismatched settings: {'; '.join(mismatches)}")

    models = load_strict_models(resolved, threads=args.threads)
    model_load_rss_mb = _peak_rss_mb()

    run_id = existing_cfg.get("run_id") or str(uuid.uuid4())
    created_at = existing_cfg.get("created_at_utc") or datetime.now(timezone.utc).isoformat()
    per_dataset: dict[str, Any] = dict(existing_cfg.get("per_dataset_stats", {}))

    def _build_cfg(status: str, wall_s: float) -> dict[str, Any]:
        return {
            **immutable_keys,
            "run_id": run_id,
            "created_at_utc": created_at,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "diagnostic_override": args.force_mode != "router" or args.limit is not None,
            "limit": args.limit,
            "platform": platform.platform(),
            "cpu_model": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "models": resolved.metadata,
            "total_model_bytes": resolved.total_bytes,
            "model_load_rss_mb": model_load_rss_mb,
            "peak_rss_mb": _peak_rss_mb(),
            "last_run_wall_s": round(wall_s, 3),
            "per_dataset_stats": per_dataset,
        }

    # Write immutable provenance BEFORE any inference begins!
    atomic_write_json(cfg_path, _build_cfg("in_progress", 0.0))
    t_all = time.perf_counter()

    for ds_name in names:
        spec = lock["datasets"][ds_name]
        # Never write raw refs on CC BY-NC-ND 4.0 datasets (al_ghayah_50) even if --include-ref is set.
        ds_omit_ref = True if ds_name == "al_ghayah_50" else omit_ref_default
        out_jsonl = args.out / f"{ds_name}.jsonl"
        done_ids, recovered_tail = load_existing_jsonl_for_resume(
            out_jsonl,
            dataset_name=ds_name,
            expected_force_mode=args.force_mode,
            expected_reader_sha256=reader_sha,
            expected_omit_ref=ds_omit_ref,
            expected_commit_sha=spec["commit_sha"],
            expected_waraqa_version=WARAQA_VERSION,
            expected_git_sha=git_sha,
        )
        if recovered_tail:
            print(f"[{ds_name}] recovered 1 truncated trailing JSONL line before resuming", flush=True)

        expected_n = min(spec["row_count"], args.limit) if args.limit is not None else spec["row_count"]
        print(
            f"[{ds_name}] {len(done_ids)} done, {max(0, expected_n - len(done_ids))} to run "
            f"(target={expected_n}, mode={args.force_mode}, variant={args.variant}, omit_ref={ds_omit_ref})",
            flush=True,
        )

        existing_rows_by_id = {str(r["id"]): r for r in iter_jsonl_strict(out_jsonl)} if done_ids else {}
        seen_canonical_ids: set[str] = set()
        ds_t0 = time.perf_counter()
        written_this_run = 0
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for sample in iter_locked_samples(
                ds_name, lock, data_dir=args.data_dir, verify_digests=True, limit=args.limit
            ):
                seen_canonical_ids.add(sample.id)
                if sample.id in done_ids:
                    ex = existing_rows_by_id[sample.id]
                    if ex.get("image_sha256") != sample.image_sha256:
                        raise RuntimeError(
                            f"{out_jsonl}: existing row {sample.id!r} image_sha256 mismatch "
                            f"({ex.get('image_sha256')!r} != {sample.image_sha256!r})"
                        )
                    ex_hyp = str(ex.get("hyp") or "")
                    is_true_failure = ex_hyp.startswith("<<ERROR") or (bool(ex.get("error")) and not ex_hyp.strip())
                    if not is_true_failure:
                        with Image.open(io.BytesIO(sample.image_bytes)) as im:
                            actual_w, actual_h = im.size
                        if (ex.get("width"), ex.get("height")) != (actual_w, actual_h):
                            raise RuntimeError(
                                f"{out_jsonl}: existing row {sample.id!r} dimensions "
                                f"({ex.get('width')}x{ex.get('height')}) != canonical ({actual_w}x{actual_h})"
                            )
                        expected_route = route_image(actual_w, actual_h, force_mode=args.force_mode)
                        if ex.get("route") != expected_route:
                            raise RuntimeError(
                                f"{out_jsonl}: existing row {sample.id!r} route {ex.get('route')!r} "
                                f"!= expected {expected_route!r} for {actual_w}x{actual_h}"
                            )
                    continue
                rec = run_sample(
                    models,
                    sample,
                    force_mode=args.force_mode,
                    reader_sha256=reader_sha,
                    waraqa_version=WARAQA_VERSION,
                    git_sha=git_sha,
                )
                if ds_omit_ref:
                    rec.pop("ref", None)
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                fh.flush()
                written_this_run += 1
                if written_this_run % 50 == 0:
                    dt = time.perf_counter() - ds_t0
                    print(
                        f"  [{ds_name}] {len(done_ids) + written_this_run}/{expected_n} "
                        f"({written_this_run / max(dt, 1e-6):.2f} items/s)",
                        flush=True,
                    )

        unknown_ids = sorted(done_ids - seen_canonical_ids)
        if unknown_ids:
            raise RuntimeError(
                f"{out_jsonl}: existing rows contain {len(unknown_ids)} unknown/out-of-scope IDs not in "
                f"requested {ds_name} slice (e.g. {unknown_ids[:5]})"
            )

        ds_wall_s = time.perf_counter() - ds_t0
        all_rows = list(iter_jsonl_strict(out_jsonl))
        latencies = [float(r["elapsed_s"]) for r in all_rows if "elapsed_s" in r]
        lat_sorted = sorted(latencies)
        sum_item_s = sum(latencies)
        p90 = lat_sorted[min(len(lat_sorted) - 1, int(0.9 * len(lat_sorted)))] if lat_sorted else 0.0
        n_err = sum(1 for r in all_rows if str(r.get("hyp") or "").startswith("<<ERROR") or r.get("error"))
        per_dataset[ds_name] = {
            "count": len(all_rows),
            "expected_count": spec["row_count"],
            "complete": len(all_rows) == spec["row_count"],
            "errors": n_err,
            "omit_ref": ds_omit_ref,
            "routed_page": sum(1 for r in all_rows if r.get("route") == "page"),
            "routed_line_split": sum(1 for r in all_rows if r.get("route") == "line-split"),
            "routed_line_nosplit": sum(1 for r in all_rows if r.get("route") == "line-nosplit"),
            "sum_item_s": round(sum_item_s, 3),
            "last_session_wall_s": round(ds_wall_s, 3),
            "mean_ms": round(1000 * statistics.fmean(latencies), 2) if latencies else 0.0,
            "median_ms": round(1000 * statistics.median(latencies), 2) if latencies else 0.0,
            "p90_ms": round(1000 * p90, 2),
            "inference_items_per_sec": round(len(latencies) / sum_item_s, 3) if sum_item_s > 0 else 0.0,
            "inference_pages_per_hour": round(3600 * len(latencies) / sum_item_s, 1) if sum_item_s > 0 else 0.0,
            "dataset_commit_sha": spec["commit_sha"],
            "dataset_refs_sha256": spec["refs_sha256"],
            "dataset_images_sha256": spec["images_sha256"],
        }
        atomic_write_json(cfg_path, _build_cfg("in_progress", time.perf_counter() - t_all))

    all_complete = all(per_dataset.get(ds, {}).get("complete", False) for ds in names)
    final_status = "complete" if (all_complete and args.limit is None) else "partial"
    final_cfg = _build_cfg(final_status, time.perf_counter() - t_all)
    atomic_write_json(cfg_path, final_cfg)
    print(
        f"Saved {cfg_path} (status={final_status}, "
        f"model_rss={model_load_rss_mb} MB, peak_rss={final_cfg['peak_rss_mb']} MB)"
    )
    return 0 if det_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
