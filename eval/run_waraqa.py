"""Reproducible, resumable Waraqa evaluation runner against pinned Hugging Face datasets.

Design invariants:
  1. Loads ONLY exact pinned (hf_repo, commit_sha, parquet_files, row_indices) from
     ``eval/datasets.lock.json`` and verifies parquet SHA-256 digests before reading.
     Never globs ``*.parquet`` (prevents upstream ``arocrbench_khattparagraph`` ``old`` split leakage).
  2. Single frozen geometry-only router identical to ``nuqta.preprocess.is_page``:
     ``max(w, h) / max(min(w, h), 1) <= 2.0 and min(w, h) >= 450`` -> isolated single-page pipeline;
     otherwise -> ``Waraqa.read(image, crop=True, split=True)`` with pinned ``book/lines.onnx``.
     Zero dataset names are ever passed to the router.
  3. Strict 1-page isolation: every page item is processed individually via
     ``analyze_page(models, "p0001", img)`` + ``fix_book([page])`` so unrelated benchmark pages
     cannot alter one another via cross-page ``book_rules`` statistics.
  4. Strict ONNX provenance: resolves all models from the pinned ``ieasybooks-org/waraqa`` commit
     (or explicit ``--model-dir`` / ``--reader-path``), verifies SHA-256 digests, and fails loudly
     if any required model (including ``tables.onnx`` and ``english.onnx``) is missing or fails to load.
  5. Transparent serializations: for page-routed items, writes primary ``hyp`` alongside verbatim
     shipped ``hyp_plain``, ``hyp_noheaders``, ``hyp_export_md``, and ``hyp_render_html`` so scorers
     and reviewers can audit every serialization without re-running inference.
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
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from waraqa import __version__ as WARAQA_VERSION
from waraqa.book import export as book_export
from waraqa.book.analyze import Models, analyze_page
from waraqa.book.book_rules import fix_book
from waraqa.book.couplets import CoupletModel
from waraqa.book.english import EnglishReader
from waraqa.book.layout_detector import LayoutDetector
from waraqa.book.page import Asset, Page
from waraqa.book.render import BookRenderer
from waraqa.book.tables import TableModel
from waraqa.book.text_lines import TextLineDetector
from waraqa.ocr import Waraqa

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
    reference: str
    dataset: str
    recipe: str


@dataclass(frozen=True)
class ResolvedModels:
    paths: dict[str, Path]
    metadata: dict[str, dict[str, Any]]
    total_bytes: int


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
) -> Iterator[LockedSample]:
    """Yield every sample of a locked dataset in canonical order, verifying exact parquet and content digests."""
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

    samples: list[LockedSample] = []
    ids: list[str] = []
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
                    samples.append(LockedSample(sid, data, ref, dataset_name, recipe))
                    if verify_digests:
                        ids.append(sid)
                        ref_pairs.append([sid, ref])
                        img_pairs.append([sid, sha256_bytes(data)])
                global_idx += 1

    if len(samples) != spec["row_count"]:
        raise RuntimeError(f"{dataset_name}: expected {spec['row_count']} rows, loaded {len(samples)}")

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

    yield from samples


def load_locked_references(
    dataset_name: str,
    lock: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
) -> dict[str, str]:
    """Load canonical ``{id: ref}`` mapping directly from locked parquets (verifies refs_sha256)."""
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
    ref_pairs: list[list[str]] = []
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
                global_idx += 1

    if len(refs) != spec["row_count"]:
        raise RuntimeError(f"{dataset_name}: expected {spec['row_count']} refs, got {len(refs)}")
    refs_sha = sha256_bytes(json.dumps(ref_pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if refs_sha != spec["refs_sha256"]:
        raise RuntimeError(f"{dataset_name}: refs_sha256 mismatch ({refs_sha} != {spec['refs_sha256']})")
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


# --------------------------------------------------------------------------- transparent page rendering
def _table_to_pipe_markdown(asset: Asset) -> str:
    """Render a detected Waraqa table asset as standard Markdown pipe table using shipped ``export.grid``."""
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
    """Exact reading order of ``Page.plain_text(include_headers=...)`` with detected tables as pipe tables.

    Uses shallow-copied sentinel cells around ``Page.plain_text()`` so 100% of Waraqa's column,
    spread, and anchor table-ordering logic runs verbatim with zero duplicated layout code.
    """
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
    """Produce primary ``hyp`` plus all verbatim shipped Waraqa page serializations for full auditability."""
    hyp_plain = page.plain_text(include_headers=True)
    hyp_noheaders = page.plain_text(include_headers=False)
    hyp_plain_tables = render_page_with_pipe_tables(page, include_headers=True)
    chunks = BookRenderer(page_breaks=False).render([page])
    hyp_render_html = "\n".join(chunks)
    hyp_export_md = book_export.markdown(book_export.blocks(chunks), title=None).strip()
    n_tables = sum(1 for a in page.assets if a.label == "table" and any(c.strip() for row in a.cells for c in row))
    primary = hyp_plain_tables if recipe == "misraj" else hyp_plain
    return {
        "hyp": primary,
        "hyp_plain": hyp_plain,
        "hyp_noheaders": hyp_noheaders,
        "hyp_plain_tables": hyp_plain_tables,
        "hyp_export_md": hyp_export_md,
        "hyp_render_html": hyp_render_html,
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
    """Resolve and SHA-256-verify all ONNX models with zero silent fallback."""
    wm = lock["waraqa_models"]
    repo: str = wm["hf_repo"]
    commit_sha: str = wm["commit_sha"]
    pinned: dict[str, dict[str, Any]] = wm["files"]

    reader_key = "models/v1.onnx" if variant == "fp16" else "models/v1-int8.onnx"
    if variant not in ("fp16", "int8"):
        raise ValueError(f"unsupported variant {variant!r}; choose 'fp16' or 'int8'")

    required = {
        "reader": reader_key,
        "lines": "book/lines.onnx",
        "layout": "book/layout.onnx",
        "couplets": "book/couplets.onnx",
        "english": "book/english.onnx",
        "tables": "book/tables.onnx",
    }

    paths: dict[str, Path] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for role, rel in required.items():
        if role == "reader" and reader_path is not None:
            p = Path(reader_path).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"explicit reader model not found: {p}")
            actual_sha = sha256_file(p)
            paths[role] = p
            metadata[role] = {
                "file": str(p),
                "pinned_key": None,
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
    return ResolvedModels(paths=paths, metadata=metadata, total_bytes=total_bytes)


def load_strict_models(resolved: ResolvedModels, *, threads: int | None = None) -> Models:
    """Instantiate all 6 ONNX models explicitly (no ``_optional`` silent fallback for ``tables.onnx``)."""
    # Attach pinned book/lines.onnx to reader so reader.read(..., split=True) matches Waraqa.from_hub().
    reader = Waraqa(resolved.paths["reader"], threads=threads, lines=resolved.paths["lines"])
    lines = TextLineDetector(resolved.paths["lines"], threads=threads)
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


def run_sample(models: Models, sample: LockedSample, *, force_mode: str = "router") -> dict[str, Any]:
    """Run one sample through Waraqa with strict 1-page isolation and return a complete JSONL record."""
    t0 = time.perf_counter()
    with Image.open(io.BytesIO(sample.image_bytes)) as im:
        im.load()
        width, height = im.size
        route = route_image(width, height, force_mode=force_mode)
        if route == "page":
            ap = analyze_page(models, "p0001", im)
            fix_book([ap.page])
            payload = serialize_page(ap.page, sample.recipe)
        elif route == "line-split":
            hyp = models.reader.read(im, crop=True, split=True)
            payload = {"hyp": hyp}
        elif route == "line-nosplit":
            hyp = models.reader.read(im, crop=True, split=False)
            payload = {"hyp": hyp}
        else:
            raise ValueError(f"unknown route {route!r}")
    elapsed_s = time.perf_counter() - t0
    return {
        "id": sample.id,
        "ref": sample.reference,
        **payload,
        "route": route,
        "width": width,
        "height": height,
        "elapsed_s": round(elapsed_s, 6),
    }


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
    # Linux reports KiB; macOS reports bytes.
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
    lock: dict[str, Any],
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
    runs: dict[int, dict[str, str]] = {}
    for n_threads in (1, 4):
        cmd = [
            sys.executable,
            str(script),
            "--_determinism-worker",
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
        runs[n_threads] = json.loads(proc.stdout)

    t1, t4 = runs[1], runs[4]
    diffs = [{"id": k, "threads_1": t1[k], "threads_4": t4[k]} for k in sorted(t1) if t1[k] != t4.get(k)]
    report = {
        "plan": plan,
        "total_items": len(t1),
        "identical_items": len(t1) - len(diffs),
        "bit_identical": len(diffs) == 0,
        "diffs": diffs[:20],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _determinism_worker(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    _configure_threads(args.threads)
    resolved = resolve_pinned_models(
        lock,
        variant=args.variant,
        model_dir=args.model_dir,
        reader_path=args.reader_path,
        verify_pinned_hashes=args.reader_path is None,
    )
    models = load_strict_models(resolved, threads=args.threads)
    out: dict[str, str] = {}
    for ds_name, count in (("kitab_hindawi", 25), ("kitab_patsocr", 25)):
        for i, sample in enumerate(iter_locked_samples(ds_name, lock, data_dir=args.data_dir, verify_digests=False)):
            if i >= count:
                break
            rec = run_sample(models, sample, force_mode="router")
            out[f"{ds_name}/{sample.id}"] = rec["hyp"]
    print(json.dumps(out, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["external"], help=f"groups {sorted(DATASET_GROUPS)} or dataset names")
    ap.add_argument("--out", type=Path, help="output directory (one <dataset>.jsonl + run_config.json)")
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
        "--omit-ref",
        action="store_true",
        help="omit raw reference strings from JSONL (for CC BY-NC-ND / public archive exports)",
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
    if args._determinism_worker:
        _determinism_worker(args, lock)
        return 0

    if args.determinism_check is not None:
        rep = run_determinism_check(
            lock,
            variant=args.variant,
            model_dir=args.model_dir,
            reader_path=args.reader_path,
            data_dir=args.data_dir,
            out_path=args.determinism_check,
        )
        print(
            f"Determinism check: {rep['identical_items']}/{rep['total_items']} identical "
            f"(bit_identical={rep['bit_identical']})"
        )
        if args.out is None:
            return 0 if rep["bit_identical"] else 1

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
        verify_pinned_hashes=args.reader_path is None,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    git_sha, git_dirty = _git_info()
    cfg_path = args.out / "run_config.json"
    immutable_keys = {
        "variant": args.variant,
        "force_mode": args.force_mode,
        "threads": args.threads,
        "reader_sha256": resolved.metadata["reader"]["sha256"],
        "models_sha256": {k: v["sha256"] for k, v in resolved.metadata.items()},
        "router": lock["geometry_router"]["name"],
        "omit_ref": bool(args.omit_ref),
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
    per_dataset: dict[str, Any] = dict(existing_cfg.get("per_dataset_stats", {}))
    t_all = time.perf_counter()

    for ds_name in names:
        spec = lock["datasets"][ds_name]
        out_jsonl = args.out / f"{ds_name}.jsonl"
        done_ids: set[str] = set()
        if out_jsonl.exists():
            for line_no, line in enumerate(out_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
                if line.strip():
                    sid = json.loads(line)["id"]
                    if sid in done_ids:
                        raise RuntimeError(f"duplicate id {sid!r} at line {line_no} in {out_jsonl}")
                    done_ids.add(sid)

        samples = list(iter_locked_samples(ds_name, lock, data_dir=args.data_dir, verify_digests=True))
        if args.limit is not None:
            samples = samples[: args.limit]
        todo = [s for s in samples if s.id not in done_ids]
        print(
            f"[{ds_name}] {len(done_ids)} done, {len(todo)} to run "
            f"(total={len(samples)}, mode={args.force_mode}, variant={args.variant})",
            flush=True,
        )

        ds_t0 = time.perf_counter()
        omit_ref = bool(args.omit_ref)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for idx, sample in enumerate(todo, start=1):
                rec = run_sample(models, sample, force_mode=args.force_mode)
                if omit_ref:
                    rec.pop("ref", None)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if idx % 50 == 0 or idx == len(todo):
                    dt = time.perf_counter() - ds_t0
                    print(
                        f"  [{ds_name}] {len(done_ids) + idx}/{len(samples)} ({idx / max(dt, 1e-6):.2f} items/s)",
                        flush=True,
                    )

        # Compute full per-dataset timing & routing stats across the complete JSONL file.
        all_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        latencies = [float(r["elapsed_s"]) for r in all_rows if "elapsed_s" in r]
        lat_sorted = sorted(latencies)
        total_s = sum(latencies)
        p90 = lat_sorted[min(len(lat_sorted) - 1, int(0.9 * len(lat_sorted)))] if lat_sorted else 0.0
        per_dataset[ds_name] = {
            "count": len(all_rows),
            "expected_count": spec["row_count"],
            "complete": len(all_rows) == spec["row_count"],
            "routed_page": sum(1 for r in all_rows if r.get("route") == "page"),
            "routed_line_split": sum(1 for r in all_rows if r.get("route") == "line-split"),
            "routed_line_nosplit": sum(1 for r in all_rows if r.get("route") == "line-nosplit"),
            "sum_item_s": round(total_s, 3),
            "mean_ms": round(1000 * statistics.fmean(latencies), 2) if latencies else 0.0,
            "median_ms": round(1000 * statistics.median(latencies), 2) if latencies else 0.0,
            "p90_ms": round(1000 * p90, 2),
            "items_per_sec": round(len(latencies) / total_s, 3) if total_s > 0 else 0.0,
            "pages_per_hour": round(3600 * len(latencies) / total_s, 1) if total_s > 0 else 0.0,
            "dataset_commit_sha": spec["commit_sha"],
            "dataset_refs_sha256": spec["refs_sha256"],
        }

    cfg = {
        **immutable_keys,
        "diagnostic_override": args.force_mode != "router",
        "waraqa_version": WARAQA_VERSION,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "onnxruntime_version": ort.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "models": resolved.metadata,
        "total_model_bytes": resolved.total_bytes,
        "peak_rss_mb": _peak_rss_mb(),
        "last_run_wall_s": round(time.perf_counter() - t_all, 3),
        "per_dataset_stats": per_dataset,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {cfg_path} (peak_rss={cfg['peak_rss_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
