"""Run one page at a time so the replay sees exactly the production inputs."""

from __future__ import annotations

import json
import platform
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from waraqa.book import analyze
from waraqa.book.source import iter_pages
from waraqa.book.tables import grid_table

from . import CASES
from .gates import gates
from .grids import serialized, starts, structure, visible
from .metrics import match, placement, recognition, reference
from .resources import DIGESTS, FONT_SHA, REVISION, checked, models_at


def analyze_case(models, pdf, case):
    page = next(iter_pages(pdf))
    if not page.source or abs(page.source.scale - case["scale"]) > 0.0001:
        raise ValueError("Rendering scale changed")
    raw = []
    predict = models.tables.cells

    def capture(gray, box):
        result = predict(gray, box)
        raw.append(deepcopy(result))
        return result

    calls = []

    def record(cells, boxes, texts, **context):
        calls.append((deepcopy(cells), list(boxes), list(texts), context.copy()))
        return grid_table(cells, boxes, texts, **context)

    with (
        patch.object(models.tables, "cells", capture),
        patch.object(analyze, "grid_table", record),
    ):
        result = analyze.analyze_page(models, case["name"], page.image, page.source)
    return result.page, raw, calls


def values(grid):
    return [dict(row=r, col=c, span=[h, w], text=s) for (r, c, h, w), s in grid.items()]


def _prediction(cells):
    """SLANet+ indices start at the left, exported starts at the right."""
    width = max((c.col_end for c in cells), default=0)
    grid = {(c.row, width - c.col_end, c.rowspan, c.colspan): "" for c in cells}
    if len(cells) != len(grid):
        raise ValueError("Duplicate predicted cell")
    return visible(grid)


def _page_counts(truth, lines, tables, raw):
    counters = Counter(pages=1, tables=len(tables), one_table=int(len(tables) == 1), references=len(lines))
    for key in (
        "missing",
        "duplicate",
        "split",
        "merged",
        "unmatched",
        "ambiguous",
        "matched",
        "false_dash",
        "false_decimal",
        "excluded_pages",
    ):
        counters[key] = 0
    for mode in ("geometry", "image"):
        counters[mode + "_printed"] = counters[mode + "_excluded"] = len(lines)
        counters[mode + "_eligible"] = counters[mode + "_fallback_pages"] = 0
    predicted = _prediction(raw[0]) if len(raw) == 1 else {}
    counters.update({"raw_" + k: v for k, v in structure(truth, predicted).items()})
    return counters


def score_page(case, page, raw, calls):
    logical, lines = reference(case)
    truth = visible(logical)
    tables = [a for a in page.assets if a.label == "table"]
    grids = [starts(a.cells, a.spans) for a in tables]
    actual = grids[0] if len(grids) == 1 else {}
    counters = _page_counts(truth, lines, tables, raw)
    counters.update(structure(truth, visible(actual)))
    details = dict(
        name=case["name"],
        split=case["split"],
        metrics=counters,
        expected=values(truth),
        actual=values(actual),
        raw_predictions=[[asdict(c) for c in grid] for grid in raw],
        placements=[
            dict(cells=[asdict(c) for c in grid], table_box=ctx.get("table_box"), boxes=bs, texts=ts)
            for grid, bs, ts, ctx in calls
        ],
    )
    for kind, exported in serialized(page).items():
        counters[f"{kind}_matches_pipeline"] = int(exported == grids)
        counters[f"{kind}_matches_truth"] = int(len(exported) == 1 and visible(exported[0]) == truth)
        counters[f"{kind}_structure_matches_truth"] = int(
            len(exported) == 1 and visible(exported[0]).keys() == truth.keys()
        )
        if exported != grids:
            details[kind] = [values(g) for g in exported]
    if len(tables) != 1 or len(calls) != 1 or len(raw) != 1 or page.rotation:
        details["excluded"] = (
            f"Tables={len(tables)}, predictions={len(raw)}, placement calls={len(calls)}, orientation={page.rotation}"
        )
        counters.update(recognition(lines, {}, [])[0])
        counters["excluded_pages"] = 1
        return details
    cells, boxes, texts, _ = calls[0]
    counters["detections"] = len(boxes)
    details["grid_source"] = "model" if cells == raw[0] else "reconciled"
    matched, issues = match(case, lines, boxes)
    details["detection_issues"] = issues
    counters.update(d["kind"] for d in issues)
    counters["matched"] = len(matched)
    rec, details["recognition_errors"] = recognition(lines, matched, texts)
    counters.update(rec)
    tokens = [f"b{i}" if t.strip() else "" for i, t in enumerate(texts)]
    details["tokens"] = tokens
    details["matched"] = matched
    order = {y: r for r, y in enumerate(sorted({r for r, c, h, w in logical}))}
    positions = {k: (order[r], c, t, b) for k, (r, c, t, b) in lines.items()}
    _replay(details, positions, raw[0], calls[0], tokens, actual)
    return details


def _replay(details, lines, raw, call, tokens, actual):
    cells, boxes, texts, context = call
    counters = details["metrics"]
    variants = [("geometry", raw, {}), ("image", cells, context)]
    if cells != raw:
        variants.append(("corrected_geometry", cells, {}))
    for name, grid, kwargs in variants:
        counters[name + "_printed"] = len(lines)
        replay = grid_table(grid, boxes, tokens, **kwargs)
        if replay is None:
            counters[name + "_fallback_pages"] += 1
            counters[name + "_excluded"] = len(lines)
            if name == "image":
                details["grid_source"] = "fallback"
            details[name] = {"excluded": "No model grid or no nonblank OCR"}
            continue
        placed = starts(replay.rows, replay.spans)
        if name == "geometry":
            details["raw_replay"] = values(placed)
        stats, failures = placement(lines, details["matched"], tokens, visible(placed))
        for k, v in stats.items():
            counters[f"{name}_{k}"] = v
        details[name] = failures
        if name == "image":
            reads = dict(zip(tokens, texts))
            reconstructed = {key: " ".join(reads[t] for t in val.split()).strip() for key, val in placed.items()}
            counters["replay_matches_pipeline"] = int(reconstructed == actual)


def grid_status(page):
    m = page["metrics"]
    if m["excluded_pages"] or page.get("grid_source") == "fallback":
        return "excluded"
    if m["raw_exact_grids"]:
        return "legacy_exact" if m["exact_grids"] else "regressed"
    return "newly_exact" if m["exact_grids"] else "mismatched"


def _revision():
    root = Path(analyze.__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def score(directory: Path, models: Path):
    truth = json.loads((directory / "truth.json").read_text("utf-8"))
    if truth["schema"] != 1 or truth["source"] != "synthetic" or truth["font_sha256"] != FONT_SHA:
        raise ValueError("Expected version 1 synthetic cases rendered in pinned Amiri 1.002")

    if [c["name"] for c in truth["cases"]] != list(CASES):
        raise ValueError("Missing, reordered or duplicated case")
    engine = models_at(models)
    by_source = defaultdict(Counter)
    by_status = defaultdict(Counter)
    pages = []
    totals = Counter()
    failures = {}
    for case in truth["cases"]:
        pdf = checked(directory / (case["name"] + ".pdf"), case["pdf_sha256"])
        try:
            page = score_page(case, *analyze_case(engine, pdf, case))
        except (ValueError, KeyError, IndexError) as error:
            # Keep the remaining denominators and upload a failing report even
            # when malformed spans or duplicated IDs prevent a page replay.
            expected, lines = reference(case)
            counters = _page_counts(visible(expected), lines, [], [])
            counters.update(structure(visible(expected), {}))
            counters.update(recognition(lines, {}, [])[0])
            counters["excluded_pages"] = 1
            page = dict(
                name=case["name"], split=case["split"], metrics=counters, error=f"{type(error).__name__}: {error}"
            )
        page["grid_status"] = grid_status(page)
        by_status[page["grid_status"]].update(page["metrics"])
        pages.append(page)
        totals.update(page["metrics"])
        by_source[page.get("grid_source", "excluded")].update(page["metrics"])
        if errors := gates(page):
            failures[case["name"]] = errors
    deps = [
        "onnxruntime",
        "opencv-python-headless",
        "numpy",
        "pypdfium2",
        "pillow",
        "pyclipper",
    ]
    return dict(
        schema=1,
        manifest_sha256=sha256((directory / "truth.json").read_bytes()).hexdigest(),
        source=truth["source"],
        model_revision=REVISION,
        model_sha256=DIGESTS,
        source_commit=_revision(),
        generator_versions=truth["generator_versions"],
        python=platform.python_version(),
        platform=platform.platform(),
        by_grid_source=by_source,
        by_grid_status=by_status,
        font_version=truth["font_version"],
        render_scale=truth["cases"][0]["scale"],
        font_sha256=FONT_SHA,
        versions={k: version(k) for k in deps},
        totals=totals,
        pages=pages,
        failures=failures,
    )
