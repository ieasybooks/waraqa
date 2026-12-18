"""Compare the same input images, perturbations and model files across page pipeline revisions."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import PIL
import pyclipper
import rapidfuzz
from PIL import Image

import waraqa
from eval.tables.resources import DIGESTS, models_at
from waraqa import book, ocr
from waraqa.book.analyze import analyze_page

from .metrics import measure, summarize
from .samples import digest, samples

PAD = 3
TURN = 0.1
READER_SETTINGS = ("FLATTEN", "UNEVEN", "FAINT")
LINE_OPTIONS = ("dense_lines", "recover_lines", "deskew_lines")


def _revision():
    root = Path(waraqa.__file__).parent
    files = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*.py")}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    folder = Path(__file__).parent
    evaluator = {
        str(path.relative_to(folder.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*folder.glob("*.py"), folder.parent / "tables" / "resources.py"]
    }
    return {"commit": commit, "source_sha256": digest(files), "evaluator_sha256": digest(evaluator)}


def _settings(jitter):
    overrides = {}
    for key in READER_SETTINGS:
        name = f"WARAQA_{key}"
        if name in os.environ and hasattr(ocr, key):
            value = os.environ[name]
            requested = value == "1" if isinstance(getattr(ocr, key), bool) else float(value)
            if requested != getattr(ocr, key):
                raise ValueError(f"Reader settings changed after import: {name}. Start a fresh process.")
            overrides[name] = requested
    return {
        "protocol": "ordered-v2",
        "models": dict(DIGESTS),
        "reader_overrides": overrides,
        "preprocessing": {"mode": "L", "pad": PAD if jitter else 0, "turn": TURN if jitter else 0},
    }


def _views(image, jitter):
    yield "original", image, np.eye(2, 3)
    if jitter:
        w, h = image.size
        padded = cv2.copyMakeBorder(np.asarray(image), PAD, 0, PAD, 0, cv2.BORDER_CONSTANT, value=255)
        yield "pad", Image.fromarray(padded), np.array([[1, 0, -PAD], [0, 1, -PAD]])
        matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), TURN, 1)
        rotated = cv2.warpAffine(np.asarray(image), matrix, image.size, borderValue=255)
        yield "turn", Image.fromarray(rotated), cv2.invertAffineTransform(matrix)


def _project(lines, rotation, size, undo):
    width, height = size
    for line in lines:
        box = line["box"]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if rotation == 90:
            cx, cy = width - cy, cx
        elif rotation == 270:
            cx, cy = cy, height - cx
        # OpenCV addresses pixel centers at integer coordinates. Detection boxes use pixel edges.
        position = (undo @ [cx - 0.5, cy - 0.5, 1] + 0.5).tolist()
        span = box[2] - box[0] if not rotation else box[3] - box[1]
        yield dict(line, center=position, width=span)


def _baseline(report, settings):
    if report is None:
        return {}
    if not isinstance(report, dict) or report.get("settings") != settings:
        raise ValueError("Incompatible benchmark settings or model hashes")
    if not isinstance(report.get("revision"), dict) or not report["revision"].get("source_sha256"):
        raise ValueError("Missing baseline revision")
    if not isinstance(report.get("environment"), dict):
        raise ValueError("Missing baseline environment")
    pages = report.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("Empty baseline")
    records = {}
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("id"), str) or page["id"] in records:
            raise ValueError("Invalid or duplicate baseline record")
        records[page["id"]] = page
    if report.get("report_sha256") != digest({k: v for k, v in report.items() if k != "report_sha256"}):
        raise ValueError("Baseline report checksum mismatch")
    return records


def _metadata(case):
    fields = ("id", "work", "edition", "split", "quality", "size")
    return {**{key: case[key] for key in fields}, "case_sha256": digest(case)}


def _summary(case, rotation, lines, order, size, undo):
    if (
        rotation not in (0, 90, 270)
        or len(set(order)) != len(order)
        or any(type(i) is not int or not 0 <= i < len(lines) for i in order)
    ):
        raise ValueError("Invalid rotation or reading order")
    raw = [{k: line[k] for k in ("box", "text", "role")} for line in lines]
    projected = list(_project(raw, rotation, size, undo))
    return dict(
        lines=projected,
        prediction_sha256=digest([rotation, raw, order]),
        counts=measure(case, projected, order),
        roles=dict(Counter(line["role"] for line in lines)),
    )


def _rescore(case, image, jitter, old):
    if any(old.get(k) != v for k, v in _metadata(case).items()):
        raise ValueError(f"Missing or changed baseline case {case['id']}")
    keys = {"pad", "turn"} if jitter else set()
    if not isinstance(old.get("jitter"), dict) or old["jitter"].keys() != keys:
        raise ValueError(f"Inconsistent baseline views for {case['id']}")
    summaries = {}
    for key, view, undo in _views(image, jitter):
        result = old if key == "original" else old["jitter"][key]
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("lines"), list)
            or not isinstance(result.get("order"), list)
        ):
            raise ValueError(f"Invalid baseline prediction for {case['id']} ({key})")
        if result.get("pixels") != hashlib.sha256(view.tobytes()).hexdigest():
            raise ValueError(f"Baseline pixels differ for {case['id']} ({key})")
        try:
            summary = _summary(case, result["rotation"], result["lines"], result["order"], view.size, undo)
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError(f"Invalid baseline prediction for {case['id']} ({key})") from exc
        if result.get("prediction_sha256") != summary["prediction_sha256"]:
            raise ValueError(f"Inconsistent baseline prediction for {case['id']}")
        summaries[key] = dict(summary, pixels=result["pixels"])
    return summaries


def _run(models, case, image, jitter, old, analyze_kwargs):
    views = {}
    for key, view, undo in _views(image, jitter):
        pixels = hashlib.sha256(view.tobytes()).hexdigest()
        # Prior OCR calls can change process-wide OpenCV settings after preflight.
        if old and pixels != old[key]["pixels"]:
            raise ValueError(f"Baseline pixels differ for {case['id']} ({key})")
        page = analyze_page(models, case["id"], view.copy(), **analyze_kwargs).page
        if (page.width, page.height) != (view.size[::-1] if page.rotation else view.size):
            raise ValueError(f"Unknown prediction frame for {case['id']}")
        lines = [dict(text=line.text, role=str(line.role), box=list(line.box)) for line in page.lines]
        order = list(page.order)
        result = dict(
            pixels=pixels,
            rotation=page.rotation,
            order=order,
            **_summary(case, page.rotation, lines, order, view.size, undo),
        )
        if old:
            prior = old[key]
            result["delta"] = {k: v - prior["counts"][k] for k, v in result["counts"].items()}
            result["prior_roles"] = prior["roles"]
            result["changed"] = result["prediction_sha256"] != prior["prediction_sha256"]
        views[key] = result
    original = views.pop("original")
    return dict(_metadata(case), **original, jitter=views)


def evaluate(directory, model_dir, *, jitter=False, baseline=None, line_options=()):
    # The default call must still work on revisions that predate PageOptions.
    enabled = sorted(set(line_options))
    analyze_kwargs = {}
    if enabled:
        if not set(enabled).issubset(LINE_OPTIONS):
            raise ValueError(f"Unknown line options: {enabled}")
        try:
            analyze_kwargs["options"] = book.PageOptions(**dict.fromkeys(enabled, True))
        except (AttributeError, TypeError) as exc:
            raise ValueError(f"This Waraqa revision does not support the requested line options: {enabled}") from exc
    settings = _settings(jitter)
    previous = _baseline(baseline, settings)
    environment = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        onnxruntime=onnxruntime.__version__,
        pillow=PIL.__version__,
        numpy=np.__version__,
        opencv=cv2.__version__,
        rapidfuzz=rapidfuzz.__version__,
        pyclipper=pyclipper.__version__,
        reader={key: getattr(ocr, key, None) for key in READER_SETTINGS},
    )
    if baseline:
        previous_environment = baseline["environment"]
        if previous_environment.get("reader") != environment["reader"]:
            warnings.warn("Page reader settings differ from the baseline", stacklevel=2)
        if any(previous_environment.get(k) != v for k, v in environment.items() if k != "reader"):
            warnings.warn("Benchmark runtime or architecture differs from the baseline", stacklevel=2)
    inputs = list(samples(directory))
    if previous:
        if set(previous) != {case["id"] for case, _ in inputs}:
            raise ValueError("Different baseline cases")
        for case, image in inputs:
            previous[case["id"]] = _rescore(case, image, jitter, previous[case["id"]])
    revision = _revision()
    if baseline and baseline["revision"].get("evaluator_sha256") != revision["evaluator_sha256"]:
        warnings.warn("Benchmark evaluator differs from the baseline. Both runs use the current scorer.", stacklevel=2)
    models = models_at(model_dir)
    records = [_run(models, case, image, jitter, previous.get(case["id"]), analyze_kwargs) for case, image in inputs]
    report = {
        "settings": settings,
        # These are the interventions being compared. The pixel, model and
        # preprocessing settings above must still match across the two runs.
        "line_options": enabled,
        "baseline_line_options": baseline.get("line_options", []) if baseline else None,
        "revision": revision,
        "baseline_revision": baseline["revision"] if baseline else None,
        "baseline_rescored": bool(previous),
        "baseline_environment": baseline["environment"] if baseline else None,
        "baseline_sha256": baseline["report_sha256"] if baseline else None,
        "environment": environment,
        "groups": summarize(records),
        "pages": records,
    }
    return dict(report, report_sha256=digest(report))
