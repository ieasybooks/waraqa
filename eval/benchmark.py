"""Evaluation harness for Waraqa: line CER/WER, confusion matrix, whole-page error, and layout mAP.

Usage:
    # Line OCR evaluation (strict printed CER, no-tashkeel CER, base CER, top character confusions)
    python eval/benchmark.py lines --model models/v1.onnx --data data/val_lines

    # Whole-page evaluation (reading + reading order edit distance)
    python eval/benchmark.py pages --pred-dir out/ --truth-dir data/page_truth/

    # Layout detection evaluation (per-class precision/recall/AP@0.5 including matn/sharh/marginalia)
    python eval/benchmark.py layout --layout-model runs/layout/layout.onnx \
        --coco data/synth_turath/val/annotations.json --images data/synth_turath/val/images
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image

from waraqa.alphabet import base_text, normalize_label, strip_diacritics
from waraqa.book._paths import _check_regular_read_target
from waraqa.book.geometry import iou
from waraqa.book.layout_detector import LayoutDetector
from waraqa.ocr import Waraqa


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def word_error_distance(pred: str, truth: str) -> tuple[int, int]:
    pw, tw = pred.split(), truth.split()
    n = len(tw)
    row = list(range(n + 1))
    for i, wa in enumerate(pw, 1):
        prev, row[0] = row[0], i
        for j, wb in enumerate(tw, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (wa != wb))
    return row[-1], max(1, n)


def collect_confusions(pred: str, truth: str, counter: Counter[tuple[str, str]]) -> None:
    """Record character substitution / deletion / insertion pairs (truth -> pred) for error analysis."""
    sm = SequenceMatcher(None, truth, pred)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            a, b = truth[i1:i2], pred[j1:j2]
            if len(a) == len(b):
                for ca, cb in zip(a, b):
                    counter[(ca, cb)] += 1
            else:
                counter[(a, b)] += 1
        elif tag == "delete":
            for ca in truth[i1:i2]:
                counter[(ca, "∅")] += 1
        elif tag == "insert":
            for cb in pred[j1:j2]:
                counter[("∅", cb)] += 1


@dataclass
class LineEvalReport:
    n_lines: int
    cer_strict: float
    wer_strict: float
    cer_no_tashkeel: float
    cer_base: float
    exact_match: float
    lines_per_sec: float
    top_confusions: list[tuple[str, str, int]]


def evaluate_line_predictions(preds: list[str], truths: list[str], elapsed_sec: float = 0.0) -> LineEvalReport:
    if not truths:
        raise ValueError("truths must be non-empty")
    if len(preds) != len(truths):
        raise ValueError(f"prediction count ({len(preds)}) does not match truth count ({len(truths)})")
    strict_err = strict_tot = 0
    wer_err = wer_tot = 0
    nodiac_err = nodiac_tot = 0
    base_err = base_tot = 0
    exact = 0
    confusions: Counter[tuple[str, str]] = Counter()

    for p_raw, t_raw in zip(preds, truths):
        p, t = normalize_label(p_raw), normalize_label(t_raw)
        strict_err += edit_distance(p, t)
        strict_tot += len(t)
        we, wt = word_error_distance(p, t)
        wer_err += we
        wer_tot += wt
        p_nd, t_nd = strip_diacritics(p), strip_diacritics(t)
        nodiac_err += edit_distance(p_nd, t_nd)
        nodiac_tot += len(t_nd)
        p_b, t_b = base_text(p), base_text(t)
        base_err += edit_distance(p_b, t_b)
        base_tot += len(t_b)
        if p == t:
            exact += 1
        else:
            collect_confusions(p, t, confusions)

    n = max(1, len(truths))
    return LineEvalReport(
        n_lines=len(truths),
        cer_strict=strict_err / max(1, strict_tot),
        wer_strict=wer_err / max(1, wer_tot),
        cer_no_tashkeel=nodiac_err / max(1, nodiac_tot),
        cer_base=base_err / max(1, base_tot),
        exact_match=exact / n,
        lines_per_sec=len(truths) / elapsed_sec if elapsed_sec > 0 else 0.0,
        top_confusions=[(a, b, c) for (a, b), c in confusions.most_common(15)],
    )


def evaluate_layout_coco(
    detector: LayoutDetector,
    coco_json: Path,
    images_dir: Path,
    iou_threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Compute per-class Precision, Recall, and F1 at ``iou_threshold`` on a COCO layout dataset."""
    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    gt_by_img: dict[int, list[tuple[str, tuple[float, float, float, float]]]] = {im["id"]: [] for im in coco["images"]}
    for ann in coco["annotations"]:
        bx, by, bw, bh = ann["bbox"]
        gt_by_img[ann["image_id"]].append((cat_names[ann["category_id"]], (bx, by, bx + bw, by + bh)))

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()

    for im in coco["images"]:
        img = Image.open(images_dir / im["file_name"]).convert("RGB")
        preds = sorted(detector.detect(img), key=lambda r: -r.score)
        gts = gt_by_img[im["id"]]
        matched = [False] * len(gts)

        for p in preds:
            best_i, best_iou = -1, iou_threshold
            for i, (g_label, g_box) in enumerate(gts):
                if matched[i] or g_label != p.label:
                    continue
                v = iou(p.box, g_box)
                if v >= best_iou:
                    best_iou, best_i = v, i
            if best_i >= 0:
                matched[best_i] = True
                tp[p.label] += 1
            else:
                fp[p.label] += 1
        for i, (g_label, _) in enumerate(gts):
            if not matched[i]:
                fn[g_label] += 1

    all_labels = sorted(set(tp) | set(fp) | set(fn))
    report: dict[str, dict[str, float]] = {}
    for label in all_labels:
        t, f_p, f_n = tp[label], fp[label], fn[label]
        prec = t / max(1, t + f_p)
        rec = t / max(1, t + f_n)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        report[label] = {"precision": prec, "recall": rec, "f1": f1, "support": float(t + f_n)}
    return report


def cmd_lines(args: argparse.Namespace) -> int:
    rows = [r.split("\t", 1) for r in (args.data / "labels.tsv").read_text(encoding="utf-8").splitlines() if r.strip()]
    img_paths = [args.data / name for name, _ in rows]
    truths = [text for _, text in rows]

    ocr = Waraqa(args.model, lines=args.lines_model)
    t0 = time.perf_counter()
    preds = ocr.read_many(img_paths, crop=not args.no_crop, split=False)
    elapsed = time.perf_counter() - t0

    rep = evaluate_line_predictions(preds, truths, elapsed)
    print(f"Lines evaluated : {rep.n_lines} ({rep.lines_per_sec:.1f} lines/sec)")
    print(f"Strict CER      : {100 * rep.cer_strict:.2f}%   (WER: {100 * rep.wer_strict:.2f}%)")
    print(f"No-tashkeel CER : {100 * rep.cer_no_tashkeel:.2f}%")
    print(f"Base-text CER   : {100 * rep.cer_base:.2f}%")
    print(f"Exact-line match: {100 * rep.exact_match:.2f}%")
    if rep.top_confusions:
        print("Top confusions (truth -> pred):")
        for a, b, cnt in rep.top_confusions[:10]:
            print(f"  {a!r} -> {b!r}: {cnt}")
    if args.json_out:
        args.json_out.write_text(json.dumps(rep.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _resolve_prediction_index(pred_dir: Path) -> tuple[dict[str, Path], dict[str, Path], set[str], bool]:
    """Map source stems and page IDs to prediction JSONs via ``manifest.json`` (or page JSON metadata)."""
    by_source: dict[str, Path] = {}
    by_id: dict[str, Path] = {}
    ambiguous: set[str] = set()

    def _register_source(key: str | None, path: Path) -> None:
        if not key:
            return
        if key in ambiguous:
            return
        existing = by_source.get(key)
        if existing is not None and existing != path:
            del by_source[key]
            ambiguous.add(key)
        else:
            by_source[key] = path

    manifest_path = pred_dir / "manifest.json"
    manifest_present = True
    try:
        os.lstat(manifest_path)
    except FileNotFoundError:
        manifest_present = False
    if manifest_present:
        _check_regular_read_target(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        for entry in manifest.get("pages", []):
            rel = entry.get("file") or (f"pages/{entry['id']}.json" if entry.get("id") else None)
            if not rel:
                continue
            pred_path = pred_dir / rel
            page_id = entry.get("id")
            if page_id:
                by_id[page_id] = pred_path
            _register_source(entry.get("source_name"), pred_path)
            if entry.get("source_page") is None and entry.get("source_path"):
                _register_source(Path(entry["source_path"]).stem, pred_path)
        return by_source, by_id, ambiguous, True

    pages_dir = pred_dir / "pages"
    if pages_dir.is_dir():
        for pred_path in sorted(pages_dir.glob("*.json")):
            _check_regular_read_target(pred_path)
            by_id[pred_path.stem] = pred_path
            try:
                data = json.loads(pred_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                _register_source(data.get("source_name"), pred_path)
    return by_source, by_id, ambiguous, False


def cmd_pages(args: argparse.Namespace) -> int:
    """Whole-page letter edit distance (reading + reading order), mirroring Ketab OCR's page error %."""
    truth_files = sorted(args.truth_dir.glob("*.txt"))
    if not truth_files:
        print(f"error: no ground-truth *.txt files found in {args.truth_dir}", file=sys.stderr)
        return 2
    by_source, by_id, ambiguous, has_manifest = _resolve_prediction_index(args.pred_dir)
    stems = [truth_file.stem for truth_file in truth_files]
    source_hits = sum(1 for s in stems if s in by_source or s in ambiguous)
    id_hits = sum(1 for s in stems if s in by_id)
    # Choose one consistent lookup namespace for the whole run; never mix source stems and artifact IDs.
    if source_hits > 0:
        lookup = by_source
        use_source_ns = True
    elif id_hits > 0:
        lookup = by_id
        use_source_ns = False
    else:
        lookup = by_source if by_source else by_id
        use_source_ns = bool(by_source)

    err = tot = 0
    n = 0
    missing: list[str] = []
    ambiguous_hits: list[str] = []
    duplicate_reuse: list[str] = []
    used_preds: dict[tuple[int, int] | Path, str] = {}
    for truth_file in truth_files:
        _check_regular_read_target(truth_file)
        stem = truth_file.stem
        if use_source_ns and stem in ambiguous:
            ambiguous_hits.append(stem)
            continue
        pred_json = lookup.get(stem)
        if pred_json is None and not has_manifest and not by_source:
            pred_json = args.pred_dir / "pages" / f"{stem}.json"
        if pred_json is None or not pred_json.exists():
            missing.append(stem)
            continue
        st = _check_regular_read_target(pred_json)
        pred_key: tuple[int, int] | Path = (st.st_dev, st.st_ino)
        if pred_key in used_preds:
            duplicate_reuse.append(f"{stem} (duplicates {used_preds[pred_key]} -> {pred_json.name})")
            continue
        used_preds[pred_key] = stem
        page = json.loads(pred_json.read_text(encoding="utf-8"))
        order = page["order"]
        lines = page["lines"]
        pred_text = " ".join(
            lines[i]["text"] for i in order if lines[i]["role"] not in ("header", "pagenum", "other", "figure_text")
        )
        truth_text = truth_file.read_text(encoding="utf-8")
        p_norm = " ".join((base_text(pred_text) if args.base_only else normalize_label(pred_text)).split())
        t_norm = " ".join((base_text(truth_text) if args.base_only else normalize_label(truth_text)).split())
        err += edit_distance(p_norm, t_norm)
        tot += len(t_norm)
        n += 1
    print(
        f"Pages scored: {n}/{len(truth_files)} (missing: {len(missing)}) | Page error: {100 * err / max(1, tot):.2f}%"
    )
    if ambiguous_hits:
        sample = ", ".join(ambiguous_hits[:5]) + ("..." if len(ambiguous_hits) > 5 else "")
        print(f"Ambiguous predictions ({len(ambiguous_hits)}): {sample}", file=sys.stderr)
        return 1
    if duplicate_reuse:
        sample = ", ".join(duplicate_reuse[:5]) + ("..." if len(duplicate_reuse) > 5 else "")
        print(f"Duplicate prediction mappings ({len(duplicate_reuse)}): {sample}", file=sys.stderr)
        return 1
    if missing:
        sample = ", ".join(missing[:5]) + ("..." if len(missing) > 5 else "")
        print(f"Missing predictions ({len(missing)}): {sample}", file=sys.stderr)
        if not args.allow_missing:
            return 1
    return 0 if n > 0 else 1


def cmd_layout(args: argparse.Namespace) -> int:
    det = LayoutDetector(args.layout_model, threshold=args.threshold)
    rep = evaluate_layout_coco(det, args.coco, args.images, iou_threshold=args.iou)
    print(f"{'Class':<18} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Support':>8}")
    print("-" * 52)
    for label, m in rep.items():
        p, r, f1, sup = 100 * m["precision"], 100 * m["recall"], 100 * m["f1"], int(m["support"])
        print(f"{label:<18} {p:6.1f}% {r:6.1f}% {f1:6.1f}% {sup:>8}")
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Waraqa benchmark & diagnostic evaluation suite.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("lines", help="evaluate line OCR against labels.tsv")
    p1.add_argument("--model", type=Path, required=True)
    p1.add_argument("--data", type=Path, required=True)
    p1.add_argument("--lines-model", type=Path)
    p1.add_argument("--no-crop", action="store_true")
    p1.add_argument("--json-out", type=Path)
    p1.set_defaults(func=cmd_lines)

    p2 = sub.add_parser("pages", help="evaluate whole-page reading + reading order error")
    p2.add_argument("--pred-dir", type=Path, required=True)
    p2.add_argument("--truth-dir", type=Path, required=True)
    p2.add_argument("--base-only", action="store_true")
    p2.add_argument(
        "--allow-missing",
        action="store_true",
        help="score partial matches instead of failing when prediction JSONs are missing",
    )
    p2.set_defaults(func=cmd_pages)

    p3 = sub.add_parser("layout", help="evaluate layout.onnx on COCO annotations")
    p3.add_argument("--layout-model", type=Path, required=True)
    p3.add_argument("--coco", type=Path, required=True)
    p3.add_argument("--images", type=Path, required=True)
    p3.add_argument("--threshold", type=float, default=0.3)
    p3.add_argument("--iou", type=float, default=0.5)
    p3.add_argument("--json-out", type=Path)
    p3.set_defaults(func=cmd_layout)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
