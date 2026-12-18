import argparse
import json
from pathlib import Path

from .benchmark import LINE_OPTIONS, evaluate
from .samples import prepare


def main():
    parser = argparse.ArgumentParser(description="Evaluate printed editions with pinned Waraqa models")
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("directory", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("sources", type=Path)
    prep.add_argument("directory", type=Path)
    prep.add_argument("--download", action="store_true", help="Fetch missing source files from the pinned catalog")
    score = commands.add_parser("score")
    score.add_argument("directory", type=Path)
    score.add_argument("--models", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--against", type=Path)
    for option in LINE_OPTIONS:
        flag = "--" + option.replace("_", "-")
        score.add_argument(flag, action="store_true", help=f"Enable Waraqa's {flag} on the current run")
    score.add_argument("--jitter", action="store_true", help="Also measure sensitivity to padding and a small rotation")
    args = parser.parse_args()
    if args.action == "fetch":
        from eval.tables.resources import fetch_models

        fetch_models(args.directory)
        return
    if args.action == "prepare":
        prepare(args.sources, args.directory, download=args.download)
        return
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if not args.out.parent.is_dir():
        parser.error(f"Missing output directory: {args.out.parent}")
    baseline = None
    if args.against:
        baseline = json.loads(args.against.read_text(encoding="utf-8"))
        if not isinstance(baseline, dict):
            parser.error("Expected a baseline report")
    enabled = [name for name in LINE_OPTIONS if getattr(args, name)]
    report = evaluate(args.directory, args.models, jitter=args.jitter, baseline=baseline, line_options=enabled)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    if baseline:
        print("Baseline OCR source", report["baseline_revision"]["source_sha256"])
        print("Baseline line options", report["baseline_line_options"])
    print("Current OCR source", report["revision"]["source_sha256"])
    print("Current line options", report["line_options"])
    for group in report["groups"]:
        print(json.dumps(group, ensure_ascii=False))
    for record in report["pages"]:
        for name, view in {"original": record, **record["jitter"]}.items():
            if view.get("changed"):
                print(record["id"], name, view["delta"])


if __name__ == "__main__":
    main()
