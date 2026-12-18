from __future__ import annotations

import argparse
import json
from pathlib import Path

from .resources import FONT_SHA, checked, fetch


def main():
    parser = argparse.ArgumentParser(description="Generate and evaluate Waraqa table fixtures")
    commands = parser.add_subparsers(dest="action", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("directory", type=Path)
    draw = commands.add_parser("generate")
    draw.add_argument("directory", type=Path)
    draw.add_argument("--font", type=Path, required=True)
    run = commands.add_parser("score")
    run.add_argument("directory", type=Path)
    run.add_argument("--models", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.directory)
        return
    if args.action == "generate":
        from .fixtures import generate

        checked(args.font, FONT_SHA)
        generate(args.directory, args.font)
        return
    from .pipeline import score

    report = score(args.directory, args.models)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
    if report["failures"]:
        raise SystemExit(str(report["failures"]))


if __name__ == "__main__":
    main()
