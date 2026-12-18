"""Run with python -m eval.marks."""

import argparse
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import cv2
import freetype
import numpy as np
import onnxruntime
import PIL
import pyclipper
import rapidfuzz
import uharfbuzz as hb

import waraqa
from eval.tables import resources
from waraqa import ocr

from .benchmark import cases, totals

FONTS = {
    "Amiri-Regular.ttf": (resources.FONT_URL, resources.FONT_SHA),
    "Amiri-Bold.ttf": (
        resources.FONT_URL.replace("Amiri-Regular.ttf", "Amiri-Bold.ttf"),
        "cfccb794268e7d573d857e6d6a67f89cf8a053e8ffd85dfa0c8ec1bb36fc4827",
    ),
    "NotoNaskhArabic-Regular.ttf": (
        "https://raw.githubusercontent.com/notofonts/noto-fonts/ffebf8c1ee449e544955a7e813c54f9b73848eac/"
        "hinted/ttf/NotoNaskhArabic/NotoNaskhArabic-Regular.ttf",
        "2f4b88e6ee50fa82c617e2d1d4ba18281cb1c6cd71c3af3ec64970c23995db4b",
    ),
}


def fetch(directory):
    resources.fetch(directory)
    for name, (url, digest) in FONTS.items():
        if name == "Amiri-Regular.ttf":
            continue
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")
        (directory / name).write_bytes(data)


def source_hash(directory):
    digest = sha256()
    for path in sorted(directory.rglob("*.py")):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run(directory, thresholds, crops, names):
    cv2.setNumThreads(1)
    fonts = [Path(resources.checked(directory / name, FONTS[name][1])) for name in names]
    models = resources.models_at(directory)
    if any(getattr(models, key, None) is None for key in resources.DIGESTS):
        raise RuntimeError("All six pinned models are required")
    if crops is not None:
        crops.mkdir()
    environment = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        onnxruntime=onnxruntime.__version__,
        opencv=cv2.__version__,
        pyclipper=pyclipper.__version__,
        pillow=PIL.__version__,
        rapidfuzz=rapidfuzz.__version__,
        uharfbuzz=hb.__version__,
        harfbuzz=hb.version_string(),
        freetype_py=version("freetype-py"),
        freetype=freetype.version(),
        reader={name: getattr(ocr, name) for name in ("FLATTEN", "UNEVEN", "FAINT")},
    )
    inputs = dict(
        models=resources.DIGESTS,
        fonts={name: FONTS[name][1] for name in names},
        source=source_hash(Path(waraqa.__file__).parent),
        evaluator=source_hash(Path(__file__).parent),
        resources=sha256(Path(resources.__file__).read_bytes()).hexdigest(),
    )
    records = []
    for record in cases(models, fonts, thresholds, crops):
        records.append(record)
        print(record["case"], record["settings"]["box_threshold"], record["vocalized"]["rows"]["counts"], flush=True)
    return dict(environment=environment, inputs=inputs, records=records, groups=totals(records))


def main():
    parser = argparse.ArgumentParser(description="Measure Arabic row coverage and detached mark detections")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").add_argument("directory", type=Path)
    score = commands.add_parser("score")
    score.add_argument("directory", type=Path)
    score.add_argument("--font", choices=FONTS, help="Run only one of the three pinned fonts")
    score.add_argument("--thresholds", type=float, nargs="+", default=[0.60, 0.70])
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--crops", type=Path, help="New directory for inspecting mark and annotation readings")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.directory)
        return
    if len(set(args.thresholds)) != len(args.thresholds) or not all(0 < t <= 1 for t in args.thresholds):
        parser.error("Use distinct box thresholds in (0, 1]")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("Choose a new output file in an existing directory")
    if args.crops and (
        args.crops.exists() or not args.crops.parent.is_dir() or args.crops.resolve() == args.out.resolve()
    ):
        parser.error("Choose a separate new crop directory in an existing directory")
    report = run(args.directory, args.thresholds, args.crops, [args.font] if args.font else FONTS)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for group in report["groups"]:
        print(json.dumps(group))


if __name__ == "__main__":
    main()
