"""Prepare local book samples from pinned scans and original reference data."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from eval.tables.resources import checked

from .metrics import base_text

SIDE = 2200
SOURCES = Path(__file__).with_name("sources.json")


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _source(item, directory, download):
    suffix = ".parquet" if "rows" in item else ".jp2"
    path = directory / (item["id"] + suffix)
    if download and not path.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            target = Path(tmp) / path.name
            with urlopen(item["url"], timeout=120) as response, target.open("wb") as f:
                shutil.copyfileobj(response, f)
            checked(target, item["sha256"])
            target.rename(path)
    checked(path, item["sha256"])
    return path


def _pages(item, path):
    if "rows" not in item:
        with Image.open(path) as image:
            yield (
                item["id"],
                image,
                item,
                {
                    "quality": "excerpt",
                    "band": item["band"],
                    "lines": item["lines"],
                    "transcribed_by": item["transcribed_by"],
                    "human_verified": item["human_verified"],
                    "exclude_numbers": item.get("exclude_numbers", False),
                },
            )
        return

    import pyarrow.parquet as pq

    def clean(s):
        text = html.unescape(re.sub("<[^>]+>", " ", s or ""))
        # These references encode section ornaments as a standalone row of asterisks.
        return " ".join(re.sub(r"(?<!\S)\*(?:\s+\*){2,}(?!\S)", " ", text).split())

    pending = {row["index"]: row for row in item["rows"]}
    if not pending or len(pending) != len(item["rows"]):
        raise ValueError(f"Empty or duplicate row selection in {path}")
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["image", "body", "footnotes"]):
        for i in sorted(pending):
            if offset <= i < offset + len(batch):
                row = batch.slice(i - offset, 1).to_pylist()[0]
                spec = pending.pop(i)
                label = {"quality": spec["quality"]}
                if label["quality"] == "aligned":
                    label["text"] = (clean(row["body"]) + " " + clean(row["footnotes"])).strip()
                    if hashlib.sha256(label["text"].encode()).hexdigest() != spec["text_sha256"]:
                        raise ValueError(f"Unexpected prepared text for {item['id']}-{i}")
                with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                    yield f"{item['id']}-{i}", image, spec, label
        if not pending:
            return
        offset += len(batch)
    raise ValueError(f"Missing source rows in {path}: {pending}")


def prepare(sources: Path, destination: Path, *, download: bool = False) -> None:
    if download:
        sources.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        suite = Path(tmp) / "suite"
        suite.mkdir()
        _extract(sources, suite, download)
        for _ in samples(suite):
            pass
        suite.rename(destination)


def _extract(sources, destination, download):
    cases = []
    for item in json.loads(SOURCES.read_text(encoding="utf-8")):
        path = _source(item, sources, download)
        provenance = {k: item[k] for k in ("work", "edition", "split", "url", "sha256")}
        for name, image, spec, label in _pages(item, path):
            gray = image.convert("L")
            gray.thumbnail((SIDE, SIDE))
            if list(gray.size) != spec["size"] or hashlib.sha256(gray.tobytes()).hexdigest() != spec["pixels"]:
                raise ValueError(f"Unexpected prepared pixels for {name}")
            gray.save(destination / f"{name}.png")
            cases.append(dict(provenance, id=name, **label, size=spec["size"], pixels=spec["pixels"]))
    (destination / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_label(case):
    quality = case["quality"]
    if quality != "excerpt" and "exclude_numbers" in case:
        raise ValueError("Only excerpts support exclude_numbers")
    if quality == "excerpt":
        band = case.get("band")
        if not isinstance(band, list) or len(band) != 4 or any(type(n) is not int for n in band):
            raise ValueError("Expected integer excerpt bounds")
        x, y, right, bottom = band
        w, h = case["size"]
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise ValueError("Excerpt outside the page")
        if type(case.get("exclude_numbers", False)) is not bool:
            raise ValueError("Invalid excerpt number policy")
        lines = case.get("lines")
    elif quality == "aligned":
        lines = [case.get("text")]
    elif quality == "unscored":
        return
    else:
        raise ValueError(f"Unknown reference quality {quality}")

    def valid(text):
        return isinstance(text, str) and base_text(re.sub(r"\d+", " ", text) if case.get("exclude_numbers") else text)

    if not isinstance(lines, list) or not lines or not all(valid(t) for t in lines):
        raise ValueError("Empty or malformed reference")


def samples(directory: Path):
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty list of cases")
    splits = {}
    ids, seen = set(), set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not {"id", "work", "edition", "split", "quality", "size", "pixels"} <= case.keys()
        ):
            raise ValueError("Missing case metadata")
        if not all(isinstance(case[k], str) and case[k].strip() for k in ("id", "work", "edition")):
            raise ValueError("Expected id, work and edition")
        name = case["id"]
        if not re.fullmatch("[A-Za-z0-9_-]+", name) or name in ids:
            raise ValueError(f"Invalid or duplicate id {name}")
        ids.add(name)
        work, split = case["work"], case["split"]
        if split not in ("dev", "check") or splits.setdefault(work, split) != split:
            raise ValueError(f"Invalid or overlapping split for {work}")
        with Image.open(directory / f"{name}.png") as image:
            if image.mode != "L" or image.format != "PNG":
                raise ValueError(f"Expected an 8-bit grayscale PNG for {name}")
            pixels = image.tobytes()
            if list(image.size) != case["size"] or hashlib.sha256(pixels).hexdigest() != case["pixels"]:
                raise ValueError(f"Image mismatch for {name}")
            key = image.size, case["pixels"]
            if key in seen:
                raise ValueError(f"Duplicate page image {name}")
            seen.add(key)
            _check_label(case)
            # PNG transparency can change OCR input without changing a single luminance byte.
            yield case, Image.frombytes("L", image.size, pixels)
