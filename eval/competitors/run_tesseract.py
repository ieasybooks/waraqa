"""Reproducible, resumable Tesseract 5 (tessdata_best@9ddc24e7) benchmark runner.

Strictly follows eval/competitors.lock.json ("tesseract-5"):
  - Runs native tesseract inside a single persistent ``waraqa-tesseract:5`` Docker container
    (zero per-image container/exec startup overhead) with ``OMP_THREAD_LIMIT=4``.
  - Verifies pinned ``tessdata_best@9ddc24e7`` ``ara.traineddata`` SHA-256 & byte size up front.
  - Mirrors Waraqa's exact two-branch geometry router under ``--mode router``:
    ``is_page(w, h) -> --psm 3`` (route="page"), else ``--psm 6`` (route="line-split").
  - Also supports appendix fixed modes ``--mode psm6`` and ``--mode psm7``
    (marked ``diagnostic_override=true``).
  - Composites transparent PNGs onto white before OCR (matching Waraqa & Nuqta).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(os.environ["WARAQA_EVAL_ROOT"]) / "tools"
WARAQA_REPO = Path(os.environ.get("WARAQA_EVAL_ROOT", "/nonexistent")) / "waraqa"
TESSDATA_DIR = TOOLS_DIR / "tessdata"
for p in (str(WARAQA_REPO), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.run_waraqa import (  # noqa: E402
    atomic_write_json,
    expand_dataset_names,
    iter_jsonl_strict,
    iter_locked_samples,
    load_lock,
    route_image,
    sha256_file,
)
from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _git_info(repo: Path) -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return None, None


class PersistentTesseractWorker:
    """Single long-lived Docker container running native ``tesseract`` via stdin/stdout pipe."""

    def __init__(self, image_name: str, tessdata_dir: Path, threads: int) -> None:
        self.image_name = image_name
        self.tessdata_dir = tessdata_dir
        self.threads = threads
        shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
        self.workdir = Path(tempfile.mkdtemp(prefix="waraqa_tess_", dir=shm_base))
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> PersistentTesseractWorker:
        loop_cmd = (
            'while IFS="$(printf \'\\t\')" read -r psm img out; do '
            'tesseract "$img" "$out" --tessdata-dir /tessdata -l ara --oem 1 --psm "$psm" >/dev/null 2>&1; '
            'printf "RC:%d\\n" "$?"; '
            "done"
        )
        cmd = [
            "docker",
            "run",
            "-i",
            "--rm",
            "-e",
            f"OMP_THREAD_LIMIT={self.threads}",
            "-v",
            f"{self.workdir}:/work",
            "-v",
            f"{self.tessdata_dir}:/tessdata:ro",
            self.image_name,
            "/bin/sh",
            "-c",
            loop_cmd,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        shutil.rmtree(self.workdir, ignore_errors=True)

    def ocr(self, im, psm: int) -> tuple[str, float, str | None]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        in_host = self.workdir / "in.png"
        out_base_host = self.workdir / "out"
        out_txt_host = self.workdir / "out.txt"
        out_txt_host.unlink(missing_ok=True)
        im.save(in_host, format="PNG")

        t0 = time.perf_counter()
        self.proc.stdin.write(f"{psm}\t/work/in.png\t/work/out\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        dt = time.perf_counter() - t0
        if not line or not line.startswith("RC:"):
            err_tail = ""
            if self.proc.poll() is not None and self.proc.stderr is not None:
                err_tail = self.proc.stderr.read()[:300]
            raise RuntimeError(f"tesseract worker pipe broken (line={line!r}, stderr={err_tail!r})")
        rc = int(line.split(":", 1)[1].strip())
        if rc != 0 or not out_txt_host.is_file():
            return "", dt, f"tesseract exited with rc={rc}"
        text = out_txt_host.read_text(encoding="utf-8", errors="replace").strip()
        return text, dt, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["router", "psm6", "psm7"], default="router")
    ap.add_argument("--enlarge-24mp", action="store_true", help="Apply verbatim nuqta.preprocess.prepare(enlarge_pages=True) 2.4 MP page enlargement")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--docker-image", default="waraqa-tesseract:5")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock = json.loads((WARAQA_REPO / "eval" / "competitors.lock.json").read_text(encoding="utf-8"))
    spec = comp_lock["competitors"]["tesseract-5"]
    lock = load_lock(lock_path)
    lock_sha = sha256_file(lock_path)
    datasets = expand_dataset_names(args.sets, lock)

    traineddata = TESSDATA_DIR / "ara.traineddata"
    if not traineddata.is_file():
        raise FileNotFoundError(f"missing pinned traineddata: {traineddata}")
    actual_sha = sha256_file(traineddata)
    actual_size = traineddata.stat().st_size
    expected_sha = spec["tessdata_model"]["sha256"]
    expected_size = int(spec["tessdata_model"]["size_bytes"])
    if actual_sha != expected_sha or actual_size != expected_size:
        raise RuntimeError(
            f"ara.traineddata mismatch: got ({actual_sha}, {actual_size}B) != ({expected_sha}, {expected_size}B)"
        )

    tess_version = subprocess.check_output(
        ["docker", "run", "--rm", args.docker_image, "tesseract", "--version"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    docker_digest = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.docker_image],
        text=True,
    ).strip()
    git_sha, git_dirty = _git_info(WARAQA_REPO)

    args.out.mkdir(parents=True, exist_ok=True)
    is_diag = (args.mode != "router") or bool(args.enlarge_24mp)
    cfg: dict[str, Any] = {
        "provenance_kind": "fresh_run",
        "model_family": "tesseract",
        "competitor_key": "tesseract-5",
        "status": "in_progress",
        "diagnostic_override": is_diag,
        "force_mode": args.mode,
        "enlarge_24mp": bool(args.enlarge_24mp),
        "oem": 1,
        "language": "ara",
        "psm_policy": (
            "is_page(w,h) -> psm 3 (route='page'), else -> psm 6 (route='line-split')"
            if args.mode == "router"
            else f"fixed --psm {args.mode[3:]}"
        ),
        "ara_traineddata_repo": spec["tessdata_model"]["repo"],
        "ara_traineddata_commit": spec["tessdata_model"]["commit_sha"],
        "ara_traineddata_sha256": actual_sha,
        "total_model_bytes": actual_size,
        "tesseract_version": tess_version,
        "docker_image": args.docker_image,
        "docker_image_digest": docker_digest,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "threads": args.threads,
        "cpu_model": _cpu_model(),
        "python_version": platform.python_version(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "lock_sha256": lock_sha,
        "requested_datasets": datasets,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(args.out / "run_config.json", cfg)

    timings: dict[str, Any] = {}
    with PersistentTesseractWorker(args.docker_image, TESSDATA_DIR, args.threads) as worker:
        for ds_name in datasets:
            out_path = args.out / f"{ds_name}.jsonl"
            done_ids: set[str] = set()
            if out_path.is_file():
                for rec in iter_jsonl_strict(out_path):
                    done_ids.add(str(rec["id"]))

            target = int(lock["datasets"][ds_name]["row_count"])
            print(
                f"[tesseract:{args.mode}] [{ds_name}] {len(done_ids)} done, {target - len(done_ids)} to run",
                flush=True,
            )
            t_ds0 = time.perf_counter()
            n_run = 0
            with out_path.open("a", encoding="utf-8") as out_fh:
                for sample in iter_locked_samples(ds_name, lock, verify_digests=True):
                    if sample.id in done_ids:
                        continue
                    try:
                        im = nuqta_prep.load_image(sample.image_bytes)
                        w, h = im.size
                    except Exception as exc:
                        err_msg = f"ImageDecodeError: {exc}"
                        rec = {
                            "id": sample.id,
                            "dataset": ds_name,
                            "dataset_commit_sha": sample.commit_sha,
                            "image_sha256": sample.image_sha256,
                            "git_sha": git_sha,
                            "width": 0,
                            "height": 0,
                            "route": "error",
                            "psm": None,
                            "elapsed_s": 0.0,
                            "hyp": f"<<ERROR: {err_msg}>>",
                            "error": err_msg,
                        }
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        n_run += 1
                        continue

                    if args.mode == "router":
                        route = route_image(w, h, force_mode="router")
                        psm = 3 if route == "page" else 6
                    elif args.mode == "psm6":
                        route = "psm6"
                        psm = 6
                    else:
                        route = "psm7"
                        psm = 7

                    ocr_im = nuqta_prep.prepare(im, enlarge_pages=True) if args.enlarge_24mp else im
                    hyp, dt, err_msg = worker.ocr(ocr_im, psm)
                    if err_msg is not None:
                        hyp = f"<<ERROR: {err_msg}>>"
                    rec = {
                        "id": sample.id,
                        "dataset": ds_name,
                        "dataset_commit_sha": sample.commit_sha,
                        "image_sha256": sample.image_sha256,
                        "git_sha": git_sha,
                        "width": w,
                        "height": h,
                        "prep_width": ocr_im.width,
                        "prep_height": ocr_im.height,
                        "route": route,
                        "psm": psm,
                        "elapsed_s": round(dt, 4),
                        "hyp": hyp,
                        "error": err_msg,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    n_run += 1
                    if n_run % 100 == 0 or (len(done_ids) + n_run) == target:
                        rate = n_run / max(time.perf_counter() - t_ds0, 1e-6)
                        print(
                            f"  [{ds_name}] {len(done_ids) + n_run}/{target} ({rate:.2f} items/s)",
                            flush=True,
                        )

            all_lats = [float(r["elapsed_s"]) for r in iter_jsonl_strict(out_path)]
            all_lats_sorted = sorted(all_lats)
            timings[ds_name] = {
                "items": len(all_lats),
                "total_s": round(sum(all_lats), 3),
                "mean_s": round(statistics.mean(all_lats), 4),
                "median_s": round(statistics.median(all_lats), 4),
                "p90_s": round(all_lats_sorted[int(0.90 * (len(all_lats_sorted) - 1))], 4),
                "p95_s": round(all_lats_sorted[int(0.95 * (len(all_lats_sorted) - 1))], 4),
            }

    cfg["status"] = "complete"
    cfg["finished_utc"] = datetime.now(timezone.utc).isoformat()
    cfg["timings"] = timings
    atomic_write_json(args.out / "run_config.json", cfg)
    atomic_write_json(args.out / "timings.json", timings)
    print(f"[tesseract:{args.mode}] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
