"""Reproducible, resumable Tahweel v0.2.0 (Google Drive OCR) cloud benchmark runner.

Strictly follows eval/competitors.lock.json ("tahweel"):
  - Uses pinned official release binary ``tahweel 0.2.0`` (``ieasybooks/tahweel-rs@v0.2.0``,
    commit ``abb2d4f00ded5ec323718b1e195508c4877ef2a6``) and verifies its exact SHA-256 up front.
  - Loads samples strictly via canonical ``eval.run_waraqa.iter_locked_samples`` (verifying
    parquet SHA-256 and full-stream ``ids_sha256`` / ``refs_sha256`` / ``images_sha256``).
  - Uses ``--recognizer drive-oauth`` (pre-authorized auth fallback in competitors.lock.json
    hitting the identical Google Drive OCR API; logged in run_config.json) with
    ``-l ar -f txt --output-mode flat --drive-concurrency 8 --drive-attempts 5 --quiet``.
  - Never logs OAuth tokens or credential contents.
  - Quota-exhaustion guard: aborts cleanly (``status="aborted_quota"``) if an entire chunk
    fails or >50% of a chunk fails (preventing quota outages from being mis-scored as OCR errors).
"""

from __future__ import annotations

import argparse
import io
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

from PIL import Image

WARAQA_REPO = Path(__file__).resolve().parents[2]
if str(WARAQA_REPO) not in sys.path:
    sys.path.insert(0, str(WARAQA_REPO))

from eval.run_waraqa import (  # noqa: E402
    atomic_write_json,
    expand_dataset_names,
    iter_jsonl_strict,
    iter_locked_samples,
    load_lock,
    sha256_bytes,
    sha256_file,
)

DEFAULT_TAHWEEL_BIN = WARAQA_REPO / "runs/eval_v1/tools_tahweel_v020/tahweel"
PINNED_TAHWEEL_BIN_SHA256 = "0c4c3da275c9be620aa80c25b870e8f5f7cd3576d4aa0fb7c60002f3de3e7add"


def _git_info(repo: Path) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
    return sha, dirty


def _canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _save_for_tahweel(raw_bytes: bytes, dest_stem: Path) -> tuple[Path, int, int]:
    """Decode image cleanly, composite transparency onto white, and write PNG/JPEG accepted by tahweel."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        w, h = im.size
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if not has_alpha and im.format in ("PNG", "JPEG"):
            ext = ".jpg" if im.format == "JPEG" else ".png"
            out = dest_stem.with_suffix(ext)
            out.write_bytes(raw_bytes)
            return out, w, h
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        out = dest_stem.with_suffix(".png")
        rgb.save(out, format="PNG")
        return out, w, h


def _recover_done_ids(
    path: Path,
    *,
    dataset_name: str,
    expected_commit_sha: str,
    expected_bindings: dict[str, Any],
) -> tuple[set[str], int]:
    if not path.exists():
        return set(), 0
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return set(), 0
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
                truncated_tail = 1
                with path.open("r+b") as fh:
                    fh.truncate(valid_byte_end)
                    fh.flush()
                    os.fsync(fh.fileno())
                break
            raise RuntimeError(f"corrupt JSONL line {line_no} in {path}: {exc}") from exc
        sid = str(rec["id"])
        if sid in done_ids:
            raise RuntimeError(f"{path}:{line_no}: duplicate id {sid!r}")
        if rec.get("dataset") != dataset_name or rec.get("dataset_commit_sha") != expected_commit_sha:
            raise RuntimeError(f"{path}:{line_no}: dataset provenance mismatch")
        for k, v in expected_bindings.items():
            if rec.get(k) != v:
                raise RuntimeError(f"{path}:{line_no}: binding mismatch for {k!r}: {rec.get(k)!r} != {v!r}")
        done_ids.add(sid)
        valid_byte_end += len(line_bytes) + 1
    if not had_trailing_nl and not truncated_tail:
        with path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
    return done_ids, truncated_tail


def _validate_or_init_cfg(cfg_path: Path, new_cfg: dict[str, Any], immutable_keys: tuple[str, ...]) -> dict[str, Any]:
    if not cfg_path.is_file():
        return new_cfg
    old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    clashes = [f"{k}: {old_cfg.get(k)!r} != {new_cfg.get(k)!r}" for k in immutable_keys if old_cfg.get(k) != new_cfg.get(k)]
    if clashes:
        raise RuntimeError(f"refusing incompatible resume in {cfg_path.parent}: " + "; ".join(clashes))
    merged = dict(old_cfg)
    merged["status"] = "in_progress"
    merged["requested_datasets"] = sorted(
        set(old_cfg.get("requested_datasets") or []) | set(new_cfg.get("requested_datasets") or [])
    )
    merged["sessions"] = list(old_cfg.get("sessions") or [])
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recognizer", choices=["drive-oauth", "drive-service-account"], default="drive-oauth")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=40)
    ap.add_argument("--tahweel-bin", type=Path, default=DEFAULT_TAHWEEL_BIN)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not args.tahweel_bin.is_file():
        raise FileNotFoundError(f"missing tahweel binary: {args.tahweel_bin}")
    bin_sha = sha256_file(args.tahweel_bin)
    if bin_sha != PINNED_TAHWEEL_BIN_SHA256:
        raise RuntimeError(f"tahweel binary SHA-256 mismatch: {bin_sha} != {PINNED_TAHWEEL_BIN_SHA256}")
    tahweel_ver = subprocess.check_output([str(args.tahweel_bin), "--version"], text=True).strip()

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock_path = WARAQA_REPO / "eval" / "competitors.lock.json"
    lock = load_lock(lock_path)
    comp_lock = json.loads(comp_lock_path.read_text(encoding="utf-8"))
    comp = comp_lock["competitors"]["tahweel"]
    lock_sha = sha256_file(lock_path)
    comp_lock_sha = sha256_file(comp_lock_path)
    runner_sha = sha256_file(Path(__file__).resolve())
    git_sha, git_dirty = _git_info(WARAQA_REPO)
    datasets = expand_dataset_names(args.sets, lock)

    # Verify all target datasets upfront via canonical loader.
    print(f"[tahweel] verifying canonical locked digests for {len(datasets)} datasets...", flush=True)
    for ds_name in datasets:
        n = sum(1 for _ in iter_locked_samples(ds_name, lock, verify_digests=True))
        assert n == int(lock["datasets"][ds_name]["row_count"])

    cli_cfg = {
        "recognizer": args.recognizer,
        "language": "ar",
        "format": "txt",
        "output_mode": "flat",
        "drive_concurrency": args.concurrency,
        "drive_attempts": args.attempts,
    }
    cli_cfg_sha = _canonical_json_sha256(cli_cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out / "run_config.json"
    session_start = datetime.now(timezone.utc).isoformat()
    is_partial_limit = args.limit is not None

    base_cfg: dict[str, Any] = {
        "provenance_kind": "fresh_run",
        "model_family": "tahweel",
        "competitor_key": "tahweel",
        "cloud": True,
        "total_model_bytes": None,
        "status": "in_progress",
        "diagnostic_override": bool(is_partial_limit),
        "partial_limit": args.limit,
        "upstream_repo": comp["upstream_repo"],
        "release_tag": comp["release_tag"],
        "upstream_commit_sha": comp["commit_sha"],
        "tahweel_version": tahweel_ver,
        "tahweel_binary_sha256": bin_sha,
        "cli_config": cli_cfg,
        "cli_config_sha256": cli_cfg_sha,
        "runner_file": Path(__file__).name,
        "runner_sha256": runner_sha,
        "python_version": platform.python_version(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "lock_sha256": lock_sha,
        "competitors_lock_sha256": comp_lock_sha,
        "requested_datasets": datasets,
        "started_utc": session_start,
        "sessions": [],
    }
    immutable_keys = (
        "competitor_key",
        "tahweel_binary_sha256",
        "cli_config_sha256",
        "runner_sha256",
        "lock_sha256",
        "competitors_lock_sha256",
        "git_sha",
        "partial_limit",
    )
    cfg = _validate_or_init_cfg(cfg_path, base_cfg, immutable_keys)
    row_bindings = {
        "competitor_key": "tahweel",
        "tahweel_binary_sha256": bin_sha,
        "cli_config_sha256": cli_cfg_sha,
        "runner_sha256": runner_sha,
        "git_sha": git_sha,
    }
    session_rec: dict[str, Any] = {
        "started_utc": session_start,
        "items_written": 0,
        "truncated_tails_repaired": 0,
        "outcome": "in_progress",
    }
    cfg["sessions"].append(session_rec)
    atomic_write_json(cfg_path, cfg)

    total_written = 0
    try:
        for ds_name in datasets:
            out_path = args.out / f"{ds_name}.jsonl"
            spec = lock["datasets"][ds_name]
            done_ids, trunc = _recover_done_ids(
                out_path,
                dataset_name=ds_name,
                expected_commit_sha=spec["commit_sha"],
                expected_bindings=row_bindings,
            )
            session_rec["truncated_tails_repaired"] += trunc
            target = min(int(spec["row_count"]), args.limit) if args.limit is not None else int(spec["row_count"])
            print(f"[tahweel] [{ds_name}] {len(done_ids)} done, {max(0, target - len(done_ids))} to run", flush=True)

            pending = []
            for sample in iter_locked_samples(ds_name, lock, verify_digests=(args.limit is None), limit=args.limit):
                if sample.id not in done_ids:
                    pending.append(sample)

            t_ds0 = time.perf_counter()
            n_run = 0
            with out_path.open("a", encoding="utf-8") as out_fh:
                for start in range(0, len(pending), args.chunk_size):
                    chunk = pending[start : start + args.chunk_size]
                    work = Path(tempfile.mkdtemp(prefix="tahweel_chunk_"))
                    in_dir = work / "in"
                    out_dir = work / "out"
                    in_dir.mkdir()
                    out_dir.mkdir()
                    try:
                        meta: list[tuple[Any, str, Path, int, int]] = []
                        for idx, sample in enumerate(chunk):
                            stem = f"item_{idx:04d}"
                            fpath, w, h = _save_for_tahweel(sample.image_bytes, in_dir / stem)
                            meta.append((sample, stem, fpath, w, h))

                        t0 = time.perf_counter()
                        proc = subprocess.run(
                            [
                                str(args.tahweel_bin),
                                "convert",
                                str(in_dir),
                                "--recognizer",
                                args.recognizer,
                                "-l",
                                "ar",
                                "-f",
                                "txt",
                                "--output-mode",
                                "flat",
                                "-o",
                                str(out_dir),
                                "--drive-concurrency",
                                str(args.concurrency),
                                "--drive-attempts",
                                str(args.attempts),
                                "--quiet",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=max(300, len(chunk) * 30),
                        )
                        chunk_dt = time.perf_counter() - t0
                        per_item_dt = round(chunk_dt / max(len(chunk), 1), 4)

                        missing_items = [m for m in meta if not (out_dir / f"{m[1]}.txt").is_file()]
                        # Retry individual missing items once to distinguish transient error vs quota outage.
                        indiv_errors: dict[str, str] = {}
                        if missing_items and len(missing_items) < len(chunk):
                            for sample, stem, fpath, _w, _h in missing_items:
                                p2 = subprocess.run(
                                    [
                                        str(args.tahweel_bin),
                                        "convert",
                                        str(fpath),
                                        "--recognizer",
                                        args.recognizer,
                                        "-l",
                                        "ar",
                                        "-f",
                                        "txt",
                                        "--output-mode",
                                        "flat",
                                        "-o",
                                        str(out_dir),
                                        "--drive-concurrency",
                                        "1",
                                        "--drive-attempts",
                                        str(args.attempts),
                                        "--quiet",
                                    ],
                                    capture_output=True,
                                    text=True,
                                    timeout=120,
                                )
                                if not (out_dir / f"{stem}.txt").is_file():
                                    indiv_errors[stem] = (p2.stderr or p2.stdout or f"rc={p2.returncode}").strip()[:300]

                        still_missing = [m for m in meta if not (out_dir / f"{m[1]}.txt").is_file()]
                        # Quota / auth outage guard: if >=50% of a chunk (>=3 items) failed, abort cleanly!
                        if len(chunk) >= 3 and len(still_missing) * 2 >= len(chunk):
                            err_excerpt = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:400]
                            raise RuntimeError(
                                f"TAHWEEL_QUOTA_OR_AUTH_ABORT: {len(still_missing)}/{len(chunk)} items failed "
                                f"in {ds_name} chunk: {err_excerpt}"
                            )

                        for sample, stem, _fpath, w, h in meta:
                            txt_path = out_dir / f"{stem}.txt"
                            if txt_path.is_file():
                                hyp = txt_path.read_text(encoding="utf-8", errors="replace").strip()
                                err_msg = None
                            else:
                                err_msg = indiv_errors.get(stem) or (proc.stderr or f"rc={proc.returncode}").strip()[:300]
                                hyp = f"<<ERROR: {err_msg}>>"
                            rec = {
                                "id": sample.id,
                                "dataset": ds_name,
                                "dataset_commit_sha": sample.commit_sha,
                                "image_sha256": sample.image_sha256,
                                **row_bindings,
                                "width": w,
                                "height": h,
                                "elapsed_s": per_item_dt,
                                "chunk_size": len(chunk),
                                "chunk_concurrency": args.concurrency,
                                "hyp": hyp,
                                "error": err_msg,
                            }
                            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            n_run += 1
                            total_written += 1
                        out_fh.flush()
                        session_rec["items_written"] = total_written
                        rate = n_run / max(time.perf_counter() - t_ds0, 1e-6)
                        print(
                            f"  [tahweel:{ds_name}] {len(done_ids) + n_run}/{target} "
                            f"({rate:.2f} items/s, chunk_miss={len(still_missing)})",
                            flush=True,
                        )
                    finally:
                        shutil.rmtree(work, ignore_errors=True)
    except BaseException as exc:
        session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
        status = "aborted_quota" if "TAHWEEL_QUOTA_OR_AUTH_ABORT" in str(exc) else "aborted"
        session_rec["outcome"] = f"{status}: {type(exc).__name__}: {exc}"
        cfg["status"] = status
        cfg["abort_reason"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(cfg_path, cfg)
        raise

    session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    session_rec["outcome"] = "ok"

    # Audit completion across ALL requested datasets.
    all_req_complete = True
    error_rows_total = 0
    timings: dict[str, Any] = {}
    for ds_name in cfg["requested_datasets"]:
        spec = lock["datasets"][ds_name]
        jp = args.out / f"{ds_name}.jsonl"
        if not jp.is_file():
            all_req_complete = False
            continue
        rows = list(iter_jsonl_strict(jp))
        ds_errs = sum(1 for r in rows if r.get("error") or str(r.get("hyp") or "").startswith("<<ERROR"))
        error_rows_total += ds_errs
        if len(rows) != int(spec["row_count"]):
            all_req_complete = False
        if rows:
            lats = [float(r["elapsed_s"]) for r in rows]
            s_lats = sorted(lats)
            timings[ds_name] = {
                "items": len(rows),
                "expected_items": int(spec["row_count"]),
                "complete": len(rows) == int(spec["row_count"]),
                "errors": ds_errs,
                "mean_effective_s": round(statistics.mean(lats), 4),
                "median_effective_s": round(statistics.median(lats), 4),
                "p90_effective_s": round(s_lats[int(0.90 * (len(s_lats) - 1))], 4),
            }

    cfg["all_requested_complete"] = all_req_complete
    cfg["error_rows_total"] = error_rows_total
    cfg["timings"] = timings
    cfg["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if is_partial_limit:
        cfg["status"] = "partial_acceptance_only"
    elif not all_req_complete:
        cfg["status"] = "partial"
    else:
        cfg["status"] = "complete"
    atomic_write_json(cfg_path, cfg)
    atomic_write_json(args.out / "timings.json", timings)
    print(f"[tahweel] DONE (status={cfg['status']}, errors={error_rows_total}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
