"""Reproducible, resumable Gemini 3.8 Flash cloud benchmark runner.

Strictly follows eval/competitors.lock.json ("gemini"):
  - Model: ``gemini-3.8-flash`` via Google AI REST API ``generateContent``.
  - Auth via ``x-goog-api-key`` header read from ``--api-key-file`` (never put in URLs,
    never logged, never stored in ``run_config.json``).
  - Prompts verbatim from ``eval/competitors.lock.json`` (``prompt_kitab`` / ``prompt_markdown``).
  - Decoding: ``thinkingConfig: {"thinkingLevel": "LOW"}``, ``maxOutputTokens: 8192``,
    ``temperature`` omitted, ``media_resolution`` default, NO loop-killer.
  - Applies the same outer code-fence cleanup (``^```\\w*\\n?|\\n?```$``) as ``nuqta.text.clean``
    so Gemini is never penalized for wrapping Markdown outputs in fenced blocks.
  - Logs per-row ``finish_reason``, ``block_reason``, ``safety_ratings``, token usage
    (prompt / candidates / thoughts), latency, refusals, failures, and exact USD / 1,000 pages
    at both Dec-2026 introductory and Jan-2027 standard rates.
  - Quota/auth outage guard aborts cleanly (``status="aborted_quota"``) rather than mis-scoring
    rate-limit outages as OCR errors.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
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

_FENCE_RE = re.compile(r"^```\w*\n?|\n?```$")
SYSTEM_INSTRUCTION = "Output only the requested OCR text or Markdown with no preamble, explanation, or conversational wrapper."
REFUSAL_REASONS = frozenset({"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "OTHER"})
RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504})

# Official Google AI API pricing for gemini-3.8-flash (USD per 1M tokens)
PRICE_INTRO_2026_IN = 0.75
PRICE_INTRO_2026_OUT = 3.75  # includes thinking tokens
PRICE_STD_2027_IN = 1.50
PRICE_STD_2027_OUT = 7.50


def _git_info(repo: Path) -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
    return sha, dirty


def _canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _clean_fence(text: str) -> tuple[str, bool]:
    stripped = (text or "").strip()
    cleaned = _FENCE_RE.sub("", stripped).strip()
    return cleaned, (cleaned != stripped)


def _encode_image_for_gemini(raw_bytes: bytes) -> tuple[str, str, int, int]:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        w, h = im.size
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if not has_alpha and im.format in ("PNG", "JPEG"):
            mime = "image/jpeg" if im.format == "JPEG" else "image/png"
            return mime, base64.b64encode(raw_bytes).decode("ascii"), w, h
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return "image/png", base64.b64encode(buf.getvalue()).decode("ascii"), w, h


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


class FatalAuthError(RuntimeError):
    pass


def _call_gemini_one(
    *,
    api_key: str,
    model_id: str,
    prompt: str,
    mime_type: str,
    b64_data: str,
    thinking_level: str,
    max_output_tokens: int,
    max_attempts: int = 6,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": thinking_level},
            "maxOutputTokens": max_output_tokens,
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    last_err: str | None = None
    last_http_code: int | None = None
    for attempt in range(1, max_attempts + 1):
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_http_code = int(e.code)
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            if e.code in (401, 403):
                raise FatalAuthError(f"HTTP {e.code} auth/permission failure: {err_body}") from None
            if e.code == 400 and ("api key" in err_body.lower() or "model" in err_body.lower() and "not found" in err_body.lower()):
                raise FatalAuthError(f"HTTP 400 fatal request/model error: {err_body}") from None
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code not in RETRYABLE_HTTP or attempt == max_attempts:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt == max_attempts:
                break
        backoff = min(60.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
        time.sleep(backoff)
    return {"_transport_error": last_err or "unknown error", "_http_code": last_http_code}


def _process_sample(
    sample,
    *,
    api_key: str,
    model_id: str,
    prompt_kitab: str,
    prompt_markdown: str,
    thinking_level: str,
    max_output_tokens: int,
    row_bindings: dict[str, Any],
) -> dict[str, Any]:
    prompt = prompt_markdown if sample.recipe == "misraj" else prompt_kitab
    mime, b64, w, h = _encode_image_for_gemini(sample.image_bytes)
    t0 = time.perf_counter()
    resp = _call_gemini_one(
        api_key=api_key,
        model_id=model_id,
        prompt=prompt,
        mime_type=mime,
        b64_data=b64,
        thinking_level=thinking_level,
        max_output_tokens=max_output_tokens,
    )
    dt = time.perf_counter() - t0

    if "_transport_error" in resp:
        err_msg = str(resp["_transport_error"])
        return {
            "id": sample.id,
            "dataset": sample.dataset,
            "dataset_commit_sha": sample.commit_sha,
            "image_sha256": sample.image_sha256,
            **row_bindings,
            "width": w,
            "height": h,
            "elapsed_s": round(dt, 4),
            "finish_reason": None,
            "block_reason": None,
            "safety_ratings": None,
            "prompt_tokens": 0,
            "candidates_tokens": 0,
            "thoughts_tokens": 0,
            "total_tokens": 0,
            "hit_max_tokens": False,
            "raw_had_fence": False,
            "http_code": resp.get("_http_code"),
            "hyp": f"<<ERROR: {err_msg}>>",
            "error": err_msg,
        }

    usage = resp.get("usageMetadata") or {}
    prompt_tok = int(usage.get("promptTokenCount") or 0)
    cand_tok = int(usage.get("candidatesTokenCount") or 0)
    thoughts_tok = int(usage.get("thoughtsTokenCount") or 0)
    total_tok = int(usage.get("totalTokenCount") or (prompt_tok + cand_tok + thoughts_tok))
    pf = resp.get("promptFeedback") or {}
    block_reason = pf.get("blockReason")
    candidates = resp.get("candidates") or []

    if not candidates:
        fin = str(block_reason or "BLOCKLIST").upper()
        return {
            "id": sample.id,
            "dataset": sample.dataset,
            "dataset_commit_sha": sample.commit_sha,
            "image_sha256": sample.image_sha256,
            **row_bindings,
            "width": w,
            "height": h,
            "elapsed_s": round(dt, 4),
            "finish_reason": fin,
            "block_reason": block_reason,
            "safety_ratings": pf.get("safetyRatings"),
            "prompt_tokens": prompt_tok,
            "candidates_tokens": cand_tok,
            "thoughts_tokens": thoughts_tok,
            "total_tokens": total_tok,
            "hit_max_tokens": False,
            "raw_had_fence": False,
            "http_code": 200,
            "hyp": "",
            "error": f"prompt_blocked:{block_reason}" if block_reason else "no_candidates",
        }

    cand = candidates[0]
    finish_reason = str(cand.get("finishReason") or "STOP").upper()
    safety_ratings = cand.get("safetyRatings")
    parts = (cand.get("content") or {}).get("parts") or []
    text_parts = [str(p.get("text") or "") for p in parts if not p.get("thought") and "text" in p]
    raw_text = "".join(text_parts)
    hyp, had_fence = _clean_fence(raw_text)
    hit_max = finish_reason == "MAX_TOKENS"
    err_msg = None
    if finish_reason in REFUSAL_REASONS and not hyp.strip():
        err_msg = f"refusal:{finish_reason}"

    return {
        "id": sample.id,
        "dataset": sample.dataset,
        "dataset_commit_sha": sample.commit_sha,
        "image_sha256": sample.image_sha256,
        **row_bindings,
        "width": w,
        "height": h,
        "elapsed_s": round(dt, 4),
        "finish_reason": finish_reason,
        "block_reason": block_reason,
        "safety_ratings": safety_ratings,
        "prompt_tokens": prompt_tok,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": thoughts_tok,
        "total_tokens": total_tok,
        "hit_max_tokens": hit_max,
        "raw_had_fence": had_fence,
        "http_code": 200,
        "hyp": hyp,
        "error": err_msg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--api-key-file", type=Path, required=True, help="Private file containing GEMINI_API_KEY (never logged)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    api_key = args.api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("empty Gemini API key file")

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock_path = WARAQA_REPO / "eval" / "competitors.lock.json"
    lock = load_lock(lock_path)
    comp_lock = json.loads(comp_lock_path.read_text(encoding="utf-8"))
    comp = comp_lock["competitors"]["gemini"]
    lock_sha = sha256_file(lock_path)
    comp_lock_sha = sha256_file(comp_lock_path)
    runner_sha = sha256_file(Path(__file__).resolve())
    git_sha, git_dirty = _git_info(WARAQA_REPO)
    datasets = expand_dataset_names(args.sets, lock)

    model_id = str(comp["model_id"])
    prompt_kitab = str(comp["prompt_kitab"])
    prompt_markdown = str(comp["prompt_markdown"])
    thinking_level = str(comp["decoding"]["thinking_level"])
    max_output_tokens = int(comp["decoding"]["max_output_tokens"])

    print(f"[gemini:{model_id}] verifying canonical locked digests for {len(datasets)} datasets...", flush=True)
    for ds_name in datasets:
        n = sum(1 for _ in iter_locked_samples(ds_name, lock, verify_digests=True))
        assert n == int(lock["datasets"][ds_name]["row_count"])

    decoding_cfg = {
        "model_id": model_id,
        "thinking_level": thinking_level,
        "temperature": None,
        "max_output_tokens": max_output_tokens,
        "media_resolution": "default",
        "loop_killer": False,
        "fence_strip": True,
        "system_instruction": SYSTEM_INSTRUCTION,
        "prompt_kitab": prompt_kitab,
        "prompt_markdown": prompt_markdown,
    }
    decoding_sha = _canonical_json_sha256(decoding_cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out / "run_config.json"
    session_start = datetime.now(timezone.utc).isoformat()
    is_partial_limit = args.limit is not None

    base_cfg: dict[str, Any] = {
        "provenance_kind": "fresh_run",
        "model_family": "gemini",
        "competitor_key": "gemini",
        "cloud": True,
        "total_model_bytes": None,
        "status": "in_progress",
        "diagnostic_override": bool(is_partial_limit),
        "partial_limit": args.limit,
        "model_id": model_id,
        "decoding": decoding_cfg,
        "decoding_sha256": decoding_sha,
        "concurrency": args.concurrency,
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
        "model_id",
        "decoding_sha256",
        "runner_sha256",
        "lock_sha256",
        "competitors_lock_sha256",
        "git_sha",
        "partial_limit",
    )
    cfg = _validate_or_init_cfg(cfg_path, base_cfg, immutable_keys)
    row_bindings = {
        "competitor_key": "gemini",
        "model_id": model_id,
        "decoding_sha256": decoding_sha,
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
            print(f"[gemini:{model_id}] [{ds_name}] {len(done_ids)} done, {max(0, target - len(done_ids))} to run", flush=True)

            pending = [
                s
                for s in iter_locked_samples(ds_name, lock, verify_digests=(args.limit is None), limit=args.limit)
                if s.id not in done_ids
            ]
            t_ds0 = time.perf_counter()
            n_run = 0
            with out_path.open("a", encoding="utf-8") as out_fh:
                for start in range(0, len(pending), args.batch_size):
                    batch = pending[start : start + args.batch_size]
                    results_by_id: dict[str, dict[str, Any]] = {}
                    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                        futs = {
                            pool.submit(
                                _process_sample,
                                s,
                                api_key=api_key,
                                model_id=model_id,
                                prompt_kitab=prompt_kitab,
                                prompt_markdown=prompt_markdown,
                                thinking_level=thinking_level,
                                max_output_tokens=max_output_tokens,
                                row_bindings=row_bindings,
                            ): s.id
                            for s in batch
                        }
                        for fut in as_completed(futs):
                            rec = fut.result()
                            results_by_id[rec["id"]] = rec

                    # Quota outage guard: if >=50% of a batch (>=4 items) suffered transport/429 errors, abort cleanly!
                    transport_fails = [
                        r for r in results_by_id.values() if str(r.get("hyp") or "").startswith("<<ERROR:")
                    ]
                    if len(batch) >= 4 and len(transport_fails) * 2 >= len(batch):
                        sample_err = transport_fails[0].get("error")
                        raise RuntimeError(
                            f"GEMINI_QUOTA_OR_OUTAGE_ABORT: {len(transport_fails)}/{len(batch)} transport failures "
                            f"in {ds_name}: {sample_err}"
                        )

                    # Write in deterministic locked order.
                    for s in batch:
                        rec = results_by_id[s.id]
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_run += 1
                        total_written += 1
                    out_fh.flush()
                    session_rec["items_written"] = total_written
                    rate = n_run / max(time.perf_counter() - t_ds0, 1e-6)
                    print(
                        f"  [gemini:{ds_name}] {len(done_ids) + n_run}/{target} "
                        f"({rate:.2f} items/s, batch_err={len(transport_fails)})",
                        flush=True,
                    )
    except BaseException as exc:
        session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if isinstance(exc, FatalAuthError):
            status = "aborted_auth"
        elif "GEMINI_QUOTA_OR_OUTAGE_ABORT" in str(exc):
            status = "aborted_quota"
        else:
            status = "aborted"
        session_rec["outcome"] = f"{status}: {type(exc).__name__}: {exc}"
        cfg["status"] = status
        cfg["abort_reason"] = f"{type(exc).__name__}: {exc}"
        atomic_write_json(cfg_path, cfg)
        raise

    session_rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    session_rec["outcome"] = "ok"

    all_req_complete = True
    error_rows_total = 0
    refusal_rows_total = 0
    hit_max_total = 0
    sum_in_tok = 0
    sum_out_tok = 0
    sum_thoughts_tok = 0
    total_items = 0
    timings: dict[str, Any] = {}
    cost_by_ds: dict[str, Any] = {}

    for ds_name in cfg["requested_datasets"]:
        spec = lock["datasets"][ds_name]
        jp = args.out / f"{ds_name}.jsonl"
        if not jp.is_file():
            all_req_complete = False
            continue
        rows = list(iter_jsonl_strict(jp))
        if len(rows) != int(spec["row_count"]):
            all_req_complete = False
        ds_err = sum(1 for r in rows if str(r.get("hyp") or "").startswith("<<ERROR:") or bool(r.get("error")))
        ds_ref = sum(
            1
            for r in rows
            if str(r.get("finish_reason") or "").upper() in REFUSAL_REASONS and not str(r.get("hyp") or "").strip()
        )
        ds_hm = sum(1 for r in rows if r.get("hit_max_tokens"))
        ds_in = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        ds_out = sum(int(r.get("candidates_tokens") or 0) for r in rows)
        ds_th = sum(int(r.get("thoughts_tokens") or 0) for r in rows)
        error_rows_total += ds_err
        refusal_rows_total += ds_ref
        hit_max_total += ds_hm
        sum_in_tok += ds_in
        sum_out_tok += ds_out
        sum_thoughts_tok += ds_th
        total_items += len(rows)

        if rows:
            lats = [float(r["elapsed_s"]) for r in rows]
            s_lats = sorted(lats)
            timings[ds_name] = {
                "items": len(rows),
                "expected_items": int(spec["row_count"]),
                "complete": len(rows) == int(spec["row_count"]),
                "errors": ds_err,
                "refusals": ds_ref,
                "hit_max_tokens": ds_hm,
                "mean_s": round(statistics.mean(lats), 4),
                "median_s": round(statistics.median(lats), 4),
                "p90_s": round(s_lats[int(0.90 * (len(s_lats) - 1))], 4),
            }
            usd_intro = (ds_in / 1e6) * PRICE_INTRO_2026_IN + ((ds_out + ds_th) / 1e6) * PRICE_INTRO_2026_OUT
            usd_std = (ds_in / 1e6) * PRICE_STD_2027_IN + ((ds_out + ds_th) / 1e6) * PRICE_STD_2027_OUT
            cost_by_ds[ds_name] = {
                "items": len(rows),
                "prompt_tokens": ds_in,
                "candidates_tokens": ds_out,
                "thoughts_tokens": ds_th,
                "usd_total_intro_2026": round(usd_intro, 4),
                "usd_per_1k_intro_2026": round(usd_intro * 1000.0 / len(rows), 4),
                "usd_total_std_2027": round(usd_std, 4),
                "usd_per_1k_std_2027": round(usd_std * 1000.0 / len(rows), 4),
            }

    tot_usd_intro = (sum_in_tok / 1e6) * PRICE_INTRO_2026_IN + ((sum_out_tok + sum_thoughts_tok) / 1e6) * PRICE_INTRO_2026_OUT
    tot_usd_std = (sum_in_tok / 1e6) * PRICE_STD_2027_IN + ((sum_out_tok + sum_thoughts_tok) / 1e6) * PRICE_STD_2027_OUT

    cfg["all_requested_complete"] = all_req_complete
    cfg["error_rows_total"] = error_rows_total
    cfg["refusal_rows_total"] = refusal_rows_total
    cfg["hit_max_tokens_total"] = hit_max_total
    cfg["failure_rate"] = round(error_rows_total / max(total_items, 1), 5)
    cfg["refusal_rate"] = round(refusal_rows_total / max(total_items, 1), 5)
    cfg["usage_and_cost"] = {
        "pricing_note": "Official Google AI API gemini-3.8-flash pay-as-you-go rates: $0.75/1M in & $3.75/1M out+thinking (intro through 2026-12-31); $1.50/1M in & $7.50/1M out+thinking (standard from 2027-01-01).",
        "total_items": total_items,
        "prompt_tokens": sum_in_tok,
        "candidates_tokens": sum_out_tok,
        "thoughts_tokens": sum_thoughts_tok,
        "usd_total_intro_2026": round(tot_usd_intro, 4),
        "usd_per_1k_intro_2026": round(tot_usd_intro * 1000.0 / max(total_items, 1), 4),
        "usd_total_std_2027": round(tot_usd_std, 4),
        "usd_per_1k_std_2027": round(tot_usd_std * 1000.0 / max(total_items, 1), 4),
        "per_dataset": cost_by_ds,
    }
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
    print(
        f"[gemini:{model_id}] DONE (status={cfg['status']}, err={error_rows_total}, "
        f"ref={refusal_rows_total}, usd_intro=${tot_usd_intro:.2f}) -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
