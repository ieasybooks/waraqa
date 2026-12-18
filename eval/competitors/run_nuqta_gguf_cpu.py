"""Nuqta-0.8B-GGUF (Q8_0 + mmproj-f16) same-CPU 100-page timing benchmark via llama-server.

Strictly follows eval/competitors.lock.json ("nuqta-0.8b-gguf-cpu") and upstream
SalahALHaismawi/nuqta-ocr@9274f2a9 (OpenAIBackend + PROMPTS + preprocess + clean).
Never invokes loop-killers or fallback retries.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(os.environ["WARAQA_EVAL_ROOT"]) / "tools"
WARAQA_REPO = Path(os.environ.get("WARAQA_EVAL_ROOT", "/nonexistent")) / "waraqa"
LLAMA_BIN_DIR = TOOLS_DIR / "llama_b13382" / "llama-b13382"
for p in (str(WARAQA_REPO), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.run_waraqa import (  # noqa: E402
    DEFAULT_LOCK_PATH,
    atomic_write_json,
    iter_jsonl_strict,
    iter_locked_samples,
    load_lock,
    sha256_file,
)
from nuqta_upstream import preprocess as nuqta_prep  # noqa: E402
from nuqta_upstream import text as nuqta_text  # noqa: E402

TIMING_SUBSETS: dict[str, tuple[int, str]] = {
    "kitab_hindawi": (50, "as-written"),
    "misraj_dococr": (50, "markdown"),
}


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


def _proc_vmhwm_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return None


def _proc_vmrss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _data_url(im) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _wait_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"llama-server did not become healthy on port {port} within {timeout_s}s")


def _post_chat(port: int, img_data_url: str, prompt: str, max_tokens: int, timeout_s: float = 900.0) -> dict[str, Any]:
    body = {
        "model": "nuqta-ocr-0.8b-Q8_0",
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "repetition_penalty": 1.0,
        "repeat_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["as-given", "recommended"], required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument(
        "--image-max-tokens",
        type=int,
        default=4096,
        help="Match model native 4096 projector budget per official Nuqta GGUF README (overrides llama.cpp 2116 default cap)",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    lock_path = WARAQA_REPO / "eval" / "datasets.lock.json"
    comp_lock = json.loads((WARAQA_REPO / "eval" / "competitors.lock.json").read_text(encoding="utf-8"))
    spec = comp_lock["competitors"]["nuqta-0.8b-gguf-cpu"]
    lock = load_lock(lock_path)
    lock_sha = sha256_file(lock_path)

    gguf_path = Path(
        hf_hub_download(spec["hf_repo"], spec["gguf_file"], revision=spec["commit_sha"], local_files_only=True)
    )
    mmproj_path = Path(
        hf_hub_download(spec["hf_repo"], spec["mmproj_file"], revision=spec["commit_sha"], local_files_only=True)
    )
    assert gguf_path.stat().st_size == spec["weight_files"][spec["gguf_file"]]
    assert mmproj_path.stat().st_size == spec["weight_files"][spec["mmproj_file"]]
    gguf_sha = sha256_file(gguf_path)
    mmproj_sha = sha256_file(mmproj_path)

    server_bin = LLAMA_BIN_DIR / "llama-server"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    version_out = subprocess.check_output([str(server_bin), "--version"], env=env, text=True, stderr=subprocess.STDOUT)

    git_sha, git_dirty = _git_info(WARAQA_REPO)
    args.out.mkdir(parents=True, exist_ok=True)
    server_log_path = args.out / "llama_server.log"

    cfg: dict[str, Any] = {
        "provenance_kind": "fresh_run",
        "model_family": "nuqta-gguf",
        "competitor_key": "nuqta-0.8b-gguf-cpu",
        "status": "in_progress",
        "diagnostic_override": True,
        "timing_subset_only": True,
        "variant": args.variant,
        "hf_repo": spec["hf_repo"],
        "hf_commit_sha": spec["commit_sha"],
        "gguf_file": spec["gguf_file"],
        "gguf_sha256": gguf_sha,
        "mmproj_file": spec["mmproj_file"],
        "mmproj_sha256": mmproj_sha,
        "total_model_bytes": spec["total_model_bytes"],
        "llama_release_tag": "b13382",
        "llama_git_commit": "6d44fea7edb4770532ca2e11ddb2b9cc37841959",
        "llama_version_output": version_out.strip(),
        "threads": args.threads,
        "parallel_slots": 1,
        "prompt_cache": False,
        "cache_ram_mib": 0,
        "n_gpu_layers": 0,
        "ctx_size": args.ctx_size,
        "max_tokens": args.max_tokens,
        "image_max_tokens": args.image_max_tokens if args.image_max_tokens is not None else "model_default",
        "image_max_tokens_note": (
            "Raised from llama.cpp b13382 default cap (2116) to model native 4096 per "
            "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B-GGUF README so 2.4 MP pages are not downscaled."
        ),
        "enable_thinking": False,
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "loop_killer": False,
        "cpu_model": _cpu_model(),
        "python_version": platform.python_version(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "lock_sha256": lock_sha,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(args.out / "run_config.json", cfg)

    port = _free_port()
    cmd = [
        str(server_bin),
        "-m",
        str(gguf_path),
        "--mmproj",
        str(mmproj_path),
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads),
        "-ngl",
        "0",
        "--no-mmproj-offload",
        "-np",
        "1",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "-c",
        str(args.ctx_size),
        "--jinja",
        "--reasoning-budget",
        "0",
        "--temp",
        "0",
        "--repeat-penalty",
        "1.0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if args.image_max_tokens is not None:
        cmd.extend(["--image-max-tokens", str(args.image_max_tokens)])

    cfg["server_cmd"] = cmd
    atomic_write_json(args.out / "run_config.json", cfg)

    timings: dict[str, Any] = {}
    with server_log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
        try:
            _wait_health(port, proc, timeout_s=120.0)
            cfg["model_load_rss_mb"] = _proc_vmrss_mb(proc.pid)
            atomic_write_json(args.out / "run_config.json", cfg)
            print(
                f"[nuqta-gguf:{args.variant}] llama-server ready on port {port} "
                f"(rss={cfg['model_load_rss_mb']} MB)",
                flush=True,
            )

            for ds_name, (limit_n, prompt_key) in TIMING_SUBSETS.items():
                prompt = nuqta_text.PROMPTS[prompt_key]
                out_path = args.out / f"{ds_name}.jsonl"
                done_ids: set[str] = set()
                if out_path.is_file():
                    for rec in iter_jsonl_strict(out_path):
                        done_ids.add(str(rec["id"]))

                samples = list(iter_locked_samples(ds_name, lock, verify_digests=False, limit=limit_n))
                assert len(samples) == limit_n
                latencies: list[float] = []
                n_written = 0
                with out_path.open("a", encoding="utf-8") as out_fh:
                    for idx, s in enumerate(samples, start=1):
                        if s.id in done_ids:
                            continue
                        im = nuqta_prep.load_image(s.image_bytes)
                        orig_w, orig_h = im.size
                        prep_im = (
                            nuqta_prep.prepare(im, enlarge_pages=True)
                            if args.variant == "recommended"
                            else nuqta_prep.plain(im)
                        )
                        img_data_url = _data_url(prep_im)
                        t0 = time.perf_counter()
                        err_msg = None
                        hyp = ""
                        finish_reason = None
                        prompt_tokens = None
                        completion_tokens = None
                        server_timings = None
                        had_think = False
                        try:
                            resp = _post_chat(port, img_data_url, prompt, args.max_tokens)
                            choice = resp["choices"][0]
                            msg = choice.get("message") or {}
                            raw_text = msg.get("content") or ""
                            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                            had_think = ("<think>" in raw_text) or bool(reasoning.strip())
                            hyp = nuqta_text.clean(raw_text)
                            finish_reason = choice.get("finish_reason")
                            usage = resp.get("usage") or {}
                            prompt_tokens = usage.get("prompt_tokens")
                            completion_tokens = usage.get("completion_tokens")
                            server_timings = resp.get("timings")
                        except Exception as exc:
                            err_msg = f"{type(exc).__name__}: {exc}"
                            hyp = f"<<ERROR: {err_msg}>>"
                        dt = time.perf_counter() - t0
                        latencies.append(dt)
                        rec = {
                            "id": s.id,
                            "dataset": ds_name,
                            "dataset_commit_sha": s.commit_sha,
                            "image_sha256": s.image_sha256,
                            "git_sha": git_sha,
                            "width": orig_w,
                            "height": orig_h,
                            "prep_width": prep_im.width,
                            "prep_height": prep_im.height,
                            "elapsed_s": round(dt, 4),
                            "host_load1": round(os.getloadavg()[0], 2),
                            "server_rss_mb": _proc_vmrss_mb(proc.pid),
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "finish_reason": finish_reason,
                            "had_think_tag": had_think,
                            "server_timings": server_timings,
                            "hyp": hyp,
                            "error": err_msg,
                        }
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_fh.flush()
                        n_written += 1
                        if idx % 10 == 0 or idx == limit_n:
                            med = statistics.median(latencies) if latencies else 0.0
                            print(
                                f"  [{ds_name}:{args.variant}] {idx}/{limit_n} "
                                f"(last={dt:.1f}s median={med:.1f}s out_tok={completion_tokens} "
                                f"hwm={_proc_vmhwm_mb(proc.pid)}MB)",
                                flush=True,
                            )

                # Recompute full dataset timings from JSONL (covers resumed runs).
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
            cfg["peak_server_rss_mb"] = _proc_vmhwm_mb(proc.pid)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    cfg["status"] = "complete"
    cfg["finished_utc"] = datetime.now(timezone.utc).isoformat()
    cfg["timings"] = timings
    atomic_write_json(args.out / "run_config.json", cfg)
    atomic_write_json(args.out / "timings.json", timings)
    print(f"[nuqta-gguf:{args.variant}] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
