"""Build ``latency_track.json``: one controlled speed table for every system (Gate 3 follow-up).

Local systems are re-timed on the same frozen IDs (default ``kitab_hindawi:0..49`` + ``misraj_dococr:0..49``) in
one idle session. For each system this script:

  * takes the canonical first-N IDs per dataset from ``eval/datasets.lock.json`` order (``iter_locked_samples``),
  * reads ``elapsed_s`` for exactly those IDs from the timing run (a run may contain more rows; extras are ignored),
  * checks every timed output against the full benchmark run (identical ``hyp`` = same computation measured),
  * reports the host load seen while it ran, from the launcher's 15-second sidecar TSV or per-row ``host_load1``.

Cloud services are summarised separately because their logged time is not model latency (network, queueing,
concurrency and, for Gemini, thinking are included). Gemini cost is recomputed from per-row token usage at the
configured rates, leaving out rows whose finish reason the provider does not bill (``RECITATION``, per Google's
billing FAQ), and is expressed per 1,000 attempted items.

Usage::

    python eval/latency_track.py --config runs/eval_v1/step4/latency_config.json --out runs/eval_v1/latency_track.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_waraqa import DEFAULT_LOCK_PATH, iter_locked_samples, load_lock  # noqa: E402


def _p90(xs: list[float]) -> float:
    s = sorted(xs)
    return s[int(0.90 * (len(s) - 1))]


def _read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def canonical_subset(lock: dict[str, Any], subset: dict[str, int]) -> dict[str, list[str]]:
    return {
        ds: [s.id for s in iter_locked_samples(ds, lock, verify_digests=False, limit=n)] for ds, n in subset.items()
    }


def _load_tsv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def local_entry(
    spec: dict[str, Any], ids: dict[str, list[str]], tsv_rows: list[dict[str, str]], root: Path
) -> dict[str, Any]:
    lat_dir = root / spec["latency_dir"]
    full_dir = root / spec["full_dir"] if spec.get("full_dir") else None
    per_ds: dict[str, list[float]] = {}
    all_t: list[float] = []
    loads: list[float] = []
    same = total = 0
    for ds, id_list in ids.items():
        rows = _read_jsonl(lat_dir / f"{ds}.jsonl")
        missing = [i for i in id_list if i not in rows]
        if missing:
            raise ValueError(f"{spec['key']}: timing run {lat_dir} lacks {len(missing)} subset IDs in {ds}")
        if any(rows[i].get("error") for i in id_list):
            raise ValueError(f"{spec['key']}: timing run has error rows inside the subset ({ds})")
        ts = [float(rows[i]["elapsed_s"]) for i in id_list]
        per_ds[ds] = ts
        all_t.extend(ts)
        if spec.get("load_source") == "row:host_load1":
            loads.extend(float(rows[i]["host_load1"]) for i in id_list if rows[i].get("host_load1") is not None)
        if full_dir is not None:
            full = _read_jsonl(full_dir / f"{ds}.jsonl")
            for i in id_list:
                total += 1
                same += int(full[i].get("hyp") == rows[i].get("hyp"))
    if spec.get("load_source", "tsv") == "tsv":
        run_name = Path(spec["latency_dir"]).name
        loads = [float(r["load1"]) for r in tsv_rows if r["run"] == run_name]
        if not loads:
            raise ValueError(f"{spec['key']}: no host-load samples for run {run_name!r}")
    return {
        "key": spec["key"],
        "label": spec["label"],
        "hardware": spec["hardware"],
        "n": len(all_t),
        "median_s": {**{ds: statistics.median(v) for ds, v in per_ds.items()}, "all": statistics.median(all_t)},
        "p90_s": {**{ds: _p90(v) for ds, v in per_ds.items()}, "all": _p90(all_t)},
        "identical_outputs": f"{same}/{total}" if full_dir is not None else "n/a (timing run is the benchmark run)",
        "identical_count": same if full_dir is not None else None,
        "max_load1": max(loads) if loads else None,
        "start_load1": loads[0] if loads else None,
        "load_samples": len(loads),
        "note": spec.get("note"),
    }


def gemini_cost(run_dir: Path, pricing: dict[str, Any]) -> dict[str, Any]:
    unbilled = {r.upper() for r in pricing.get("unbilled_finish_reasons", [])}
    n = 0
    billed = {"prompt": 0, "out": 0}
    unbilled_rows = 0
    unbilled_prompt = 0
    for p in sorted(run_dir.glob("*.jsonl")):
        for rec in _read_jsonl(p).values():
            n += 1
            fr = str(rec.get("finish_reason") or "").upper()
            pt = int(rec.get("prompt_tokens") or 0)
            ot = int(rec.get("candidates_tokens") or 0) + int(rec.get("thoughts_tokens") or 0)
            if fr in unbilled:
                unbilled_rows += 1
                unbilled_prompt += pt
                continue
            billed["prompt"] += pt
            billed["out"] += ot
    out: dict[str, Any] = {"items": n, "unbilled_rows": unbilled_rows, "unbilled_prompt_tokens": unbilled_prompt}
    for tier, rate in pricing["rates_usd_per_1m"].items():
        usd = billed["prompt"] / 1e6 * rate["input"] + billed["out"] / 1e6 * rate["output_incl_thinking"]
        out[tier] = {"usd_total": round(usd, 4), "usd_per_1k_items": round(usd * 1000.0 / n, 4)}
    return out


def cloud_entry(spec: dict[str, Any], root: Path) -> dict[str, Any]:
    run_dir = root / spec["run_dir"]
    ts: list[float] = []
    for p in sorted(run_dir.glob("*.jsonl")):
        ts.extend(float(r["elapsed_s"]) for r in _read_jsonl(p).values() if r.get("elapsed_s") is not None)
    entry: dict[str, Any] = {
        "key": spec["key"],
        "label": spec["label"],
        "n": len(ts),
        "median_s": statistics.median(ts),
        "semantics": spec["semantics"],
        "pricing_source": spec.get("pricing_source", "—"),
    }
    if spec.get("pricing"):
        cost = gemini_cost(run_dir, spec["pricing"])
        entry["cost_detail"] = cost
        tiers = list(spec["pricing"]["rates_usd_per_1m"])
        entry["cost_per_1k"] = " / ".join(f"${cost[t]['usd_per_1k_items']:.2f} ({t})" for t in tiers)
    else:
        entry["cost_per_1k"] = spec.get("cost_text", "—")
    return entry


def build(config: dict[str, Any], *, root: Path, lock: dict[str, Any]) -> dict[str, Any]:
    subset: dict[str, int] = config["subset"]
    ids = canonical_subset(lock, subset)
    tsv_rows = _load_tsv(root / config["host_load_tsv"]) if config.get("host_load_tsv") else []
    local = [local_entry(s, ids, tsv_rows, root) for s in config["local"]]
    timed_runs = {Path(s["latency_dir"]).name for s in config["local"] if s.get("load_source", "tsv") == "tsv"}
    sess_rows = [r for r in tsv_rows if r["run"] in timed_runs]
    session = dict(config.get("session", {}))
    if sess_rows:
        session.update(
            {
                "start_utc": min(r["utc"] for r in sess_rows),
                "end_utc": max(r["utc"] for r in sess_rows),
                "max_load1": max(float(r["load1"]) for r in sess_rows),
                "foreign_render_samples": sum(int(r["foreign_render"]) for r in sess_rows),
                "samples": len(sess_rows),
            }
        )
    return {
        "subset": {"datasets": subset, "n_items": sum(subset.values()), "ids": ids},
        "session": session,
        "local": local,
        "local_notes": config.get("local_notes", []),
        "cloud": [cloud_entry(s, root) for s in config.get("cloud", [])],
        "cloud_notes": config.get("cloud_notes", []),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="base for relative paths in --config")
    args = ap.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    doc = build(config, root=args.root, lock=load_lock(args.lock))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")
    for r in doc["local"]:
        print(f"  {r['label']:40s} median {r['median_s']['all']:.3f} s  identical {r['identical_outputs']}")
    for r in doc["cloud"]:
        print(f"  {r['label']:40s} median {r['median_s']:.3f} s  cost {r.get('cost_per_1k')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
