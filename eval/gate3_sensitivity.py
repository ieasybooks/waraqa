"""Gate 3 sensitivity tables: how much our pre-registered harness choices move each competitor.

Each section compares a headline run with a diagnostic run that changes ONE harness choice, scored with the same
vendored recipes (``eval/score_suite.score_dataset_rows``) against the locked references. Diagnostic runs come from
``tools/diag_wrap.py`` on the GPU host (runner files untouched; ``diag_meta.json`` records the override) and are
never used for headline numbers or row winners. ``--config`` JSON selects the sections:

  ``nuqta_upstream``  Nuqta with Salah's published rule (page enlargement on KITAB Hindawi only) instead of the
                      library-wide ``prepare()`` rule our "recommended" runs use (which also enlarges 31 KITAB
                      out-of-scope images), rebuilt from as-given outputs plus a diagnostic run on those 31 images.
  ``comparisons``     Generic headline-vs-diagnostic tables: for each ``{dataset, headline_dir, diagnostic_dir,
                      planned_ids?}`` pair, score both on the IDs the diagnostic run covers and, when it covered
                      everything planned, the full set with the diagnostic rows swapped in. Used for Qari with
                      Hindawi page enlargement, Qari without the external 2.4 MP cap, and any approved re-runs.

Output: ``{"sections": [...]}`` for ``eval/render_report.py --sensitivity-runs``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock, load_locked_references  # noqa: E402
from eval.score_suite import score_dataset_rows  # noqa: E402

_REFS: dict[str, dict[str, str]] = {}


def _refs(ds: str, lock: dict[str, Any]) -> dict[str, str]:
    if ds not in _REFS:
        _REFS[ds] = load_locked_references(ds, lock)
    return _REFS[ds]


def _read(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]] = rec
    return out


def _rows(recs: dict[str, dict[str, Any]], ids: list[str], refs: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for i in ids:
        r = recs[i]
        hyp = str(r.get("hyp") or "")
        err = bool(r.get("error")) and (not hyp.strip() or hyp.startswith("<<ERROR"))
        rows.append(
            {
                "id": i,
                "ref": refs[i],
                "hyp": "" if err else hyp,
                "is_error": err,
                "is_refusal": False,
                "partial_with_error": bool(r.get("error")) and not err,
                "hit_max_tokens": bool(r.get("hit_max_tokens")),
            }
        )
    return rows


def _score(rows: list[dict[str, Any]], ds: str, lock: dict[str, Any], teds_jobs: int) -> dict[str, Any]:
    recipe = lock["datasets"][ds]["recipe"]
    return score_dataset_rows(
        rows,
        recipe=recipe,
        dataset_name=ds,
        teds_jobs=teds_jobs,
        with_teds=recipe == "misraj",
        n_errors=sum(r["is_error"] for r in rows),
    )


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.2f}%"


def _canon_ids(ds: str, lock: dict[str, Any], *dirs: Path) -> list[str]:
    """Locked ID order for a dataset (from the references), restricted to IDs present in every given dir."""
    ids = list(_refs(ds, lock))
    for d in dirs:
        have = _read(d / f"{ds}.jsonl")
        ids = [i for i in ids if i in have]
    return ids


# --------------------------------------------------------------------------- sections
def nuqta_upstream_section(spec: dict[str, Any], *, root: Path, lock: dict[str, Any]) -> dict[str, Any]:
    """spec: {"models": [{"label", "recommended_dir", "as_given_dir", "oos_diag_dir"}]}"""
    kitab = DATASET_GROUPS["kitab"]
    per_model: list[tuple[str, dict[str, float], dict[str, float], dict[str, int]]] = []
    for m in spec["models"]:
        rec_dir, ag_dir, diag_dir = (root / m[k] for k in ("recommended_dir", "as_given_dir", "oos_diag_dir"))
        lib: dict[str, float] = {}
        up: dict[str, float] = {}
        changed: dict[str, int] = {}
        for ds in kitab:
            refs = _refs(ds, lock)
            ids = list(refs)
            rec = _read(rec_dir / f"{ds}.jsonl")
            lib[ds] = _score(_rows(rec, ids, refs), ds, lock, 1)["cer"]
            if ds == "kitab_hindawi":
                up_recs = rec
                changed[ds] = 0
            elif ds in DATASET_GROUPS["kitab_printed"]:
                up_recs = _read(ag_dir / f"{ds}.jsonl")
                changed[ds] = sum(1 for i in ids if up_recs[i].get("hyp") != rec[i].get("hyp"))
            else:
                diag = _read(diag_dir / f"{ds}.jsonl")
                upsized = [i for i in ids if rec[i]["prep_width"] > rec[i]["width"]]
                missing = [i for i in upsized if i not in diag]
                if missing:
                    raise ValueError(f"{m['label']}: diagnostic run lacks {len(missing)} upsized {ds} images")
                up_recs = {**rec, **{i: diag[i] for i in upsized}}
                changed[ds] = len(upsized)
            up[ds] = _score(_rows(up_recs, ids, refs), ds, lock, 1)["cer"]
        per_model.append((m["label"], lib, up, changed))

    cols = ["KITAB set", "Images treated differently"]
    for label, *_ in per_model:
        cols += [f"{label}: library rule (headline)", f"{label}: Hindawi-only (published)"]
    rows = []
    for ds in kitab:
        if all(ch[ds] == 0 for *_, ch in per_model) and ds != "kitab_hindawi":
            continue
        row = [f"`{ds}`", str(per_model[0][3][ds])]
        for _, lib, up, _ch in per_model:
            row += [_pct(lib[ds]), _pct(up[ds])]
        rows.append(row)
    for gname, members in (
        ("Printed-5 macro", DATASET_GROUPS["kitab_printed"]),
        ("Out-of-scope-8 macro", DATASET_GROUPS["kitab_oos"]),
        ("All-13 macro", kitab),
    ):
        row = [f"**{gname}** (unrounded)", ""]
        for _, lib, up, _ch in per_model:
            row += [_pct(statistics.fmean(lib[d] for d in members)), _pct(statistics.fmean(up[d] for d in members))]
        rows.append(row)
    return {
        "title": "Sensitivity — Nuqta Enlargement Rule (Library-Wide vs Published Hindawi-Only)",
        "intro": [
            'Our pre-registered Nuqta "recommended" runs apply `nuqta.preprocess.prepare(enlarge_pages=True)` to',
            "every page-shaped image. Salah's published KITAB numbers enlarge KITAB Hindawi pages only. The",
            "published rule is rebuilt here from the as-given outputs (identical inputs elsewhere), plus a diagnostic",
            "as-given run on the 31 out-of-scope images the library rule enlarges. Only sets where the two rules",
            "differ are listed.",
        ],
        "columns": cols,
        "rows": rows,
        "notes": [
            "Headline tables keep the pre-registered library-wide rule. Runaway outputs are counted in full in both "
            "columns (see the Long Tails section for clipped scores).",
        ],
    }


def _subset_compare(
    *,
    title: str,
    intro: list[str],
    pairs: list[dict[str, Any]],
    lock: dict[str, Any],
    root: Path,
    teds_jobs: int,
    notes: list[str],
    macro_sets: list[str] | None = None,
    macro_headline_dir: str | None = None,
) -> dict[str, Any]:
    """Compare headline vs diagnostic rows on the IDs the diagnostic run covers, and on the full set if complete.

    Pair options: ``refusals_are_outputs`` scores diagnostic error rows (e.g. cloud refusals) as empty outputs, as the
    headline scoring does, instead of treating them as failed re-runs. With ``macro_sets`` the section also reports
    the unrounded macro CER over those sets, using the full-set rows of the pairs and the headline run for sets with
    no pair; if a paired set's re-run is incomplete the macro is reported as incomplete.
    """
    full_cer: dict[str, tuple[float, float]] = {}
    cols = [
        "Dataset",
        "Pages compared (done / planned)",
        "CER headline → diagnostic",
        "Page median",
        "Cap hits",
        "MARS (compared pages)",
        "Full-set CER / MARS with diagnostic rows",
    ]
    rows = []
    for pair in pairs:
        ds = pair["dataset"]
        head_dir, diag_dir = root / pair["headline_dir"], root / pair["diagnostic_dir"]
        refs = _refs(ds, lock)
        head = _read(head_dir / f"{ds}.jsonl")
        diag = _read(diag_dir / f"{ds}.jsonl")
        if pair.get("planned_ids"):
            planned = []
            for line in (root / pair["planned_ids"]).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    pds, pid = line.split("\t")
                    if pds == ds:
                        planned.append(pid)
        else:
            planned = list(refs)
        failed = [] if pair.get("refusals_are_outputs") else [i for i in planned if i in diag and diag[i].get("error")]
        done = [i for i in refs if i in diag and i in planned and i not in failed]
        fail_txt = ""
        if failed:
            why = pair.get("failure_note") or str(diag[failed[0]]["error"]).split(":")[0]
            fail_txt = f" (+{len(failed)} failed: {why}; headline output kept)"
        if not done:
            rows.append([f"`{ds}`", f"0 / {len(planned)}", "—", "—", "—", "—", "—"])
            continue
        h = _score(_rows(head, done, refs), ds, lock, teds_jobs)
        d = _score(_rows(diag, done, refs), ds, lock, teds_jobs)
        hcap = sum(1 for i in done if head[i].get("hit_max_tokens"))
        dcap = (
            sum(1 for i in done if diag[i].get("hit_max_tokens"))
            if any("hit_max_tokens" in diag[i] for i in done)
            else "unknown"
        )
        is_misraj = lock["datasets"][ds]["recipe"] == "misraj"
        hm, dm = h.get("mars", float("nan")), d.get("mars", float("nan"))
        mars = f"{hm:.2f} → {dm:.2f}" if is_misraj and hm == hm and dm == dm else "—"
        full_txt = "— (re-run incomplete)"
        if len(done) + (len(failed) if pair.get("keep_headline_on_failure") else 0) == len(planned):
            all_ids = list(refs)
            merged = {**head, **{i: diag[i] for i in done}}
            fh = _score(_rows(head, all_ids, refs), ds, lock, teds_jobs)
            fd = _score(_rows(merged, all_ids, refs), ds, lock, teds_jobs)
            full_txt = f"{_pct(fh['cer'])} → {_pct(fd['cer'])}"
            full_cer[ds] = (fh["cer"], fd["cer"])
            if is_misraj:
                full_txt += f" / {fh['mars']:.2f} → {fd['mars']:.2f}"
        rows.append(
            [
                f"`{ds}`",
                f"{len(done)} / {len(planned)}{fail_txt}",
                f"{_pct(h['cer'])} → {_pct(d['cer'])}",
                f"{_pct(h['cer_page_median'])} → {_pct(d['cer_page_median'])}",
                f"{hcap} → {dcap}",
                mars,
                full_txt,
            ]
        )
    if macro_sets:
        paired = {pair["dataset"] for pair in pairs}
        hs, ds_ = [], []
        incomplete = False
        for ms in macro_sets:
            if ms in full_cer:
                hv, dv = full_cer[ms]
            elif ms in paired:
                # A set this section re-runs but has not finished: never fill it with the headline value.
                incomplete = True
                break
            else:
                refs = _refs(ms, lock)
                head = _read(root / macro_headline_dir / f"{ms}.jsonl")
                hv = dv = _score(_rows(head, list(refs), refs), ms, lock, teds_jobs)["cer"]
            hs.append(hv)
            ds_.append(dv)
        macro = "— (re-run incomplete)" if incomplete else f"{_pct(sum(hs) / len(hs))} → {_pct(sum(ds_) / len(ds_))}"
        rows.append([f"**Macro over {len(macro_sets)} sets** (unrounded)", "", "", "", "", "", macro])
    return {"title": title, "intro": intro, "columns": cols, "rows": rows, "notes": notes}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="JSON describing which sections to build")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--teds-jobs", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    lock = load_lock(args.lock)
    sections: list[dict[str, Any]] = []
    if cfg.get("nuqta_upstream"):
        sections.append(nuqta_upstream_section(cfg["nuqta_upstream"], root=args.root, lock=lock))
    for comp in cfg.get("comparisons", []):
        sections.append(
            _subset_compare(
                title=comp["title"],
                intro=comp.get("intro", []),
                pairs=comp["pairs"],
                lock=lock,
                root=args.root,
                teds_jobs=args.teds_jobs,
                notes=comp.get("notes", []),
                macro_sets=comp.get("macro_sets"),
                macro_headline_dir=comp.get("macro_headline_dir"),
            )
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"sections": sections}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.out} ({len(sections)} sections)")
    for sec in sections:
        print(f"\n## {sec['title']}")
        for row in sec["rows"]:
            print("  " + " | ".join(str(c) for c in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
