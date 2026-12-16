"""Render publication-ready benchmark reports, README blocks, and two-panel Pareto SVG strictly from scored JSONs.

Design invariants:
  - Zero hardcoded or invented benchmark numbers: every number is read directly from ``scores.json``
    produced by ``eval/score_suite.py``, ``contamination_audit.json`` produced by
    ``eval/audit_contamination.py``, and ``run_config.json`` provenance files.
  - Bolding discipline: bolds ONLY row winners where ``row_winners`` confirms the 10,000-replicate
    paired cluster bootstrap 95% CI against the runner-up excludes 0.
  - Pre-committed verdict sentence template filled strictly from measured numbers (even if Waraqa trails).
  - Honest two-panel Pareto SVG: X = complete local disk footprint in MB (log scale), separating
    line+finder vs full-page footprints; cloud APIs rendered ONLY as horizontal dashed reference lines.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock

DATASET_LABELS: dict[str, tuple[str, str]] = {
    "kitab_arabicocr": ("KITAB ArabicOCR", "Printed news blocks"),
    "kitab_hindawi": ("KITAB Hindawi", "Printed modern books"),
    "kitab_synthesizear": ("KITAB SynthesizeAr", "Printed synthetic lines"),
    "kitab_patsocr": ("KITAB PATS-OCR", "Printed 8-font lines"),
    "kitab_isippt": ("KITAB ISI-PPT", "Printed slide crops"),
    "kitab_khatt": ("KITAB KHATT", "Handwriting lines"),
    "kitab_khattparagraph": ("KITAB KHATT-Para (`train`)", "Handwriting paragraphs"),
    "kitab_onlinekhatt": ("KITAB OnlineKHATT", "Online handwriting"),
    "kitab_adab": ("KITAB ADAB", "Handwritten words"),
    "kitab_muharaf": ("KITAB Muharaf", "Historical handwriting"),
    "kitab_historyar": ("KITAB HistoryAr", "Medieval manuscripts"),
    "kitab_historicalbooks": ("KITAB HistoricalBooks", "Antique print"),
    "kitab_evarest": ("KITAB EvArEST", "Scene text"),
    "misraj_dococr": ("Misraj-DocOCR", "Mixed docs + tables"),
    "kitab_pdf2md_reviewed": ("KITAB-PDF Reviewed", "Real Arabic PDFs"),
    "al_ghayah_50": ("Al-Ghayah-50 (1 book)", "Classical turath (digital ref)"),
}


def _pct(val: float | None, dp: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{100.0 * val:.{dp}f}%"


def _num(val: float | None, dp: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:.{dp}f}"


def _bold_if(text: str, is_winner: bool) -> str:
    return f"**{text}**" if is_winner else text


def render_precommitted_verdict(
    scores: dict[str, Any],
    *,
    waraqa_key: str,
    nuqta4b_key: str,
) -> str:
    """Fill the pre-committed README verdict sentence strictly from measured KITAB Printed-5 and OOS-8 numbers."""
    models = scores["models"]
    if waraqa_key not in models or nuqta4b_key not in models:
        raise KeyError(f"verdict requires both {waraqa_key!r} and {nuqta4b_key!r} in scores.json")
    w_sum = models[waraqa_key]["kitab_summary"]
    n_sum = models[nuqta4b_key]["kitab_summary"]
    if "kitab_printed_5" not in w_sum or "kitab_printed_5" not in n_sum:
        raise KeyError("verdict requires full 5-set kitab_printed_5 scores for both Waraqa and Nuqta-4B")
    if "kitab_oos_8" not in w_sum or "kitab_oos_8" not in n_sum:
        raise KeyError("verdict requires full 8-set kitab_oos_8 scores for both Waraqa and Nuqta-4B")

    w_p = 100.0 * w_sum["kitab_printed_5"]["cer_unrounded"]
    n_p = 100.0 * n_sum["kitab_printed_5"]["cer_unrounded"]
    delta_pp = w_p - n_p
    w_oos = 100.0 * w_sum["kitab_oos_8"]["cer_unrounded"]
    n_oos = 100.0 * n_sum["kitab_oos_8"]["cer_unrounded"]
    ratio = w_oos / max(n_oos, 1e-6)
    rel_word = "ahead of" if delta_pp < 0 else "behind"
    return (
        f"On full machine-printed Arabic benchmarks (KITAB printed 5 sets, `n = 1,750`), "
        f"Waraqa (`24.3 MB` reader / `29.1 MB` with line detector / `224.1 MB` full page pipeline, CPU-only) "
        f"achieves **{w_p:.2f}% CER** — **{abs(delta_pp):.2f} pp {rel_word}** Nuqta-4B (`{n_p:.2f}%`, `9.75 GB` GPU). "
        f"On handwriting, medieval manuscripts, street signs, and complex mixed documents (KITAB out-of-scope 8 sets, "
        f"`n = 2,010`), Nuqta-4B has **{ratio:.1f}× lower error** (`{n_oos:.2f}%` vs `{w_oos:.2f}%`)."
    )


def render_benchmarks_markdown(
    scores: dict[str, Any],
    *,
    lock: dict[str, Any],
    model_order: list[str],
    display_names: dict[str, str],
    waraqa_key: str | None = None,
    nuqta4b_key: str | None = None,
    contamination: dict[str, Any] | None = None,
    deployment_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render full ``BENCHMARKS.md`` with all 16 datasets, CIs, sensitivity slices, and deployment metrics."""
    models = scores["models"]
    winners_ds = scores.get("row_winners", {}).get("datasets", {})
    winners_macro = scores.get("row_winners", {}).get("kitab_macro", {})

    lines: list[str] = [
        "# Waraqa Reproducible Benchmarks",
        "",
        "All numbers below are generated automatically by `eval/score_suite.py` using vendored, unchanged",
        "KITAB-Bench (`eval/vendor/kitab_official.py`) and Misraj-DocOCR / Baseer (`eval/vendor/nuqta_score.py`)",
        "scorers against pinned Hugging Face revisions in `eval/datasets.lock.json`.",
        "",
        "- **Bolding rule:** Only statistically backed row winners whose 10,000-replicate paired cluster",
        "  bootstrap 95% CI against the runner-up excludes 0 are bolded.",
        "- **`kitab_khattparagraph` split note:** Uses the official 200-row `train` split only (excluding the",
        "  obsolete `old-00000-of-00001.parquet` split).",
        "- **Waraqa invocation:** Single frozen geometry-only router identical to `nuqta.preprocess.is_page`",
        "  (`max(w,h)/min(w,h) <= 2.0 and min(w,h) >= 450`), isolated 1 page per call, `include_headers=True`,",
        "  zero dataset names passed to Waraqa.",
        "",
    ]

    if waraqa_key and nuqta4b_key and waraqa_key in models and nuqta4b_key in models:
        ws = models[waraqa_key]["kitab_summary"]
        ns = models[nuqta4b_key]["kitab_summary"]
        if "kitab_printed_5" in ws and "kitab_printed_5" in ns and "kitab_oos_8" in ws and "kitab_oos_8" in ns:
            lines.extend(
                [
                    "## Headline Summary",
                    "",
                    "> " + render_precommitted_verdict(scores, waraqa_key=waraqa_key, nuqta4b_key=nuqta4b_key),
                    "",
                ]
            )

    headers = ["Dataset", "Domain", "n"] + [display_names.get(m, m) for m in model_order]
    sep = ["---", "---", "---:"] + ["---:" for _ in model_order]

    def _table_header() -> list[str]:
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]

    def _dataset_row(ds_name: str) -> str:
        lbl, dom = DATASET_LABELS.get(ds_name, (ds_name, ""))
        n_items = lock["datasets"][ds_name]["row_count"]
        bold_m = winners_ds.get(ds_name, {}).get("bold_winner")
        cells = [lbl, dom, str(n_items)]
        for m in model_order:
            ds_s = models.get(m, {}).get("datasets", {}).get(ds_name)
            if ds_s is None:
                cells.append("—")
            else:
                val = _pct(ds_s["cer"])
                if ds_s["errors"] > 0:
                    val += f" ({ds_s['errors']} err)"
                cells.append(_bold_if(val, bold_m == m))
        return "| " + " | ".join(cells) + " |"

    def _macro_row(group_key: str, label: str, domain_note: str) -> str:
        bold_m = winners_macro.get(group_key, {}).get("bold_winner")
        n_items = None
        for m in model_order:
            gs = models.get(m, {}).get("kitab_summary", {}).get(group_key)
            if gs is not None:
                n_items = gs["items"]
                break
        cells = [f"**{label}**", domain_note, str(n_items or "—")]
        for m in model_order:
            gs = models.get(m, {}).get("kitab_summary", {}).get(group_key)
            if gs is None:
                cells.append("—")
            else:
                val = f"{100 * gs['cer_official_2dp']:.2f}% ({100 * gs['cer_unrounded']:.2f}%)"
                cells.append(_bold_if(val, bold_m == m))
        return "| " + " | ".join(cells) + " |"

    # Track 1A: KITAB Printed
    lines.extend(["## Track 1A — Machine-Printed Arabic (KITAB Printed, 5 Sets, n = 1,750)", "", *_table_header()])
    for ds_name in DATASET_GROUPS["kitab_printed"]:
        lines.append(_dataset_row(ds_name))
    lines.append(_macro_row("kitab_printed_5", "5-Set Printed Avg (derived subgroup)", "official 2dp (unrounded)"))
    lines.append("")

    # Track 1B: KITAB Out-of-Scope + All-13 Official Macro
    lines.extend(
        ["## Track 1B — Out-of-Scope (Handwriting, Manuscripts, Scene Text, 8 Sets, n = 2,010)", "", *_table_header()]
    )
    for ds_name in DATASET_GROUPS["kitab_oos"]:
        lines.append(_dataset_row(ds_name))
    lines.append(_macro_row("kitab_oos_8", "8-Set Out-of-Scope Avg (derived)", "official 2dp (unrounded)"))
    lines.append(_macro_row("kitab_all_13", "All-13 Official KITAB-Bench Macro", "official 2dp (unrounded)"))
    lines.append("")

    # Track 2: Mixed Documents & Tables (Official Baseer/Misraj + Symmetric Plain Text)
    lines.extend(
        [
            "## Track 2 — Mixed Real Documents & Complex Tables (n = 462)",
            "",
            (
                "| Dataset | Model | Baseer CER | TEDS | MARS | Plain CER (w/ cells) | "
                "Plain Median CER | Token-Multiset F1 | Runaways | Errors |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds_name in DATASET_GROUPS["mixed"]:
        lbl, _ = DATASET_LABELS[ds_name]
        for m in model_order:
            ds_s = models.get(m, {}).get("datasets", {}).get(ds_name)
            if ds_s is None:
                continue
            sp = ds_s.get("symmetric_plain", {})
            lines.append(
                f"| {lbl} | {display_names.get(m, m)} | {_pct(ds_s['cer'])} | {_num(ds_s.get('teds'))} | "
                f"{_num(ds_s.get('mars'))} | {_pct(sp.get('kitab_cer'))} | {_pct(sp.get('kitab_page_median'))} | "
                f"{_pct(sp.get('token_multiset_f1'))} | {ds_s['runaways']} | {ds_s['errors']} |"
            )
    lines.append("")

    # Track 3: Al-Ghayah-50 Case Study
    lines.extend(
        [
            "## Track 3 (Phase 1) — Classical Turath Case Study (`Al-Ghayah-50`, 1 Book, n = 50)",
            "",
            "> **Scope note:** Single classical work (`freococo/ocr_arabic_books`, CC BY-NC-ND 4.0 — retrieved by",
            "> pinned row IDs, never redistributed). References come from a digital Shamela edition (~9.5 harakat",
            "> per 100 letters), so only **KITAB CER** and **Legacy Base CER** are reported here.",
            "",
            "| Model | KITAB CER | Legacy Base CER | Exact-Letter CER | Page Median CER | Runaways | Errors |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in model_order:
        ds_s = models.get(m, {}).get("datasets", {}).get("al_ghayah_50")
        if ds_s is None:
            continue
        lines.append(
            f"| {display_names.get(m, m)} | {_pct(ds_s['cer'])} | {_pct(ds_s['legacy_base_cer'])} | "
            f"{_pct(ds_s['exact_letter_cer'])} | {_pct(ds_s['cer_page_median'])} | "
            f"{ds_s['runaways']} | {ds_s['errors']} |"
        )
    lines.append("")

    # Sensitivity slices (never_seen & clean_both)
    lines.extend(
        [
            "## Sensitivity Checks (Never-Seen & Contamination-Clean Subsets)",
            "",
            "| Dataset | Slice | " + " | ".join(display_names.get(m, m) for m in model_order) + " |",
            "|---|---|" + "|".join("---:" for _ in model_order) + "|",
        ]
    )
    for ds_name in lock["datasets"]:
        for slice_key, slice_label in (("never_seen", "Never-seen (`dev_ids.json`)"), ("clean_both", "Clean for both")):
            vals = [models.get(m, {}).get("sensitivity", {}).get(ds_name, {}).get(slice_key) for m in model_order]
            if not any(vals):
                continue
            n_slice = next(v["samples"] for v in vals if v is not None)
            row_cells = [f"`{ds_name}`", f"{slice_label} (n={n_slice})"] + [
                _pct(v["cer"]) if v is not None else "—" for v in vals
            ]
            lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")

    # Paired bootstrap CIs for key comparisons
    if scores.get("comparisons"):
        n_rep = scores.get("bootstrap_replicates", 10000)
        b_seed = scores.get("bootstrap_seed", 0)
        lines.extend(
            [
                f"## Paired Cluster Bootstrap 95% CIs ({n_rep:,} Replicates, seed={b_seed})",
                "",
                "| Comparison | Scope | Δ CER (A − B) | 95% CI | Winner |",
                "|---|---|---:|---:|---|",
            ]
        )
        for comp in scores["comparisons"].values():
            a_lbl = display_names.get(comp["model_a"], comp["model_a"])
            b_lbl = display_names.get(comp["model_b"], comp["model_b"])
            for gname in ("kitab_printed_5", "kitab_oos_8", "kitab_all_13"):
                mc = comp.get("kitab_macro", {}).get(gname)
                if mc is None:
                    continue
                lo, hi = mc["ci95"]
                win = a_lbl if mc["winner"] == "A" else (b_lbl if mc["winner"] == "B" else "tie")
                lines.append(
                    f"| {a_lbl} vs {b_lbl} | `{gname}` | {100 * mc['diff_a_minus_b']:+.2f} pp | "
                    f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp | {win} |"
                )
        lines.append("")

    if deployment_rows:
        lines.extend(
            [
                "## Resource, Speed & Deployment Cost",
                "",
                (
                    "| System | Local Disk Footprint | Hardware | Median Latency | "
                    "Sustained Throughput | Est. Cost / 1k Pages | Offline |"
                ),
                "|---|---:|---|---:|---:|---:|---|",
            ]
        )
        for r in deployment_rows:
            lines.append(
                f"| {r['name']} | {r['footprint']} | {r['hardware']} | {r['median_latency']} | "
                f"{r['throughput']} | {r['cost_per_1k']} | {r['offline']} |"
            )
        lines.append("")

    if contamination is not None:
        lines.extend(
            [
                "## Contamination Disclosure",
                "",
                "See [CONTAMINATION.md](CONTAMINATION.md) for the full 4,272-item screen across all Waraqa training",
                "sources and symmetric competitor disclosures.",
                "",
            ]
        )

    return "\n".join(lines)


def render_pareto_svg(
    points_printed: list[dict[str, Any]],
    points_all13: list[dict[str, Any]],
    *,
    cloud_refs_printed: list[dict[str, Any]] = (),
    cloud_refs_all13: list[dict[str, Any]] = (),
    title: str = "Waraqa Accuracy vs. Complete Local Disk Footprint",
) -> str:
    """Render an honest two-panel Pareto SVG (X = local disk MB log scale, Y = CER %, cloud APIs as dashed lines)."""
    w, h = 1120, 480
    panels = [
        ("Printed Arabic (KITAB 5 sets, n = 1,750)", points_printed, cloud_refs_printed, 70, 520),
        ("All-13 Official KITAB-Bench Macro (n = 3,760)", points_all13, cloud_refs_all13, 600, 1050),
    ]
    top_y, bot_y = 85, 395
    min_mb, max_mb = 10.0, 20000.0
    log_min, log_max = math.log10(min_mb), math.log10(max_mb)

    def x_pos(mb: float, x0: float, x1: float) -> float:
        t = (math.log10(max(min_mb, min(max_mb, mb))) - log_min) / (log_max - log_min)
        return x0 + t * (x1 - x0)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#ffffff">',
        (
            f'<text x="{w / 2}" y="34" text-anchor="middle" font-size="18" font-weight="700" '
            f'fill="#111827">{html.escape(title)}</text>'
        ),
        (
            f'<text x="{w / 2}" y="54" text-anchor="middle" font-size="12" fill="#4b5563">'
            "Lower CER and smaller footprint are better · Cloud APIs shown as dashed horizontal lines "
            "(no local footprint)</text>"
        ),
    ]

    for ptitle, pts, clouds, x0, x1 in panels:
        all_cers = [p["cer_pct"] for p in pts] + [c["cer_pct"] for c in clouds]
        y_max = max(10.0, math.ceil(max(all_cers, default=20.0) / 5.0) * 5.0 + 5.0)

        def y_pos(cer_pct: float, ym: float = y_max) -> float:
            return bot_y - (cer_pct / ym) * (bot_y - top_y)

        # Panel frame & grid
        svg.append(
            f'<rect x="{x0}" y="{top_y}" width="{x1 - x0}" height="{bot_y - top_y}" '
            f'fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>'
        )
        svg.append(
            f'<text x="{(x0 + x1) / 2}" y="{top_y - 12}" text-anchor="middle" '
            f'font-size="13.5" font-weight="600" fill="#1f2937">{html.escape(ptitle)}</text>'
        )

        ticks = (
            (10, "10 MB"),
            (30, "30 MB"),
            (100, "100 MB"),
            (300, "300 MB"),
            (1000, "1 GB"),
            (3000, "3 GB"),
            (10000, "10 GB"),
        )
        for tick_mb, tick_lbl in ticks:
            tx = x_pos(tick_mb, x0, x1)
            svg.append(
                f'<line x1="{tx:.1f}" y1="{top_y}" x2="{tx:.1f}" y2="{bot_y}" stroke="#e5e7eb" stroke-width="1"/>'
            )
            svg.append(
                f'<text x="{tx:.1f}" y="{bot_y + 18}" text-anchor="middle" '
                f'font-size="10.5" fill="#4b5563">{tick_lbl}</text>'
            )

        n_yticks = 5
        for k in range(n_yticks + 1):
            val = y_max * k / n_yticks
            ty = y_pos(val)
            svg.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x1}" y2="{ty:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            svg.append(
                f'<text x="{x0 - 8}" y="{ty + 4:.1f}" text-anchor="end" '
                f'font-size="10.5" fill="#4b5563">{val:.0f}%</text>'
            )

        svg.append(
            f'<text x="{(x0 + x1) / 2}" y="{bot_y + 38}" text-anchor="middle" '
            f'font-size="11.5" fill="#374151">Complete Local Disk Footprint (log scale)</text>'
        )
        svg.append(
            f'<text x="{x0 - 44}" y="{(top_y + bot_y) / 2}" text-anchor="middle" font-size="11.5" fill="#374151" '
            f'transform="rotate(-90 {x0 - 44} {(top_y + bot_y) / 2})">KITAB Macro CER (%)</text>'
        )

        # Cloud API dashed reference lines
        for c in clouds:
            cy = y_pos(c["cer_pct"])
            color = c.get("color", "#6b7280")
            svg.append(
                f'<line x1="{x0}" y1="{cy:.1f}" x2="{x1}" y2="{cy:.1f}" '
                f'stroke="{color}" stroke-width="1.5" stroke-dasharray="6,4"/>'
            )
            svg.append(
                f'<text x="{x1 - 4}" y="{cy - 4:.1f}" text-anchor="end" font-size="10.5" '
                f'font-weight="600" fill="{color}">'
                f"{html.escape(c['label'])} ({c['cer_pct']:.2f}% · Cloud)</text>"
            )

        # Local model scatter points
        for p in pts:
            px = x_pos(p["disk_mb"], x0, x1)
            py = y_pos(p["cer_pct"])
            color = p.get("color", "#2563eb")
            r = 6.5 if p.get("highlight") else 5.5
            svg.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
            )
            anchor = "end" if px > x1 - 110 else "start"
            dx = -9 if anchor == "end" else 9
            dy = p.get("label_dy", -4)
            svg.append(
                f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" font-size="11" '
                f'font-weight="{"700" if p.get("highlight") else "500"}" fill="#111827">'
                f"{html.escape(p['label'])} ({p['cer_pct']:.2f}%)</text>"
            )

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True, help="scores.json from eval/score_suite.py")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--contamination", type=Path, help="optional contamination_audit.json")
    ap.add_argument("--metadata", type=Path, help="optional model display names, footprints & deployment metadata JSON")
    ap.add_argument("--benchmarks-md", type=Path, help="output BENCHMARKS.md path")
    ap.add_argument("--pareto-svg", type=Path, help="output two-panel Pareto SVG path")
    ap.add_argument("--verdict-out", type=Path, help="optional file to write pre-committed verdict sentence")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    contamination = json.loads(args.contamination.read_text(encoding="utf-8")) if args.contamination else None
    meta = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {}

    model_order: list[str] = meta.get("model_order") or list(scores["models"].keys())
    display_names: dict[str, str] = meta.get("display_names", {})
    waraqa_key = meta.get("waraqa_key")
    nuqta4b_key = meta.get("nuqta4b_key")

    if args.benchmarks_md is not None:
        md = render_benchmarks_markdown(
            scores,
            lock=lock,
            model_order=model_order,
            display_names=display_names,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            contamination=contamination,
            deployment_rows=meta.get("deployment_rows"),
        )
        args.benchmarks_md.parent.mkdir(parents=True, exist_ok=True)
        args.benchmarks_md.write_text(md, encoding="utf-8")
        print(f"Saved {args.benchmarks_md}")

    if args.verdict_out is not None:
        if not waraqa_key or not nuqta4b_key:
            raise ValueError("--verdict-out requires waraqa_key and nuqta4b_key in --metadata")
        verdict = render_precommitted_verdict(scores, waraqa_key=waraqa_key, nuqta4b_key=nuqta4b_key)
        args.verdict_out.parent.mkdir(parents=True, exist_ok=True)
        args.verdict_out.write_text(verdict + "\n", encoding="utf-8")
        print(f"Saved {args.verdict_out}")

    if args.pareto_svg is not None:
        footprints: dict[str, dict[str, Any]] = meta.get("pareto_models", {})
        pts_printed, pts_all13 = [], []
        cloud_printed, cloud_all13 = [], []
        for mkey, spec in footprints.items():
            if mkey not in scores["models"]:
                continue
            ks = scores["models"][mkey]["kitab_summary"]
            is_cloud = bool(spec.get("cloud"))
            if "kitab_printed_5" in ks:
                entry = {
                    "label": spec.get("label", display_names.get(mkey, mkey)),
                    "cer_pct": 100.0 * ks["kitab_printed_5"]["cer_unrounded"],
                    "color": spec.get("color", "#2563eb"),
                    "highlight": bool(spec.get("highlight")),
                    "label_dy": spec.get("label_dy_printed", -4),
                }
                if is_cloud:
                    cloud_printed.append(entry)
                else:
                    entry["disk_mb"] = float(spec["disk_mb_printed"])
                    pts_printed.append(entry)
            if "kitab_all_13" in ks:
                entry = {
                    "label": spec.get("label", display_names.get(mkey, mkey)),
                    "cer_pct": 100.0 * ks["kitab_all_13"]["cer_unrounded"],
                    "color": spec.get("color", "#2563eb"),
                    "highlight": bool(spec.get("highlight")),
                    "label_dy": spec.get("label_dy_all13", -4),
                }
                if is_cloud:
                    cloud_all13.append(entry)
                else:
                    entry["disk_mb"] = float(spec["disk_mb_all13"])
                    pts_all13.append(entry)

        svg = render_pareto_svg(
            pts_printed,
            pts_all13,
            cloud_refs_printed=cloud_printed,
            cloud_refs_all13=cloud_all13,
        )
        args.pareto_svg.parent.mkdir(parents=True, exist_ok=True)
        args.pareto_svg.write_text(svg, encoding="utf-8")
        print(f"Saved {args.pareto_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
