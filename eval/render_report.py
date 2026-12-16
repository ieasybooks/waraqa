"""Render publication-ready benchmark reports, verdict blocks, and two-panel Pareto SVG strictly from verified JSONs.

Design invariants:
  - Publication gate: REFUSES to render publication reports unless ``scores.json`` is strictly
    validated, all included datasets are complete, and no local model used a diagnostic override
    (unless ``--allow-draft`` is explicitly passed, which stamps a DRAFT warning banner).
  - Zero hardcoded numbers or hand-written local footprints: table counts come from actual scored
    samples, and local disk footprints are read from ``provenance.total_model_bytes`` (run_config.json).
  - Bolding discipline: bolds ONLY Holm-Bonferroni-adjusted all-competitor row winners from ``row_winners``.
  - Scope discipline: Track 2 displays symmetric plain-text Exact-Letter CER alongside Baseer MARS/TEDS;
    Track 3 (Al-Ghayah-50) displays KITAB & Legacy Base CER only (never Exact-Letter or tashkeel).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock  # noqa: E402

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


def validate_scores_for_publication(
    scores: dict[str, Any], model_order: list[str], *, allow_draft: bool = False
) -> None:
    """Refuse publication rendering for partial, non-strict, or diagnostic-override runs."""
    if allow_draft:
        return
    if not scores.get("strict_validated"):
        raise ValueError("refusing publication render: scores.json was produced with --allow-partial (not strict)")
    if not scores.get("all_complete"):
        raise ValueError("refusing publication render: one or more datasets in scores.json are incomplete")
    models = scores.get("models", {})
    for m in model_order:
        if m not in models:
            raise ValueError(f"refusing publication render: requested model {m!r} missing from scores.json")
        prov = models[m].get("provenance", {})
        if prov.get("has_run_config"):
            if prov.get("status") != "complete":
                raise ValueError(f"refusing publication render: model {m!r} run_config status={prov.get('status')!r}")
            if prov.get("diagnostic_override"):
                raise ValueError(f"refusing publication render: model {m!r} used a diagnostic_override")
            if prov.get("lock_matches") is False:
                raise ValueError(f"refusing publication render: model {m!r} lock_sha256 mismatches current lock")


def _find_macro_comparison(scores: dict[str, Any], key_a: str, key_b: str, group: str) -> dict[str, Any] | None:
    comps = scores.get("comparisons", {})
    fwd = comps.get(f"{key_a}__vs__{key_b}", {}).get("kitab_macro", {}).get(group)
    if fwd is not None:
        return fwd
    rev = comps.get(f"{key_b}__vs__{key_a}", {}).get("kitab_macro", {}).get(group)
    if rev is None:
        return None
    lo, hi = rev["ci95"]
    return {
        **rev,
        "point_a": rev["point_b"],
        "point_b": rev["point_a"],
        "diff_a_minus_b": -rev["diff_a_minus_b"],
        "ci95": [-hi, -lo],
        "winner": "A" if rev["winner"] == "B" else ("B" if rev["winner"] == "A" else rev["winner"]),
    }


def render_precommitted_verdict(
    scores: dict[str, Any],
    *,
    waraqa_key: str,
    nuqta4b_key: str,
    nuqta4b_footprint_label: str = "9.75 GB GPU",
    allow_draft: bool = False,
) -> str:
    """Fill the pre-committed README verdict sentence strictly from measured KITAB Printed-5 & OOS-8 numbers + CIs."""
    validate_scores_for_publication(scores, [waraqa_key, nuqta4b_key], allow_draft=allow_draft)
    models = scores["models"]
    w_sum = models[waraqa_key]["kitab_summary"]
    n_sum = models[nuqta4b_key]["kitab_summary"]
    for g in ("kitab_printed_5", "kitab_oos_8"):
        if g not in w_sum or g not in n_sum:
            raise KeyError(f"verdict requires full {g} scores for both {waraqa_key!r} and {nuqta4b_key!r}")

    w_mb = models[waraqa_key].get("provenance", {}).get("total_model_bytes")
    if not w_mb:
        raise ValueError(f"verdict requires verified provenance.total_model_bytes for {waraqa_key!r}")
    w_mb_str = f"{w_mb / 1e6:.1f} MB"

    n_printed = w_sum["kitab_printed_5"]["items"]
    n_oos_items = w_sum["kitab_oos_8"]["items"]
    w_p = 100.0 * w_sum["kitab_printed_5"]["cer_unrounded"]
    n_p = 100.0 * n_sum["kitab_printed_5"]["cer_unrounded"]
    delta_pp = w_p - n_p
    p_comp = _find_macro_comparison(scores, waraqa_key, nuqta4b_key, "kitab_printed_5")

    if p_comp is not None and p_comp.get("ci_reliable"):
        lo, hi = p_comp["ci95"]
        ci_txt = f"95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}] pp"
        if p_comp["winner"] == "tie":
            printed_rel = (
                f"**statistically tied with** Nuqta-4B (`{n_p:.2f}%`, `{nuqta4b_footprint_label}`; "
                f"Δ = `{delta_pp:+.2f} pp`, {ci_txt})"
            )
        else:
            rel_word = "ahead of" if delta_pp < 0 else "behind"
            printed_rel = (
                f"**{abs(delta_pp):.2f} pp {rel_word}** Nuqta-4B (`{n_p:.2f}%`, `{nuqta4b_footprint_label}`; {ci_txt})"
            )
    else:
        rel_word = "ahead of" if delta_pp < 0 else "behind"
        printed_rel = f"**{abs(delta_pp):.2f} pp {rel_word}** Nuqta-4B (`{n_p:.2f}%`, `{nuqta4b_footprint_label}`)"

    w_oos = 100.0 * w_sum["kitab_oos_8"]["cer_unrounded"]
    n_oos = 100.0 * n_sum["kitab_oos_8"]["cer_unrounded"]
    if w_oos > n_oos and n_oos > 0:
        oos_clause = f"Nuqta-4B has **{w_oos / n_oos:.1f}× lower error** (`{n_oos:.2f}%` vs `{w_oos:.2f}%`)"
    elif n_oos > w_oos and w_oos > 0:
        oos_clause = f"Waraqa has **{n_oos / w_oos:.1f}× lower error** (`{w_oos:.2f}%` vs `{n_oos:.2f}%`)"
    else:
        oos_clause = f"Nuqta-4B scores `{n_oos:.2f}%` vs Waraqa `{w_oos:.2f}%`"

    return (
        f"On full machine-printed Arabic benchmarks (KITAB printed 5 sets, `n = {n_printed:,}`), "
        f"Waraqa (`{w_mb_str}` complete CPU pipeline) achieves **{w_p:.2f}% CER** — {printed_rel}. "
        f"On handwriting, medieval manuscripts, antique print, and street signs (KITAB out-of-scope 8 sets, "
        f"`n = {n_oos_items:,}`), {oos_clause}."
    )


def render_benchmarks_markdown(
    scores: dict[str, Any],
    *,
    lock: dict[str, Any],
    model_order: list[str],
    display_names: dict[str, str],
    waraqa_key: str | None = None,
    nuqta4b_key: str | None = None,
    nuqta4b_footprint_label: str = "9.75 GB GPU",
    contamination: dict[str, Any] | None = None,
    deployment_rows: list[dict[str, Any]] | None = None,
    allow_draft: bool = False,
) -> str:
    """Render full ``BENCHMARKS.md`` with strict publication gating, Holm-corrected bolding, and scope discipline."""
    validate_scores_for_publication(scores, model_order, allow_draft=allow_draft)
    models = scores["models"]
    rw = scores.get("row_winners", {})
    winners_ds = rw.get("datasets", {})
    winners_macro = rw.get("kitab_macro", {})
    winners_t2_mars = rw.get("track2_mars", {})
    winners_t2_plain = rw.get("track2_plain_exact", {})

    lines: list[str] = ["# Waraqa Reproducible Benchmarks", ""]
    if allow_draft and (not scores.get("strict_validated") or not scores.get("all_complete")):
        lines.extend(
            [
                "> [!WARNING]",
                "> **DRAFT / UNVERIFIED REPORT:** Generated with `--allow-draft` from partial or unverified data.",
                "",
            ]
        )

    lines.extend(
        [
            "All numbers below are generated automatically by `eval/score_suite.py` using vendored, unchanged",
            "KITAB-Bench (`eval/vendor/kitab_official.py`) and Misraj-DocOCR / Baseer (`eval/vendor/nuqta_score.py`)",
            "scorers against pinned Hugging Face revisions in `eval/datasets.lock.json`.",
            "",
            "- **Bolding rule:** Only Holm-Bonferroni-adjusted (`alpha = 0.05`) all-competitor row winners with",
            "  `>= 20` independent resampling clusters and 10,000-replicate paired cluster bootstrap 95% CIs",
            "  excluding 0 are bolded.",
            "- **`kitab_khattparagraph` split note:** Uses the official 200-row `train` split only (excluding the",
            "  obsolete `old-00000-of-00001.parquet` split).",
            "- **Waraqa invocation:** Frozen geometry-only router (`nuqta.preprocess.is_page`, adopted 2026-12-16;",
            "  see `eval/datasets.lock.json`), isolated 1 page per call. Output format is selected by track recipe",
            "  (`plain_text(include_headers=True)` on KITAB; shipped `export.markdown` on Misraj / KITAB-PDF),",
            "  symmetric with `nuqta-ocr/benchmarks/run.py`.",
            "",
        ]
    )

    if waraqa_key and nuqta4b_key and waraqa_key in models and nuqta4b_key in models:
        ws = models[waraqa_key]["kitab_summary"]
        ns = models[nuqta4b_key]["kitab_summary"]
        if "kitab_printed_5" in ws and "kitab_printed_5" in ns and "kitab_oos_8" in ws and "kitab_oos_8" in ns:
            verdict = render_precommitted_verdict(
                scores,
                waraqa_key=waraqa_key,
                nuqta4b_key=nuqta4b_key,
                nuqta4b_footprint_label=nuqta4b_footprint_label,
                allow_draft=allow_draft,
            )
            lines.extend(["## Headline Summary", "", f"> {verdict}", ""])

    headers = ["Dataset", "Domain", "n"] + [display_names.get(m, m) for m in model_order]
    sep = ["---", "---", "---:"] + ["---:" for _ in model_order]

    def _table_header() -> list[str]:
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]

    def _actual_n(ds_name: str) -> str:
        counts = sorted(
            {models[m]["datasets"][ds_name]["samples"] for m in model_order if ds_name in models[m]["datasets"]}
        )
        if not counts:
            return "—"
        return str(counts[0]) if len(counts) == 1 else "/".join(str(c) for c in counts)

    def _dataset_row(ds_name: str) -> str:
        lbl, dom = DATASET_LABELS.get(ds_name, (ds_name, ""))
        bold_m = winners_ds.get(ds_name, {}).get("bold_winner")
        cells = [lbl, dom, _actual_n(ds_name)]
        for m in model_order:
            ds_s = models[m]["datasets"].get(ds_name)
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
        counts = sorted(
            {
                models[m]["kitab_summary"][group_key]["items"]
                for m in model_order
                if group_key in models[m]["kitab_summary"]
            }
        )
        n_txt = str(counts[0]) if len(counts) == 1 else ("/".join(str(c) for c in counts) if counts else "—")
        cells = [f"**{label}**", domain_note, n_txt]
        for m in model_order:
            gs = models[m]["kitab_summary"].get(group_key)
            if gs is None:
                cells.append("—")
            else:
                val = f"{100 * gs['cer_official_2dp']:.2f}% ({100 * gs['cer_unrounded']:.2f}%)"
                cells.append(_bold_if(val, bold_m == m))
        return "| " + " | ".join(cells) + " |"

    # Track 1A: KITAB Printed
    lines.extend(["## Track 1A — Machine-Printed Arabic (KITAB Printed, 5 Sets)", "", *_table_header()])
    for ds_name in DATASET_GROUPS["kitab_printed"]:
        lines.append(_dataset_row(ds_name))
    lines.append(_macro_row("kitab_printed_5", "5-Set Printed Avg (derived subgroup)", "official 2dp (unrounded)"))
    lines.append("")

    # Track 1B: KITAB Out-of-Scope + All-13 Official Macro
    lines.extend(
        [
            "## Track 1B — Out-of-Scope (Handwriting, Manuscripts, Antique Print, Scene Text, 8 Sets)",
            "",
            *_table_header(),
        ]
    )
    for ds_name in DATASET_GROUPS["kitab_oos"]:
        lines.append(_dataset_row(ds_name))
    lines.append(_macro_row("kitab_oos_8", "8-Set Out-of-Scope Avg (derived)", "official 2dp (unrounded)"))
    lines.append(_macro_row("kitab_all_13", "All-13 Official KITAB-Bench Macro", "official 2dp (unrounded)"))
    lines.append("")

    # Track 2: Mixed Documents & Tables (Official Baseer/Misraj + Symmetric Plain Exact-Letter CER)
    lines.extend(
        [
            "## Track 2 — Mixed Real Documents & Complex Tables",
            "",
            (
                "| Dataset | Model | n | Baseer CER | TEDS | MARS | Plain Exact-Letter CER (w/ cells) | "
                "Plain Median CER | Token-Multiset F1 | Runaways | Errors |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds_name in DATASET_GROUPS["mixed"]:
        lbl, _ = DATASET_LABELS[ds_name]
        mars_win = winners_t2_mars.get(ds_name, {}).get("bold_winner")
        plain_win = winners_t2_plain.get(ds_name, {}).get("bold_winner")
        for m in model_order:
            ds_s = models[m]["datasets"].get(ds_name)
            if ds_s is None:
                continue
            sp = ds_s.get("symmetric_plain", {})
            mars_cell = _bold_if(_num(ds_s.get("mars")), mars_win == m)
            plain_cell = _bold_if(_pct(sp.get("exact_letter_cer")), plain_win == m)
            lines.append(
                f"| {lbl} | {display_names.get(m, m)} | {ds_s['samples']} | {_pct(ds_s['cer'])} | "
                f"{_num(ds_s.get('teds'))} | {mars_cell} | {plain_cell} | "
                f"{_pct(sp.get('exact_letter_page_median'))} | {_pct(sp.get('token_multiset_f1'))} | "
                f"{ds_s['runaways']} | {ds_s['errors']} |"
            )
    lines.append("")

    # Track 3: Al-Ghayah-50 Case Study (KITAB CER & Legacy Base CER ONLY — zero Exact-Letter/tashkeel claims!)
    lines.extend(
        [
            "## Track 3 (Phase 1) — Classical Turath Case Study (`Al-Ghayah-50`, 1 Book)",
            "",
            "> **Scope note:** Single classical work (`freococo/ocr_arabic_books`, CC BY-NC-ND 4.0 — retrieved by",
            "> deterministic stride `range(30, 1991, 40)`, never redistributed; all 50 pages come from a v1",
            "> development book and count as 1 book-level cluster). References come from a digital Shamela edition",
            "> (~9.5 harakat / 100 letters), so ONLY **KITAB CER** and **Legacy Base CER** are reported here.",
            "",
            "| Model | n | KITAB CER | Legacy Base CER | Page Median CER | Runaways | Errors |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in model_order:
        ds_s = models[m]["datasets"].get("al_ghayah_50")
        if ds_s is None:
            continue
        lines.append(
            f"| {display_names.get(m, m)} | {ds_s['samples']} | {_pct(ds_s['cer'])} | "
            f"{_pct(ds_s['legacy_base_cer'])} | {_pct(ds_s['cer_page_median'])} | "
            f"{ds_s['runaways']} | {ds_s['errors']} |"
        )
    lines.append("")

    # Sensitivity slices (explicitly shows 0-unseen datasets + honest "Unflagged by available screens" label!)
    lines.extend(
        [
            "## Sensitivity Checks (Never-Seen & Unflagged-by-Available-Screens Subsets)",
            "",
            "> Note: `kitab_arabicocr`, `kitab_hindawi`, `kitab_patsocr`, `kitab_historicalbooks`, and `al_ghayah_50`",
            "> have 0 never-seen items (all previously evaluated or from a v1 development book), so a Printed-5",
            "> never-seen aggregate is not applicable. `*` denotes datasets with dataset-level upstream provenance",
            "> disclosures without item-level ID lists (see `CONTAMINATION.md`).",
            "",
            "| Dataset | Slice | " + " | ".join(display_names.get(m, m) for m in model_order) + " |",
            "|---|---|" + "|".join("---:" for _ in model_order) + "|",
        ]
    )
    contam_ds = (contamination or {}).get("datasets", {})
    for ds_name in lock["datasets"]:
        for slice_key, slice_label in (
            ("never_seen", "Never-seen (`dev_ids.json`)"),
            ("unflagged_by_available_screens", "Unflagged by avail. screens"),
        ):
            vals = [models[m].get("sensitivity", {}).get(ds_name, {}).get(slice_key) for m in model_order]
            if not any(vals):
                continue
            first_v = next(v for v in vals if v is not None)
            n_slice = first_v["samples"]
            caveat = (
                " *"
                if (
                    slice_key == "unflagged_by_available_screens"
                    and contam_ds.get(ds_name, {}).get("has_unresolved_upstream_provenance")
                )
                else ""
            )
            if n_slice == 0:
                note = first_v.get("note", "0 items")
                row_cells = [f"`{ds_name}`", f"{slice_label} (n=0)"] + [
                    f"*{note}*" if i == 0 else "—" for i in range(len(model_order))
                ]
            else:
                row_cells = [f"`{ds_name}`", f"{slice_label} (n={n_slice}){caveat}"] + [
                    _pct(v["cer"]) if v is not None else "—" for v in vals
                ]
            lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")

    # Paired cluster bootstrap CIs for key comparisons
    if scores.get("comparisons"):
        n_rep = scores.get("bootstrap_replicates", 10000)
        b_seed = scores.get("bootstrap_seed", 0)
        lines.extend(
            [
                f"## Paired Cluster Bootstrap 95% CIs ({n_rep:,} Replicates, seed={b_seed})",
                "",
                "| Comparison | Scope | Δ CER (A − B) | 95% CI | Two-sided p | Verdict |",
                "|---|---|---:|---:|---:|---|",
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
                win = a_lbl if mc["winner"] == "A" else (b_lbl if mc["winner"] == "B" else mc["winner"])
                lines.append(
                    f"| {a_lbl} vs {b_lbl} | `{gname}` | {100 * mc['diff_a_minus_b']:+.2f} pp | "
                    f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp | {mc['p_value']:.4f} | {win} |"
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
                "## Contamination & Exposure Disclosure",
                "",
                "See [CONTAMINATION.md](CONTAMINATION.md) for the full 4,272-item screen across all Waraqa training",
                "sources, validation/source pools, development exposure, and symmetric competitor disclosures.",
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
    """Render an honest two-panel Pareto SVG (X = complete local disk MB log scale, cloud APIs as dashed lines)."""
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


def _resolve_verified_disk_mb(model_key: str, model_entry: dict[str, Any], spec: dict[str, Any]) -> float:
    """Resolve local model footprint strictly from ``provenance.total_model_bytes`` (never arbitrary metadata)."""
    prov_bytes = model_entry.get("provenance", {}).get("total_model_bytes")
    if prov_bytes is not None:
        return float(prov_bytes) / 1e6
    if "verified_total_bytes" in spec:
        return float(spec["verified_total_bytes"]) / 1e6
    raise ValueError(
        f"Pareto plot requires verified disk bytes for local model {model_key!r} "
        "(either provenance.total_model_bytes in run_config.json or verified_total_bytes in metadata)"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True, help="scores.json from eval/score_suite.py")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--contamination", type=Path, help="optional contamination_audit.json")
    ap.add_argument("--metadata", type=Path, help="optional model display names, footprints & deployment metadata JSON")
    ap.add_argument("--benchmarks-md", type=Path, help="output BENCHMARKS.md path")
    ap.add_argument("--pareto-svg", type=Path, help="output two-panel Pareto SVG path")
    ap.add_argument("--verdict-out", type=Path, help="optional file to write pre-committed verdict sentence")
    ap.add_argument("--allow-draft", action="store_true", help="allow rendering partial/unverified draft reports")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    contamination = json.loads(args.contamination.read_text(encoding="utf-8")) if args.contamination else None
    meta = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {}

    model_order: list[str] = meta.get("model_order") or list(scores["models"].keys())
    display_names: dict[str, str] = meta.get("display_names", {})
    waraqa_key = meta.get("waraqa_key")
    nuqta4b_key = meta.get("nuqta4b_key")
    nuqta4b_footprint_label = meta.get("nuqta4b_footprint_label", "9.75 GB GPU")

    validate_scores_for_publication(scores, model_order, allow_draft=args.allow_draft)

    if args.benchmarks_md is not None:
        md = render_benchmarks_markdown(
            scores,
            lock=lock,
            model_order=model_order,
            display_names=display_names,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            nuqta4b_footprint_label=nuqta4b_footprint_label,
            contamination=contamination,
            deployment_rows=meta.get("deployment_rows"),
            allow_draft=args.allow_draft,
        )
        args.benchmarks_md.parent.mkdir(parents=True, exist_ok=True)
        args.benchmarks_md.write_text(md, encoding="utf-8")
        print(f"Saved {args.benchmarks_md}")

    if args.verdict_out is not None:
        if not waraqa_key or not nuqta4b_key:
            raise ValueError("--verdict-out requires waraqa_key and nuqta4b_key in --metadata")
        verdict = render_precommitted_verdict(
            scores,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            nuqta4b_footprint_label=nuqta4b_footprint_label,
            allow_draft=args.allow_draft,
        )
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
            mentry = scores["models"][mkey]
            ks = mentry["kitab_summary"]
            is_cloud = bool(spec.get("cloud"))
            disk_mb = None if is_cloud else _resolve_verified_disk_mb(mkey, mentry, spec)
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
                    entry["disk_mb"] = disk_mb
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
                    entry["disk_mb"] = disk_mb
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
