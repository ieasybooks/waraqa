"""Render publication-ready benchmark reports, verdict blocks, and two-panel Pareto SVG strictly from verified JSONs.

Design invariants:
  - Publication gate: REFUSES to render publication reports unless ``scores.json`` is strictly
    validated, complete, uses ``with_teds=True`` and ``>= 10,000`` bootstrap replicates, matches
    the current ``datasets.lock.json`` digest, includes every displayed model in ``row_winners``,
    uses primary ``hyp`` fields only (rejecting diagnostic fields), and carries verified clean
    ``run_config.json`` provenance (``fresh_run`` or ``verified_archival``) for every displayed model
    (unless ``--allow-draft`` is passed, which unconditionally stamps a DRAFT banner on BOTH
    Markdown and Pareto SVG whenever any gate check fails).
  - Zero hardcoded numbers or hand-written local footprints: table counts come from actual scored
    samples, and local disk footprints are read strictly from ``provenance.total_model_bytes``.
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

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock, sha256_file  # noqa: E402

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

MIN_PUBLICATION_BOOTSTRAP_REPLICATES = 10_000


def _pct(val: float | None, dp: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{100.0 * val:.{dp}f}%"


def _num(val: float | None, dp: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    return f"{val:.{dp}f}"


def _format_disk_bytes(n_bytes: int | float) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.2f} GB"
    return f"{n_bytes / 1e6:.1f} MB"


def _bold_if(text: str, is_winner: bool) -> str:
    return f"**{text}**" if is_winner else text


def publication_gate_failures(
    scores: dict[str, Any],
    model_order: list[str],
    *,
    lock_sha: str | None = None,
    contamination_sha: str | None = None,
) -> list[str]:
    """Return every publication-gate violation for ``scores`` and ``model_order`` (empty list = clean)."""
    failures: list[str] = []
    if not scores.get("strict_validated"):
        failures.append("scores.json was produced with --allow-partial (not strict)")
    if not scores.get("all_complete"):
        failures.append("one or more datasets in scores.json are incomplete")
    if scores.get("with_teds") is not True:
        failures.append("scores.json was produced with --no-teds (with_teds must be true)")
    n_rep = int(scores.get("bootstrap_replicates") or 0)
    if n_rep < MIN_PUBLICATION_BOOTSTRAP_REPLICATES:
        failures.append(
            f"bootstrap_replicates={n_rep} is below publication minimum {MIN_PUBLICATION_BOOTSTRAP_REPLICATES}"
        )
    if lock_sha is not None and str(scores.get("lock_sha256") or "").strip().lower() != lock_sha.strip().lower():
        failures.append(f"scores.json lock_sha256={scores.get('lock_sha256')!r} != current lock {lock_sha!r}")

    models = scores.get("models", {})
    hl_models = set(scores.get("row_winners", {}).get("headline_models") or [])
    has_unflagged_slices = False
    for m in model_order:
        if m not in models:
            failures.append(f"requested model {m!r} missing from scores.json")
            continue
        me = models[m]
        hfield = me.get("hyp_field", "hyp")
        if hfield != "hyp" or me.get("diagnostic_hyp_field"):
            failures.append(f"model {m!r} uses non-primary hyp_field={hfield!r} (diagnostic only)")
        prov = me.get("provenance", {})
        if not prov.get("has_run_config"):
            failures.append(f"model {m!r} lacks verified run_config.json provenance")
        else:
            pkind = prov.get("provenance_kind")
            if pkind not in ("fresh_run", "verified_archival"):
                failures.append(f"model {m!r} provenance_kind={pkind!r} not in {{'fresh_run','verified_archival'}}")
            if pkind == "verified_archival" and (
                not prov.get("source_files_sha256") or prov.get("archival_hashes_verified") is not True
            ):
                failures.append(f"model {m!r} verified_archival provenance lacks verified source_files_sha256")
            if prov.get("status") != "complete":
                failures.append(f"model {m!r} run_config status={prov.get('status')!r}")
            if prov.get("diagnostic_override"):
                failures.append(f"model {m!r} used a diagnostic_override")
            if prov.get("git_dirty") is True:
                failures.append(f"model {m!r} was run on a dirty git working tree (git_dirty=true)")
            if prov.get("lock_matches") is not True:
                failures.append(f"model {m!r} run_config lock_sha256 does not match scored lock")
        if m not in hl_models:
            failures.append(f"displayed model {m!r} excluded from row_winners.headline_models")
        for ds_sens in me.get("sensitivity", {}).values():
            if any(k.startswith("unflagged_") for k in ds_sens):
                has_unflagged_slices = True

    scored_contam_sha = scores.get("contamination_sha256")
    if (scored_contam_sha or has_unflagged_slices) and (
        not contamination_sha or not scored_contam_sha or contamination_sha.lower() != str(scored_contam_sha).lower()
    ):
        failures.append(
            "contamination audit mismatch/missing: render requires --contamination matching scores.json "
            f"contamination_sha256={scored_contam_sha!r} (got {contamination_sha!r})"
        )
    return failures


def validate_scores_for_publication(
    scores: dict[str, Any],
    model_order: list[str],
    *,
    lock_sha: str | None = None,
    contamination_sha: str | None = None,
    allow_draft: bool = False,
) -> list[str]:
    """Refuse publication rendering unless every gate check passes; returns gate failures under ``allow_draft``."""
    models = scores.get("models", {})
    for m in model_order:
        if m not in models:
            raise ValueError(f"refusing render: requested model {m!r} missing from scores.json")
    failures = publication_gate_failures(
        scores,
        model_order,
        lock_sha=lock_sha,
        contamination_sha=contamination_sha,
    )
    if failures and not allow_draft:
        raise ValueError("refusing publication render: " + "; ".join(failures))
    return failures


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
    nuqta4b_hardware_label: str = "GPU",
    lock_sha: str | None = None,
    contamination_sha: str | None = None,
    allow_draft: bool = False,
) -> str:
    """Fill the pre-committed README verdict sentence strictly from measured KITAB Printed-5 & OOS-8 numbers + CIs."""
    failures = validate_scores_for_publication(
        scores,
        [waraqa_key, nuqta4b_key],
        lock_sha=lock_sha,
        contamination_sha=contamination_sha,
        allow_draft=allow_draft,
    )
    models = scores["models"]
    w_sum = models[waraqa_key]["kitab_summary"]
    n_sum = models[nuqta4b_key]["kitab_summary"]
    for g in ("kitab_printed_5", "kitab_oos_8"):
        if g not in w_sum or g not in n_sum:
            raise KeyError(f"verdict requires full {g} scores for both {waraqa_key!r} and {nuqta4b_key!r}")

    w_bytes = models[waraqa_key].get("provenance", {}).get("total_model_bytes")
    if not w_bytes:
        raise ValueError(f"verdict requires verified provenance.total_model_bytes for {waraqa_key!r}")
    n_bytes = models[nuqta4b_key].get("provenance", {}).get("total_model_bytes")
    if not n_bytes:
        raise ValueError(f"verdict requires verified provenance.total_model_bytes for {nuqta4b_key!r}")
    w_mb_str = _format_disk_bytes(w_bytes)
    n_fp_str = f"{_format_disk_bytes(n_bytes)} {nuqta4b_hardware_label}".strip()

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
                f"**statistically tied with** Nuqta-4B (`{n_p:.2f}%`, `{n_fp_str}`; Δ = `{delta_pp:+.2f} pp`, {ci_txt})"
            )
        else:
            rel_word = "ahead of" if delta_pp < 0 else "behind"
            printed_rel = f"**{abs(delta_pp):.2f} pp {rel_word}** Nuqta-4B (`{n_p:.2f}%`, `{n_fp_str}`; {ci_txt})"
    else:
        rel_word = "ahead of" if delta_pp < 0 else "behind"
        printed_rel = f"**{abs(delta_pp):.2f} pp {rel_word}** Nuqta-4B (`{n_p:.2f}%`, `{n_fp_str}`)"

    w_oos = 100.0 * w_sum["kitab_oos_8"]["cer_unrounded"]
    n_oos = 100.0 * n_sum["kitab_oos_8"]["cer_unrounded"]
    o_comp = _find_macro_comparison(scores, waraqa_key, nuqta4b_key, "kitab_oos_8")
    oos_ci_suffix = ""
    if o_comp is not None and o_comp.get("ci_reliable"):
        o_lo, o_hi = o_comp["ci95"]
        oos_ci_suffix = f"; Δ = `{w_oos - n_oos:+.2f} pp`, 95% CI [{100 * o_lo:+.2f}, {100 * o_hi:+.2f}] pp"
    if w_oos > n_oos and n_oos > 0:
        oos_clause = (
            f"Nuqta-4B has **{w_oos / n_oos:.1f}× lower error** (`{n_oos:.2f}%` vs `{w_oos:.2f}%`{oos_ci_suffix})"
        )
    elif n_oos > w_oos and w_oos > 0:
        oos_clause = (
            f"Waraqa has **{n_oos / w_oos:.1f}× lower error** (`{w_oos:.2f}%` vs `{n_oos:.2f}%`{oos_ci_suffix})"
        )
    else:
        oos_clause = f"Nuqta-4B scores `{n_oos:.2f}%` vs Waraqa `{w_oos:.2f}%`{oos_ci_suffix}"

    prefix = "**[DRAFT / UNVERIFIED]** " if failures else ""
    return (
        f"{prefix}On full machine-printed Arabic benchmarks (KITAB printed 5 sets, `n = {n_printed:,}`), "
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
    nuqta4b_hardware_label: str = "GPU",
    contamination: dict[str, Any] | None = None,
    contamination_sha: str | None = None,
    deployment_rows: list[dict[str, Any]] | None = None,
    appendix_scores: list[tuple[str, dict[str, Any]]] | None = None,
    lock_sha: str | None = None,
    extra_gate_failures: list[str] | None = None,
    allow_draft: bool = False,
) -> str:
    """Render full ``BENCHMARKS.md`` with strict publication gating, Holm-corrected bolding, and scope discipline."""
    gate_failures = list(
        validate_scores_for_publication(
            scores,
            model_order,
            lock_sha=lock_sha,
            contamination_sha=contamination_sha,
            allow_draft=allow_draft,
        )
    )
    if extra_gate_failures:
        for msg in extra_gate_failures:
            if msg not in gate_failures:
                gate_failures.append(msg)
    models = scores["models"]
    rw = scores.get("row_winners", {})
    winners_ds = rw.get("datasets", {})
    winners_macro = rw.get("kitab_macro", {})
    winners_t2_mars = rw.get("track2_mars", {})
    winners_t2_plain = rw.get("track2_plain_exact", {})
    n_rep = int(scores.get("bootstrap_replicates") or 0)
    b_seed = scores.get("bootstrap_seed", 0)

    lines: list[str] = ["# Waraqa Reproducible Benchmarks", ""]
    if gate_failures:
        lines.extend(
            [
                "> [!WARNING]",
                "> **DRAFT / UNVERIFIED REPORT:** Generated with `--allow-draft`; failed publication checks:",
                *(f"> - {msg}" for msg in gate_failures),
                "",
            ]
        )

    lines.extend(
        [
            "All numbers below are generated automatically by `eval/score_suite.py` using vendored, unchanged",
            "KITAB-Bench (`eval/vendor/kitab_official.py`) and Misraj-DocOCR / Baseer (`eval/vendor/nuqta_score.py`)",
            "scorers against pinned Hugging Face revisions in `eval/datasets.lock.json`.",
            "",
            "- **Bolding rule:** Only Holm-Bonferroni-adjusted (`alpha = 0.05`) all-competitor row winners across the",
            f"  full powered hypothesis family with `>= 20` independent resampling clusters and {n_rep:,}-replicate",
            f"  paired cluster bootstrap 95% CIs (seed={b_seed}) excluding 0 are bolded.",
            "- **`kitab_khattparagraph` split note:** Uses the official 200-row `train` split only (excluding the",
            "  obsolete `old-00000-of-00001.parquet` split).",
            "- **Waraqa invocation & disclosures:** Frozen geometry-only router (`nuqta.preprocess.is_page`, adopted",
            "  2026-12-16; see `eval/datasets.lock.json`), isolated 1 page per call. Output format follows track",
            "  recipe (`plain_text(include_headers=True)` on KITAB; verbatim shipped `export.markdown` on Misraj /",
            "  KITAB-PDF), symmetric with `nuqta-ocr/benchmarks/run.py`. Under the frozen router, 1/400 Misraj",
            "  items (`train-00000-of-00002:198`, 1600×531, aspect 3.01) routes to the line branch; fixed-mode and",
            "  header/table serialization ablations appear in the Appendix.",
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
                nuqta4b_hardware_label=nuqta4b_hardware_label,
                lock_sha=lock_sha,
                contamination_sha=contamination_sha,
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
            "> Note: `dev_ids.json` applies to Waraqa v1 only (`exact_normalized_reference_duplicates` grouping).",
            "> `kitab_arabicocr`, `kitab_hindawi`, `kitab_patsocr`, `kitab_historicalbooks`, and `al_ghayah_50`",
            "> have 0 never-seen items, so a Printed-5 never-seen aggregate is not applicable. `*` denotes",
            "> datasets with unresolved training-source provenance (for Nuqta or Waraqa); `†` denotes disclosed",
            "> Nuqta dev-panel / checkpoint-selection exposure (see `CONTAMINATION.md`).",
            "",
            "| Dataset | Slice | " + " | ".join(display_names.get(m, m) for m in model_order) + " |",
            "|---|---|" + "|".join("---:" for _ in model_order) + "|",
        ]
    )
    contam_ds = (contamination or {}).get("datasets", {})
    for ds_name in lock["datasets"]:
        c_info = contam_ds.get(ds_name, {})
        for slice_key, slice_label in (
            ("never_seen", "Never-seen (`dev_ids.json`)"),
            ("unflagged_by_available_screens", "Unflagged by avail. screens"),
            ("unflagged_incl_short_substrings", "Unflagged incl. short (<50ch) substrings (weaker)"),
        ):
            vals = [models[m].get("sensitivity", {}).get(ds_name, {}).get(slice_key) for m in model_order]
            if not any(vals):
                continue
            first_v = next(v for v in vals if v is not None)
            n_slice = first_v["samples"]
            marks = ""
            if slice_key in ("unflagged_by_available_screens", "unflagged_incl_short_substrings"):
                if c_info.get("has_unresolved_provenance") or c_info.get("has_unresolved_upstream_provenance"):
                    marks += " *"
                if c_info.get("has_dev_panel_disclosure"):
                    marks += " †"
            if n_slice == 0:
                note = first_v.get("note", "0 items")
                row_cells = [f"`{ds_name}`", f"{slice_label} (n=0){marks}"] + [
                    f"*{note}*" if i == 0 else "—" for i in range(len(model_order))
                ]
            else:
                row_cells = [f"`{ds_name}`", f"{slice_label} (n={n_slice}){marks}"] + [
                    _pct(v["cer"]) if v is not None else "—" for v in vals
                ]
            lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")

    # Paired cluster bootstrap CIs for displayed models ONLY (never leak unvalidated/excluded models!)
    displayed_set = set(model_order)
    displayed_comps = [
        comp
        for comp in (scores.get("comparisons") or {}).values()
        if comp.get("model_a") in displayed_set and comp.get("model_b") in displayed_set
    ]
    if displayed_comps:
        lines.extend(
            [
                f"## Paired Cluster Bootstrap 95% CIs ({n_rep:,} Replicates, seed={b_seed})",
                "",
                "| Comparison | Scope | Δ CER (A − B) | 95% CI | Two-sided p | Verdict |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        matched_rows: list[str] = []
        for comp in displayed_comps:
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
            for ds_name, ds_comp in comp.get("datasets", {}).items():
                mok = ds_comp.get("matched_successful_only")
                if mok is not None:
                    matched_rows.append(
                        f"| {a_lbl} vs {b_lbl} | `{ds_name}` | "
                        f"{mok['matched_ok_items']}/{mok['total_shared_items']} | "
                        f"{mok['errors_a']} / {mok['errors_b']} | "
                        f"{mok.get('refusals_a', 0)} / {mok.get('refusals_b', 0)} | "
                        f"{mok.get('partial_errors_a', 0)} / {mok.get('partial_errors_b', 0)} | "
                        f"{_pct(mok['cer_a'])} | {_pct(mok['cer_b'])} |"
                    )
        lines.append("")

        if matched_rows:
            lines.extend(
                [
                    "### Matched Successful-Only Comparisons (Excluding Complete Failures & Empty Refusals)",
                    "",
                    "> Excludes complete errors (`<<ERROR...>>` or blank error rows) and empty safety/recitation",
                    "> refusals; usable non-empty partial-error outputs remain included and are counted under",
                    "> `Partial Err`.",
                    "",
                    (
                        "| Comparison | Dataset | Matched OK | Errors (A / B) | Refusals (A / B) | "
                        "Partial Err (A / B) | CER A (OK) | CER B (OK) |"
                    ),
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                    *matched_rows,
                    "",
                ]
            )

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

    if appendix_scores:
        lines.extend(
            [
                "## Appendix — Fixed-Mode, Quantization & Serialization Diagnostics (Non-Headline)",
                "",
                "> Diagnostic-only runs (`--force-mode`, INT8 quantization, or alternative serialization fields).",
                "> Excluded from headline Holm-Bonferroni bolding and main comparison tables.",
                "",
                "| Diagnostic Run | Dataset | n | CER | TEDS | MARS | Plain Exact-Letter CER |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for app_label, app_json in appendix_scores:
            for m_key, m_val in app_json.get("models", {}).items():
                run_name = f"{app_label} (`{m_key}`)" if len(app_json.get("models", {})) > 1 else app_label
                for ds_name, ds_s in m_val.get("datasets", {}).items():
                    sp = ds_s.get("symmetric_plain", {})
                    lines.append(
                        f"| {run_name} | `{ds_name}` | {ds_s['samples']} | {_pct(ds_s['cer'])} | "
                        f"{_num(ds_s.get('teds'))} | {_num(ds_s.get('mars'))} | "
                        f"{_pct(sp.get('exact_letter_cer'))} |"
                    )
        lines.append("")

    if contamination is not None:
        n_aud = int(
            contamination.get(
                "audited_total_items",
                sum(v.get("total_items", 0) for v in contamination.get("datasets", {}).values()),
            )
        )
        lines.extend(
            [
                "## Contamination & Exposure Disclosure",
                "",
                f"See [CONTAMINATION.md](CONTAMINATION.md) for the full {n_aud:,}-item screen across all Waraqa",
                "training sources, validation/source pools, Hindawi book provenance, development exposure, and",
                "symmetric competitor disclosures.",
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
    n_printed: int | None = None,
    n_all13: int | None = None,
    title: str = "Waraqa Accuracy vs. Complete Local Disk Footprint",
    draft_banner: str | None = None,
) -> str:
    """Render an honest two-panel Pareto SVG (X = complete local disk MB log scale, cloud APIs as dashed lines)."""
    w = 1120
    banner_h = 32 if draft_banner else 0
    h = 480 + banner_h
    p_lbl = f"Printed Arabic (KITAB 5 sets, n = {n_printed:,})" if n_printed else "Printed Arabic (KITAB 5 sets)"
    a_lbl = f"All-13 Official KITAB-Bench Macro (n = {n_all13:,})" if n_all13 else "All-13 Official KITAB-Bench Macro"
    panels = [
        (p_lbl, points_printed, cloud_refs_printed, 70, 520),
        (a_lbl, points_all13, cloud_refs_all13, 600, 1050),
    ]
    top_y, bot_y = 85 + banner_h, 395 + banner_h
    min_mb, max_mb = 10.0, 20000.0
    log_min, log_max = math.log10(min_mb), math.log10(max_mb)

    def x_pos(mb: float, x0: float, x1: float) -> float:
        t = (math.log10(max(min_mb, min(max_mb, mb))) - log_min) / (log_max - log_min)
        return x0 + t * (x1 - x0)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#ffffff">',
    ]
    if draft_banner:
        svg.append(f'<rect x="0" y="0" width="{w}" height="{banner_h}" fill="#fef3c7" stroke="#f59e0b"/>')
        svg.append(
            f'<text x="{w / 2}" y="21" text-anchor="middle" font-size="12.5" font-weight="700" '
            f'fill="#92400e">{html.escape(draft_banner)}</text>'
        )
    svg.extend(
        [
            (
                f'<text x="{w / 2}" y="{34 + banner_h}" text-anchor="middle" font-size="18" font-weight="700" '
                f'fill="#111827">{html.escape(title)}</text>'
            ),
            (
                f'<text x="{w / 2}" y="{54 + banner_h}" text-anchor="middle" font-size="12" fill="#4b5563">'
                "Lower CER and smaller footprint are better · Cloud APIs shown as dashed horizontal lines "
                "(no local footprint)</text>"
            ),
        ]
    )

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


def _resolve_verified_disk_mb(model_key: str, model_entry: dict[str, Any]) -> float:
    """Resolve local model footprint strictly from ``provenance.total_model_bytes`` (no hand-written fallback)."""
    prov_bytes = model_entry.get("provenance", {}).get("total_model_bytes")
    if prov_bytes is not None and float(prov_bytes) > 0:
        return float(prov_bytes) / 1e6
    raise ValueError(
        f"Pareto plot requires verified provenance.total_model_bytes in run_config.json for local model {model_key!r}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True, help="scores.json from eval/score_suite.py")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--contamination", type=Path, help="optional contamination_audit.json")
    ap.add_argument("--metadata", type=Path, help="optional model display names, footprints & deployment metadata JSON")
    ap.add_argument(
        "--appendix-scores",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="optional non-headline diagnostic scores JSON(s) rendered in the Appendix section",
    )
    ap.add_argument("--benchmarks-md", type=Path, help="output BENCHMARKS.md path")
    ap.add_argument("--pareto-svg", type=Path, help="output two-panel Pareto SVG path")
    ap.add_argument("--verdict-out", type=Path, help="optional file to write pre-committed verdict sentence")
    ap.add_argument("--allow-draft", action="store_true", help="allow rendering partial/unverified draft reports")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    lock_sha = sha256_file(args.lock)
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    contamination = json.loads(args.contamination.read_text(encoding="utf-8")) if args.contamination else None
    contamination_sha = sha256_file(args.contamination) if args.contamination and args.contamination.is_file() else None
    meta = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {}

    appendix_loaded: list[tuple[str, dict[str, Any]]] = []
    for item in args.appendix_scores:
        if "=" not in item:
            ap.error(f"--appendix-scores expects LABEL=PATH, got {item!r}")
        lbl, p_str = item.split("=", 1)
        appendix_loaded.append((lbl, json.loads(Path(p_str).read_text(encoding="utf-8"))))

    model_order: list[str] = meta.get("model_order") or list(scores["models"].keys())
    display_names: dict[str, str] = meta.get("display_names", {})
    waraqa_key = meta.get("waraqa_key")
    nuqta4b_key = meta.get("nuqta4b_key")
    nuqta4b_hardware_label = meta.get("nuqta4b_hardware_label", "GPU")
    footprints: dict[str, dict[str, Any]] = meta.get("pareto_models", {})

    # Validate EVERY model across tables, embedded/standalone verdicts, and Pareto SVG before writing any file!
    all_displayed: list[str] = list(model_order)
    if args.verdict_out is not None or (args.benchmarks_md is not None and waraqa_key and nuqta4b_key):
        for vk in (waraqa_key, nuqta4b_key):
            if vk and vk not in all_displayed:
                all_displayed.append(vk)
    if args.pareto_svg is not None:
        for pk in footprints:
            if pk not in all_displayed:
                all_displayed.append(pk)

    gate_failures = validate_scores_for_publication(
        scores,
        all_displayed,
        lock_sha=lock_sha,
        contamination_sha=contamination_sha,
        allow_draft=args.allow_draft,
    )

    # Prepare ALL requested outputs in memory FIRST so any validation/footprint/verdict error writes ZERO partial files!
    prepared: list[tuple[Path, str]] = []

    if args.benchmarks_md is not None:
        md = render_benchmarks_markdown(
            scores,
            lock=lock,
            model_order=model_order,
            display_names=display_names,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            nuqta4b_hardware_label=nuqta4b_hardware_label,
            contamination=contamination,
            contamination_sha=contamination_sha,
            deployment_rows=meta.get("deployment_rows"),
            appendix_scores=appendix_loaded or None,
            lock_sha=lock_sha,
            extra_gate_failures=gate_failures,
            allow_draft=args.allow_draft,
        )
        prepared.append((args.benchmarks_md, md))

    if args.verdict_out is not None:
        if not waraqa_key or not nuqta4b_key:
            raise ValueError("--verdict-out requires waraqa_key and nuqta4b_key in --metadata")
        verdict = render_precommitted_verdict(
            scores,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            nuqta4b_hardware_label=nuqta4b_hardware_label,
            lock_sha=lock_sha,
            contamination_sha=contamination_sha,
            allow_draft=args.allow_draft,
        )
        if gate_failures and not verdict.startswith("**[DRAFT / UNVERIFIED]**"):
            verdict = f"**[DRAFT / UNVERIFIED]** {verdict}"
        prepared.append((args.verdict_out, verdict + "\n"))

    if args.pareto_svg is not None:
        pts_printed, pts_all13 = [], []
        cloud_printed, cloud_all13 = [], []
        n_printed_vals: list[int] = []
        n_all13_vals: list[int] = []
        for mkey, spec in footprints.items():
            if mkey not in scores["models"]:
                raise ValueError(f"Pareto plot model {mkey!r} missing from scores.json")
            mentry = scores["models"][mkey]
            ks = mentry["kitab_summary"]
            is_cloud = bool(spec.get("cloud"))
            disk_mb = None if is_cloud else _resolve_verified_disk_mb(mkey, mentry)
            if "kitab_printed_5" in ks:
                n_printed_vals.append(int(ks["kitab_printed_5"]["items"]))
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
                n_all13_vals.append(int(ks["kitab_all_13"]["items"]))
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

        banner = (
            f"DRAFT / UNVERIFIED CHART ({len(gate_failures)} publication check(s) failed)" if gate_failures else None
        )
        svg = render_pareto_svg(
            pts_printed,
            pts_all13,
            cloud_refs_printed=cloud_printed,
            cloud_refs_all13=cloud_all13,
            n_printed=n_printed_vals[0] if len(set(n_printed_vals)) == 1 else None,
            n_all13=n_all13_vals[0] if len(set(n_all13_vals)) == 1 else None,
            draft_banner=banner,
        )
        prepared.append((args.pareto_svg, svg))

    for out_path, content in prepared:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
