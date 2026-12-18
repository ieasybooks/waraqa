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
    diagnostic_models: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """Return every publication-gate violation for ``scores`` and ``model_order`` (empty list = clean).

    ``diagnostic_models`` are committed non-ranked companions shown beside the headline columns (e.g. the
    pre-registered enlarged-Tesseract variants and the archival Nuqta files). They must still carry clean,
    complete provenance, but may be diagnostic runs and are never part of the Holm row-winner family.
    """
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
            if prov.get("diagnostic_override") and m not in diagnostic_models:
                failures.append(f"model {m!r} used a diagnostic_override")
            if prov.get("git_dirty") is True:
                failures.append(f"model {m!r} was run on a dirty git working tree (git_dirty=true)")
            if prov.get("lock_matches") is not True:
                failures.append(f"model {m!r} run_config lock_sha256 does not match scored lock")
        if m in diagnostic_models:
            if m in hl_models:
                failures.append(f"diagnostic companion {m!r} must not be in row_winners.headline_models")
        elif m not in hl_models:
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
    diagnostic_models: frozenset[str] | set[str] = frozenset(),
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
        diagnostic_models=diagnostic_models,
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
    oos_tied = o_comp is not None and o_comp.get("ci_reliable") and o_comp.get("winner") == "tie"
    if oos_tied:
        lower = "Nuqta-4B" if n_oos < w_oos else "Waraqa"
        oos_clause = (
            f"{lower} scores lower (Nuqta-4B `{n_oos:.2f}%` vs Waraqa `{w_oos:.2f}%`) but the gap is **not "
            f"statistically significant**{oos_ci_suffix}"
        )
    elif w_oos > n_oos and n_oos > 0:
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


DEFAULT_DEV_IDS_PATH = REPO_ROOT / "eval" / "dev_ids.json"


def _load_dev_ids_summary(scores: dict[str, Any], path: Path = DEFAULT_DEV_IDS_PATH) -> dict[str, Any] | None:
    """The development-exposure IDs the scores were computed with, or None if scores.json records none."""
    want = scores.get("dev_ids_sha256")
    if not want:
        return None
    if not path.is_file() or sha256_file(path) != str(want).lower():
        raise ValueError(f"{path} does not match the dev_ids_sha256 recorded in scores.json ({want})")
    return json.loads(path.read_text(encoding="utf-8"))


_SMALL_NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}


def _short_set_name(ds: str) -> str:
    return DATASET_LABELS.get(ds, (ds, ""))[0].removeprefix("KITAB ").split(" (")[0]


def _short_model_name(display_names: dict[str, str], key: str) -> str:
    return display_names.get(key, key).split(" (")[0]


def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def render_verdict_notes(
    scores: dict[str, Any],
    *,
    waraqa_key: str,
    nuqta4b_key: str,
    display_names: dict[str, str],
    contamination: dict[str, Any] | None = None,
    dev_ids: dict[str, Any] | None = None,
) -> str:
    """Caveats printed right after the pre-committed verdict, in BENCHMARKS.md and README.md.

    The verdict compares one pre-registered pair; this adds what a reader needs to weigh it: the Holm-corrected
    result across all systems, where the Printed-5 lead comes from, which items Waraqa saw during development,
    and how far behind Waraqa is out of scope. Returns "" when ``scores`` lack the comparisons (draft inputs).
    Raises when the measured results no longer fit a sentence, so the text cannot silently go wrong.
    """
    models = scores["models"]
    w, n4 = models[waraqa_key], models[nuqta4b_key]
    w_name, n4_name = _short_model_name(display_names, waraqa_key), _short_model_name(display_names, nuqta4b_key)
    printed = list(DATASET_GROUPS["kitab_printed"])
    oos = list(DATASET_GROUPS["kitab_oos"])
    pair = _find_macro_comparison(scores, waraqa_key, nuqta4b_key, "kitab_printed_5")
    p5_rw = scores.get("row_winners", {}).get("kitab_macro", {}).get("kitab_printed_5")
    headline = scores.get("row_winners", {}).get("headline_models") or []
    if pair is None or p5_rw is None or not all(d in w["datasets"] and d in n4["datasets"] for d in printed):
        return ""

    def pct(x: float) -> str:
        return f"{100 * x:.2f}%"

    if p5_rw.get("best") != waraqa_key or p5_rw.get("bold_winner") is not None:
        raise ValueError("verdict notes assume Waraqa has the lowest Printed-5 CER without a Holm-significant lead")
    wa, nu = w["datasets"], n4["datasets"]
    gaps = {d: wa[d]["cer"] - nu[d]["cer"] for d in printed}
    driver = min(gaps, key=lambda d: gaps[d])
    rest = [d for d in printed if d != driver]
    w_rest = sum(wa[d]["cer"] for d in rest) / len(rest)
    n_rest = sum(nu[d]["cer"] for d in rest) / len(rest)
    gap_txt = ", ".join(f"{100 * gaps[d]:+.2f} ({_short_set_name(d)})" for d in printed)
    w_off = w["kitab_summary"]["kitab_printed_5"]["cer_official_2dp"]
    n_off = n4["kitab_summary"]["kitab_printed_5"]["cer_official_2dp"]
    n_systems = _SMALL_NUMBER_WORDS.get(len(headline), str(len(headline)))
    printed_txt = (
        f"The verdict compares {w_name.split()[0]} with {n4_name} only, the pair fixed before the runs (paired "
        f"bootstrap p = {pair['p_value']:.4f}). {w_name.split()[0]} has the lowest KITAB Printed-5 error of all "
        f"{n_systems} systems, but with Holm correction across the {p5_rw['holm_family_size']} row tests that lead "
        f"is not significant (adjusted p = {p5_rw['p_holm']:.3f}), so it is not bolded. The official KITAB macro, "
        f"which rounds each set's CER to a whole percent before averaging, gives {pct(w_off)} vs {pct(n_off)}. Most "
        f"of the lead comes from one set: per set, {w_name.split()[0]} minus {n4_name} is {gap_txt} points, and "
        f"without {_short_set_name(driver)} ({wa[driver]['samples']} items) the average is {pct(w_rest)} vs "
        f"{pct(n_rest)}."
    )

    if dev_ids is not None and contamination is not None:
        dev = dev_ids["datasets"]
        full_dev = [
            _short_set_name(d) for d in printed if dev[d]["previously_evaluated_count"] == dev[d]["total_items"]
        ]
        part_dev = []
        for d in printed:
            n_eval, n_dup = dev[d]["previously_evaluated_count"], dev[d]["same_book_or_cluster_exposed_count"]
            if 0 < n_eval < dev[d]["total_items"]:
                dup = f" (and {n_dup} more with identical references)" if n_dup else ""
                part_dev.append(f"{n_eval} of {dev[d]['total_items']} {_short_set_name(d)} items{dup}")
        same_book = contamination["datasets"]["kitab_hindawi"]["waraqa_same_book_training_count"]
        unseen = [
            d for d in printed if w.get("sensitivity", {}).get(d, {}).get("never_seen", {}).get("cer") is not None
        ]
        unseen_txt = " and ".join(
            f"{pct(w['sensitivity'][d]['never_seen']['cer'])} vs {pct(n4['sensitivity'][d]['never_seen']['cer'])}"
            f"{f' for {n4_name}' if i == 0 else ''} on {_short_set_name(d)}"
            for i, d in enumerate(unseen)
        )
        printed_txt += (
            f" {w_name.split()[0]}'s development checks evaluated every item of {_join_words(full_dev)}, plus "
            f"{_join_words(part_dev)}, and {same_book} Hindawi pages come from books sampled into its training corpus; "
            f"see [CONTAMINATION.md](CONTAMINATION.md)."
            + (f" On the items it never saw during development, it scores {unseen_txt}." if unseen else "")
        )

    # Out of scope: the pre-registered pair can look close; say who is clearly ahead and why the CI is wide.
    oos_parts = []
    for key in headline:
        comp = _find_macro_comparison(scores, waraqa_key, key, "kitab_oos_8") if key != waraqa_key else None
        if comp and comp.get("ci_reliable") and comp.get("significant") and comp["diff_a_minus_b"] > 0:
            lo, hi = comp["ci95"]
            oos_parts.append(
                f"{_short_model_name(display_names, key)} "
                f"({pct(models[key]['kitab_summary']['kitab_oos_8']['cer_unrounded'])}; Δ = "
                f"{100 * comp['diff_a_minus_b']:+.2f} pp, 95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}] pp, "
                f"p = {comp['p_value']:.4f})"
            )
    oos_txt = ""
    if oos_parts:
        oos_txt = (
            f"Out of scope, {w_name.split()[0]} "
            f"({pct(w['kitab_summary']['kitab_oos_8']['cer_unrounded'])}) is clearly behind "
            f"{_join_words(oos_parts)}."
        )
    n4_comp = _find_macro_comparison(scores, waraqa_key, nuqta4b_key, "kitab_oos_8")
    loops = {d: n4["datasets"][d].get("tails", {}).get("hit_max_tokens", 0) for d in oos if d in n4["datasets"]}
    loops = {d: k for d, k in loops.items() if k}
    clip_lowers_loop_sets = all(
        n4["datasets"][d].get("tails", {}).get("clipped_2x", {}).get("cer", n4["datasets"][d]["cer"])
        < n4["datasets"][d]["cer"]
        for d in loops
    )
    if (
        n4_comp
        and n4_comp.get("winner") == "tie"
        and loops
        and clip_lowers_loop_sets
        and all(d in n4["datasets"] for d in oos)
    ):
        n_loops = sum(loops.values())
        n_items = sum(n4["datasets"][d]["samples"] for d in oos)
        clipped = sum(n4["datasets"][d]["tails"]["clipped_2x"]["cer"] for d in oos) / len(oos)
        where = _join_words([f"{_SMALL_NUMBER_WORDS.get(k, str(k))} on {_short_set_name(d)}" for d, k in loops.items()])
        oos_txt += (
            f" {n4_name}'s interval is wide because {_SMALL_NUMBER_WORDS.get(n_loops, str(n_loops))} of its "
            f"{n_items:,} outputs ({where}) repeat until its token limit; with the optional clip rule in Nuqta's "
            f"scorer, its out-of-scope average is {pct(clipped)}."
        )
    return printed_txt + ("\n\n" + oos_txt.strip() if oos_txt else "")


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
    diagnostic_models: list[str] | None = None,
    plain_text_models: list[str] | None = None,
    latency: dict[str, Any] | None = None,
    sensitivity_runs: dict[str, Any] | None = None,
    deviations_md: str | None = None,
    bundle_url: str | None = None,
) -> str:
    """Render full ``BENCHMARKS.md`` with strict publication gating, Holm-corrected bolding, and scope discipline."""
    overlap = sorted(set(diagnostic_models or []) & set(model_order))
    if overlap:
        raise ValueError(f"models cannot be both headline (model_order) and diagnostic companions: {overlap}")
    diag_list = list(diagnostic_models or [])
    diag_set = frozenset(diag_list)
    plain_set = frozenset(plain_text_models or [])
    headline_order = list(model_order)
    model_order = headline_order + diag_list  # table columns: headline first, then non-ranked companions
    display_names = {
        **display_names,
        **{m: f"{display_names.get(m, m)} ◇" for m in diag_list},
    }
    gate_failures = list(
        validate_scores_for_publication(
            scores,
            model_order,
            lock_sha=lock_sha,
            contamination_sha=contamination_sha,
            allow_draft=allow_draft,
            diagnostic_models=diag_set,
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

    w_prov = models.get(waraqa_key, {}).get("provenance", {}) if waraqa_key else {}
    version_line = (
        [
            f"{_short_model_name(display_names, waraqa_key)} was run as package version "
            f"`{w_prov['waraqa_version']}` at commit `{str(w_prov['git_sha'])[:7]}`; later versions may score "
            "differently."
        ]
        if waraqa_key and w_prov.get("waraqa_version") and w_prov.get("git_sha")
        else []
    )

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
            "All numbers below are generated automatically by `eval/score_suite.py` against pinned Hugging Face",
            "revisions in `eval/datasets.lock.json`, using two vendored, unchanged scorers: KITAB-Bench's official",
            "scorer (`eval/vendor/kitab_official.py`) and Nuqta's implementation of the Misraj-DocOCR / Baseer",
            "metrics (`eval/vendor/nuqta_score.py`; Misraj published no scoring code). Plain exact-letter CER is an",
            "extra metric this harness adds.",
            *version_line,
            *(
                [
                    "",
                    "Per-item outputs (reference text removed), every `run_config.json`, all score files and the",
                    f"byte-identical as-run scripts are in the [release asset]({bundle_url}); the competitor",
                    "runners are in [`eval/competitors/`](eval/competitors/). To re-run or re-score any of it, follow",
                    "[`eval/REPRODUCE.md`](eval/REPRODUCE.md).",
                ]
                if bundle_url
                else []
            ),
            "",
            "- **Bolding rule:** Only Holm-Bonferroni-adjusted (`alpha = 0.05`) all-competitor row winners across the",
            f"  full powered hypothesis family with `>= 20` independent resampling clusters and {n_rep:,}-replicate",
            f"  paired cluster bootstrap 95% CIs (seed={b_seed}) excluding 0 are bolded.",
            *(
                [
                    "- **`◇` columns:** committed non-ranked companions (pre-registered diagnostic variants or",
                    "  archival upstream files). They are scored with the same recipes but are outside the Holm",
                    "  row-winner family and are never bolded.",
                ]
                if diag_list
                else []
            ),
            "- **`kitab_khattparagraph` split note:** Uses the official 200-row `train` split only (excluding the",
            "  obsolete `old-00000-of-00001.parquet` split).",
            "- **Waraqa invocation & disclosures:** Frozen geometry-only router (`nuqta.preprocess.is_page`, adopted",
            "  2026-12-16; see `eval/datasets.lock.json`), isolated 1 page per call. Output format follows track",
            "  recipe (`plain_text(include_headers=True)` on KITAB; verbatim shipped `export.markdown` on Misraj /",
            "  KITAB-PDF), symmetric with `nuqta-ocr/benchmarks/run.py`. Under the frozen router, 1/400 Misraj",
            "  items (`train-00000-of-00002:198`, 1600×531, aspect 3.01) routes to the line branch; fixed-mode runs",
            "  appear in the Appendix.",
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
            notes = render_verdict_notes(
                scores,
                waraqa_key=waraqa_key,
                nuqta4b_key=nuqta4b_key,
                display_names=display_names,
                contamination=contamination,
                dev_ids=_load_dev_ids_summary(scores),
            )
            if notes:
                lines.extend([notes, ""])

    def _track_models(ds_names: list[str] | tuple[str, ...]) -> list[str]:
        """Columns for one track: only models with at least one of its datasets scored."""
        return [m for m in model_order if any(ds in models[m]["datasets"] for ds in ds_names)]

    def _table_header(cols: list[str]) -> list[str]:
        headers = ["Dataset", "Domain", "n"] + [display_names.get(m, m) for m in cols]
        sep = ["---", "---", "---:"] + ["---:" for _ in cols]
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]

    def _actual_n(ds_name: str, cols: list[str]) -> str:
        counts = sorted({models[m]["datasets"][ds_name]["samples"] for m in cols if ds_name in models[m]["datasets"]})
        if not counts:
            return "—"
        return str(counts[0]) if len(counts) == 1 else "/".join(str(c) for c in counts)

    def _dataset_row(ds_name: str, cols: list[str]) -> str:
        lbl, dom = DATASET_LABELS.get(ds_name, (ds_name, ""))
        bold_m = winners_ds.get(ds_name, {}).get("bold_winner")
        cells = [lbl, dom, _actual_n(ds_name, cols)]
        for m in cols:
            ds_s = models[m]["datasets"].get(ds_name)
            if ds_s is None:
                cells.append("—")
            else:
                val = _pct(ds_s["cer"])
                if ds_s["errors"] > 0:
                    val += f" ({ds_s['errors']} err)"
                cells.append(_bold_if(val, bold_m == m))
        return "| " + " | ".join(cells) + " |"

    def _macro_row(group_key: str, label: str, domain_note: str, cols: list[str]) -> str:
        bold_m = winners_macro.get(group_key, {}).get("bold_winner")
        counts = sorted(
            {models[m]["kitab_summary"][group_key]["items"] for m in cols if group_key in models[m]["kitab_summary"]}
        )
        n_txt = str(counts[0]) if len(counts) == 1 else ("/".join(str(c) for c in counts) if counts else "—")
        cells = [f"**{label}**", domain_note, n_txt]
        for m in cols:
            gs = models[m]["kitab_summary"].get(group_key)
            if gs is None:
                cells.append("—")
            else:
                val = f"{100 * gs['cer_official_2dp']:.2f}% ({100 * gs['cer_unrounded']:.2f}%)"
                cells.append(_bold_if(val, bold_m == m))
        return "| " + " | ".join(cells) + " |"

    # Track 1A: KITAB Printed
    cols_1a = _track_models(DATASET_GROUPS["kitab_printed"])
    lines.extend(["## Track 1A — Machine-Printed Arabic (KITAB Printed, 5 Sets)", "", *_table_header(cols_1a)])
    for ds_name in DATASET_GROUPS["kitab_printed"]:
        lines.append(_dataset_row(ds_name, cols_1a))
    lines.append(
        _macro_row(
            "kitab_printed_5",
            "5-Set Printed Avg (derived subgroup)",
            "official, sets rounded to whole % (unrounded)",
            cols_1a,
        )
    )
    lines.append("")

    # Track 1B: KITAB Out-of-Scope + All-13 Official Macro
    cols_1b = _track_models(DATASET_GROUPS["kitab_oos"])
    lines.extend(
        [
            "## Track 1B — Out-of-Scope (Handwriting, Manuscripts, Antique Print, Scene Text, 8 Sets)",
            "",
            *_table_header(cols_1b),
        ]
    )
    for ds_name in DATASET_GROUPS["kitab_oos"]:
        lines.append(_dataset_row(ds_name, cols_1b))
    lines.append(
        _macro_row(
            "kitab_oos_8", "8-Set Out-of-Scope Avg (derived)", "official, sets rounded to whole % (unrounded)", cols_1b
        )
    )
    lines.append(
        _macro_row(
            "kitab_all_13",
            "All-13 Official KITAB-Bench Macro",
            "official, sets rounded to whole % (unrounded)",
            cols_1b,
        )
    )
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
            mars_txt = _num(ds_s.get("mars"))
            teds_txt = _num(ds_s.get("teds"))
            if m in plain_set:
                n_pred = ds_s.get("pred_tables")
                teds_txt = f"{teds_txt} ({n_pred} tables output)" if n_pred is not None else teds_txt
                mars_txt += " ‡"
            mars_cell = _bold_if(mars_txt, mars_win == m)
            plain_cell = _bold_if(_pct(sp.get("exact_letter_cer")), plain_win == m)
            lines.append(
                f"| {lbl} | {display_names.get(m, m)} | {ds_s['samples']} | {_pct(ds_s['cer'])} | "
                f"{teds_txt} | {mars_cell} | {plain_cell} | "
                f"{_pct(sp.get('exact_letter_page_median'))} | {_pct(sp.get('token_multiset_f1'))} | "
                f"{ds_s['runaways']} | {ds_s['errors']} |"
            )
    if plain_set & set(model_order):
        lines.extend(
            [
                "",
                "*‡ Plain-text engine: it outputs page text without table markup, so its TEDS is ~0 by construction",
                "and MARS = (chrF + TEDS) / 2 is about half its text score. Compare these engines on Plain",
                "Exact-Letter CER, Plain Median CER and Token-Multiset F1, not on MARS. The Misraj text chrF also",
                "removes reference tables but keeps an engine's table-cell text, which biases plain-text chrF down.*",
            ]
        )
    lines.append("")

    # Track 3: Al-Ghayah-50 Case Study (KITAB CER & Legacy Base CER ONLY — zero Exact-Letter/tashkeel claims!)
    lines.extend(
        [
            "## Track 3 — Classical Turath Case Study (`Al-Ghayah-50`, 1 Book)",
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

    lines.extend(_render_tails_section(models, model_order, display_names))
    if sensitivity_runs:
        lines.extend(_render_generic_sections(sensitivity_runs))
    if latency:
        lines.extend(_render_latency_section(latency))

    # Sensitivity slices (explicitly shows 0-unseen datasets + honest "Unflagged by available screens" label!)
    sens_cols = [m for m in model_order if models[m].get("sensitivity")]
    lines.extend(
        [
            "## Sensitivity Checks (Never-Seen & Unflagged-by-Available-Screens Subsets)",
            "",
            "> Note: `dev_ids.json` applies to Waraqa v1 only (`exact_normalized_reference_duplicates` grouping).",
            "> `kitab_arabicocr`, `kitab_hindawi`, `kitab_patsocr`, `kitab_historicalbooks`, and `al_ghayah_50`",
            "> have 0 never-seen items, so a Printed-5 never-seen aggregate is not applicable. `*` denotes",
            "> datasets with unresolved training-source provenance (for Nuqta or Waraqa); `†` denotes disclosed",
            '> Nuqta dev-panel / checkpoint-selection exposure (see `CONTAMINATION.md`). "Available screens"',
            "> are Waraqa's training-text and same-book screens, Nuqta's published exclusions and whole-set",
            "> disclosures, and the Qari Seemorg text screen; no screen exists for Gemini or Tahweel training data.",
            "",
            "| Dataset | Slice | " + " | ".join(display_names.get(m, m) for m in sens_cols) + " |",
            "|---|---|" + "|".join("---:" for _ in sens_cols) + "|",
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
            vals = [models[m].get("sensitivity", {}).get(ds_name, {}).get(slice_key) for m in sens_cols]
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
                    f"*{note}*" if i == 0 else "—" for i in range(len(sens_cols))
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
                "> Pairwise comparisons, **not** Holm-adjusted: the verdict column reads the 95% CI alone. Bolding in",
                "> the tables above uses the Holm-adjusted all-competitor row tests instead.",
                "",
                "| Comparison | Scope | Δ CER (A − B) | 95% CI | Two-sided p | Unadjusted verdict |",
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
                "## Appendix — Non-Headline Companions & Diagnostics",
                "",
                "> Companion configurations (e.g. Nuqta as-given, Salah's archival vLLM files), fixed-mode and INT8",
                "> Waraqa runs, fixed-PSM Tesseract and timing subsets. Same recipes; excluded from headline",
                "> Holm-Bonferroni bolding and the main comparison tables.",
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

    if deviations_md:
        lines.extend(
            [
                "## Pre-Registration & Dated Deviations (verbatim)",
                "",
                "> Echoed verbatim from `runs/eval_v1/EVAL_DEVIATIONS_AND_PREREG.md` (headings demoted two levels).",
                "",
            ]
        )
        for dl in deviations_md.splitlines():
            lines.append("##" + dl if dl.startswith("#") else dl)
        lines.append("")

    return "\n".join(lines)


_TAIL_DATASETS = (
    *DATASET_GROUPS["kitab_printed"],
    *DATASET_GROUPS["kitab_oos"],
    *DATASET_GROUPS["mixed"],
    *DATASET_GROUPS["turath"],
)


def _render_tails_section(models: dict[str, Any], model_order: list[str], display_names: dict[str, str]) -> list[str]:
    """Long-tail diagnostics from ``tails`` blocks (score_suite ``with_tails``); empty when none were scored."""
    if not any("tails" in models[m]["datasets"].get(ds, {}) for m in model_order for ds in _TAIL_DATASETS):
        return []
    lines = [
        "## Long Tails — Output Caps, Runaways, Refusals & Clipped Sensitivity",
        "",
        "> The tables above score every output in full, as the upstream KITAB and Baseer recipes do: no loop",
        "> trimming and no clipping. One overlong output (often text that repeats until the token limit) can add",
        "> tens of thousands of edits to a set of short lines, so this section shows how much of each score comes",
        "> from such rows. **Runaways** use the upstream `nuqta_score` rule: an output longer than",
        "> `2 × reference length + 20` characters, whatever its content. **Cap Hits** are rows that stopped at the",
        "> model's output-token limit; the two counts overlap but differ. **Page Median** is the median per-item",
        "> CER. **Clipped** re-scores with the optional clip rule in Nuqta's scorer (`--clip-runaways`, marked not",
        "> official there: each output cut at `2 × reference length + 20` characters). **Answered-only** drops",
        "> refusal and error rows.",
        "> These are diagnostics; ranking and bolding use the headline numbers only.",
        "",
        "| Dataset | Model | n | CER | Page Median | Clipped CER | Answered-only CER | Cap Hits | Runaways | "
        "Refusals / Errors | Blank |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in _TAIL_DATASETS:
        lbl = DATASET_LABELS.get(ds, (ds, ""))[0]
        for m in model_order:
            ds_s = models[m]["datasets"].get(ds)
            if not ds_s or "tails" not in ds_s:
                continue
            t = ds_s["tails"]
            clip = t.get("clipped_2x", {})
            clip_txt = _pct(clip.get("cer"))
            if clip.get("mars") is not None:
                clip_txt += f" (MARS {_num(clip.get('mars'))})"
            ans = t.get("answered_only")
            ans_txt = "=" if ans is None else _pct(ans.get("cer"))
            lines.append(
                f"| {lbl} | {display_names.get(m, m)} | {ds_s['samples']} | {_pct(ds_s['cer'])} | "
                f"{_pct(ds_s.get('cer_page_median'))} | {clip_txt} | {ans_txt} | {t.get('hit_max_tokens', 0)} | "
                f"{ds_s['runaways']} | {ds_s.get('refusals', 0)} / {ds_s['errors']} | {t.get('empty_non_error', 0)} |"
            )
    # KITAB macros: official vs clipped (unrounded means of the per-set corpus CERs)
    groups = (
        ("Printed-5", DATASET_GROUPS["kitab_printed"]),
        ("Out-of-scope-8", DATASET_GROUPS["kitab_oos"]),
        ("All-13", DATASET_GROUPS["kitab"]),
    )
    macro_rows = []
    for m in model_order:
        cells = []
        for _g, members in groups:
            dss = [models[m]["datasets"].get(ds) for ds in members]
            if not all(d and "tails" in d for d in dss):
                cells.append("— / —")
                continue
            off = sum(d["cer"] for d in dss) / len(dss)
            clp = sum(d["tails"]["clipped_2x"]["cer"] for d in dss) / len(dss)
            cells.append(f"{_pct(off)} / {_pct(clp)}")
        if any(c != "— / —" for c in cells):
            macro_rows.append(f"| {display_names.get(m, m)} | " + " | ".join(cells) + " |")
    if macro_rows:
        lines.extend(
            [
                "",
                "**KITAB macros, official / clipped (unrounded):**",
                "",
                "| Model | " + " | ".join(g for g, _ in groups) + " |",
                "|---|" + "---:|" * len(groups),
                *macro_rows,
            ]
        )
    lines.extend(["", "*`=` no refusal or error rows, so answered-only equals the headline CER.*", ""])
    return lines


def _render_latency_section(lat: dict[str, Any]) -> list[str]:
    """Render the controlled latency track (``eval/latency_track.py`` JSON)."""
    sub = lat["subset"]
    ses = lat.get("session", {})
    ds_cols = list(sub["datasets"])
    lines = [
        "## Speed — Controlled Latency Track",
        "",
        f"> Every local system (except rows marked as Step 2 runs) was re-timed on the same {sub['n_items']} "
        "frozen IDs "
        f"({', '.join(f'`{d}[:{n}]`' for d, n in sub['datasets'].items())}) in one idle session on",
        f"> `main-pc` ({ses.get('cpu', 'CPU')} + {ses.get('gpu', 'GPU')}; {ses.get('start_utc', '?')} →",
        f"> {ses.get('end_utc', '?')}; max 1-min load {ses.get('max_load1', '?')},",
        f"> {ses.get('foreign_render_samples', 0)} samples with another heavy job running). Each re-timed output",
        "> was compared with the full benchmark run; identical outputs show the timing run measured the same",
        "> computation. Times cover each runner's own image handling and inference at batch size 1, with two",
        "> exceptions: Tesseract rows exclude writing the PNG file the CLI reads, and GGUF rows time only the HTTP",
        "> request to `llama-server` (resizing and encoding excluded). They are not batched-server throughput. CPU",
        "> and GPU rows are different hardware and are not a like-for-like speed race.",
        "",
        "| System | Hardware | n | "
        + " | ".join(f"Median s/page `{d}`" for d in ds_cols)
        + " | Median s/page (all) | p90 s/page (all) | Outputs identical to full run | Host load at start / max |",
        "|---|---|---:|" + "---:|" * len(ds_cols) + "---:|---:|---:|---:|",
    ]
    for r in lat["local"]:
        med = r["median_s"]
        lines.append(
            f"| {r['label']} | {r['hardware']} | {r['n']} | "
            + " | ".join(_num(med.get(d), 3) for d in ds_cols)
            + f" | {_num(med.get('all'), 3)} | {_num(r['p90_s'].get('all'), 3)} | {r['identical_outputs']} | "
            f"{_num(r.get('start_load1'), 2)} / {_num(r.get('max_load1'), 2)} |"
        )
    for note in lat.get("local_notes", []):
        lines.extend(["", f"*{note}*"])
    if lat.get("cloud"):
        lines.extend(
            [
                "",
                "### Cloud services (not comparable to local latency)",
                "",
                "| Service | Items | Median s/item (as logged) | What the time measures | Est. cost / 1k items | "
                "Pricing source |",
                "|---|---:|---:|---|---:|---|",
            ]
        )
        for r in lat["cloud"]:
            lines.append(
                f"| {r['label']} | {r['n']} | {_num(r.get('median_s'), 3)} | {r['semantics']} | "
                f"{r.get('cost_per_1k', '—')} | {r.get('pricing_source', '—')} |"
            )
        for note in lat.get("cloud_notes", []):
            lines.extend(["", f"*{note}*"])
    lines.append("")
    return lines


def _render_generic_sections(doc: dict[str, Any]) -> list[str]:
    """Render pre-formatted diagnostic tables (``eval/gate3_sensitivity.py`` JSON) verbatim."""
    lines: list[str] = []
    for sec in doc.get("sections", []):
        lines.extend([f"## {sec['title']}", ""])
        for intro in sec.get("intro", []):
            lines.append(f"> {intro}")
        if sec.get("intro"):
            lines.append("")
        cols = sec["columns"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|")
        for row in sec["rows"]:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        for note in sec.get("notes", []):
            lines.extend(["", f"*{note}*"])
        lines.append("")
    return lines


def render_readme_summary(
    scores: dict[str, Any],
    *,
    model_order: list[str],
    display_names: dict[str, str],
    latency: dict[str, Any] | None = None,
    gate_failures: list[str] | None = None,
) -> str:
    """Compact README table generated from ``scores.json`` (+ latency track); bolds only Holm row winners.

    Any publication-gate failure stamps a DRAFT line above the table, as for every other output.
    """
    models = scores["models"]
    rw = scores.get("row_winners", {})
    w_macro = rw.get("kitab_macro", {})
    w_plain = rw.get("track2_plain_exact", {})
    w_ds = rw.get("datasets", {})
    lat_by_key = {r["key"]: r for r in (latency or {}).get("local", [])}

    def macro(m: str, g: str) -> str:
        gs = models[m]["kitab_summary"].get(g)
        if gs is None:
            return "—"
        return _bold_if(_pct(gs["cer_unrounded"]), w_macro.get(g, {}).get("bold_winner") == m)

    def plain(m: str, ds: str) -> str:
        d = models[m]["datasets"].get(ds)
        if d is None:
            return "—"
        return _bold_if(_pct(d["symmetric_plain"]["exact_letter_cer"]), w_plain.get(ds, {}).get("bold_winner") == m)

    def cer(m: str, ds: str) -> str:
        d = models[m]["datasets"].get(ds)
        if d is None:
            return "—"
        return _bold_if(_pct(d["cer"]), w_ds.get(ds, {}).get("bold_winner") == m)

    def size(m: str) -> str:
        b = models[m].get("provenance", {}).get("total_model_bytes")
        return _format_disk_bytes(b) if b else "cloud"

    def speed(m: str) -> str:
        r = lat_by_key.get(m)
        return f"{r['median_s']['all']:.2f} s" if r else "—"

    lines = [
        "| System | Model size | KITAB Printed-5 CER ↓ | KITAB All-13 CER ↓ | Misraj plain CER ↓ | "
        "KITAB-PDF plain CER ↓ | Al-Ghayah CER ↓ | Median s/page ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in model_order:
        lines.append(
            f"| {display_names.get(m, m)} | {size(m)} | {macro(m, 'kitab_printed_5')} | {macro(m, 'kitab_all_13')} | "
            f"{plain(m, 'misraj_dococr')} | {plain(m, 'kitab_pdf2md_reviewed')} | {cer(m, 'al_ghayah_50')} | "
            f"{speed(m)} |"
        )
    if gate_failures:
        lines = [
            f"> **DRAFT / UNVERIFIED** ({len(gate_failures)} publication check(s) failed; rendered with --allow-draft)",
            "",
            *lines,
        ]
    return "\n".join(lines) + "\n"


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
    y_caps: tuple[float | None, float | None] = (None, None),
) -> str:
    """Render an honest two-panel Pareto SVG (X = complete local disk MB log scale, cloud APIs as dashed lines)."""
    w = 1120
    banner_h = 32 if draft_banner else 0
    h = 480 + banner_h
    p_lbl = f"Printed Arabic (KITAB 5 sets, n = {n_printed:,})" if n_printed else "Printed Arabic (KITAB 5 sets)"
    a_lbl = f"All-13 KITAB-Bench mean CER (n = {n_all13:,})" if n_all13 else "All-13 KITAB-Bench mean CER"
    panels = [
        (p_lbl, points_printed, cloud_refs_printed, 70, 520, y_caps[0]),
        (a_lbl, points_all13, cloud_refs_all13, 600, 1050, y_caps[1]),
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

    for ptitle, pts, clouds, x0, x1, y_cap in panels:
        all_cers = [p["cer_pct"] for p in pts] + [c["cer_pct"] for c in clouds]
        y_max = max(10.0, math.ceil(max(all_cers, default=20.0) / 5.0) * 5.0 + 5.0)
        if y_cap is not None:
            y_max = float(y_cap)  # values above the cap are listed as "above scale" notes, never clipped silently
        above = [c for c in clouds if c["cer_pct"] > y_max] + [q for q in pts if q["cer_pct"] > y_max]
        clouds = [c for c in clouds if c["cer_pct"] <= y_max]
        pts = [q for q in pts if q["cer_pct"] <= y_max]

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
            left = bool(c.get("label_left"))
            svg.append(
                f'<text x="{(x0 + 4) if left else (x1 - 4)}" y="{cy - 4:.1f}" '
                f'text-anchor="{"start" if left else "end"}" font-size="10.5" '
                f'font-weight="600" fill="{color}">'
                f"{html.escape(c['label'])} ({c['cer_pct']:.2f}% · Cloud)</text>"
            )
        for k, a in enumerate(above):
            kind = " · Cloud" if "disk_mb" not in a else ""
            svg.append(
                f'<text x="{x1 - 4}" y="{top_y + 14 + 13 * k}" text-anchor="end" font-size="10.5" font-weight="600" '
                f'fill="{a.get("color", "#6b7280")}">↑ {html.escape(a["label"])} ({a["cer_pct"]:.2f}%{kind}, '
                "above scale)</text>"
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
    ap.add_argument(
        "--verdict-notes-out", type=Path, help="optional file to write the caveats printed after the verdict"
    )
    ap.add_argument("--allow-draft", action="store_true", help="allow rendering partial/unverified draft reports")
    ap.add_argument("--latency", type=Path, help="latency_track.json from eval/latency_track.py")
    ap.add_argument("--sensitivity-runs", type=Path, help="diagnostic sections JSON from eval/gate3_sensitivity.py")
    ap.add_argument("--deviations-md", type=Path, help="EVAL_DEVIATIONS_AND_PREREG.md to echo verbatim")
    ap.add_argument("--readme-summary-out", type=Path, help="write the compact README summary table here")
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
    diagnostic_models: list[str] = meta.get("diagnostic_models", [])
    plain_text_models: list[str] = meta.get("plain_text_models", [])
    overlap = sorted(set(diagnostic_models) & set(model_order))
    if overlap:
        raise ValueError(f"models cannot be both headline (model_order) and diagnostic companions: {overlap}")

    # Validate EVERY model across tables, embedded/standalone verdicts, and Pareto SVG before writing any file!
    all_displayed: list[str] = list(model_order) + [m for m in diagnostic_models if m not in model_order]
    if (
        args.verdict_out is not None
        or args.verdict_notes_out is not None
        or (args.benchmarks_md is not None and waraqa_key and nuqta4b_key)
    ):
        for vk in (waraqa_key, nuqta4b_key):
            if vk and vk not in all_displayed:
                all_displayed.append(vk)
    if args.verdict_notes_out is not None:
        # The notes name any headline model that is clearly ahead out of scope.
        for hk in scores.get("row_winners", {}).get("headline_models") or []:
            if hk not in all_displayed:
                all_displayed.append(hk)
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
        diagnostic_models=frozenset(diagnostic_models) - set(footprints) - {waraqa_key, nuqta4b_key},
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
            diagnostic_models=diagnostic_models,
            plain_text_models=plain_text_models,
            latency=json.loads(args.latency.read_text(encoding="utf-8")) if args.latency else None,
            sensitivity_runs=(
                json.loads(args.sensitivity_runs.read_text(encoding="utf-8")) if args.sensitivity_runs else None
            ),
            deviations_md=args.deviations_md.read_text(encoding="utf-8") if args.deviations_md else None,
            bundle_url=meta.get("bundle_url"),
        )
        prepared.append((args.benchmarks_md, md))

    if args.readme_summary_out is not None:
        prepared.append(
            (
                args.readme_summary_out,
                render_readme_summary(
                    scores,
                    model_order=model_order,
                    display_names=display_names,
                    latency=json.loads(args.latency.read_text(encoding="utf-8")) if args.latency else None,
                    gate_failures=gate_failures,
                ),
            )
        )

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

    if args.verdict_notes_out is not None:
        if not waraqa_key or not nuqta4b_key:
            raise ValueError("--verdict-notes-out requires waraqa_key and nuqta4b_key in --metadata")
        notes = render_verdict_notes(
            scores,
            waraqa_key=waraqa_key,
            nuqta4b_key=nuqta4b_key,
            display_names=display_names,
            contamination=contamination,
            dev_ids=_load_dev_ids_summary(scores),
        )
        if gate_failures and notes and not notes.startswith("**[DRAFT / UNVERIFIED]**"):
            notes = f"**[DRAFT / UNVERIFIED]** {notes}"
        prepared.append((args.verdict_notes_out, notes + "\n"))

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
                    "label_left": bool(spec.get("label_left")),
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
            y_caps=(meta.get("pareto_y_cap_printed"), meta.get("pareto_y_cap_all13")),
        )
        prepared.append((args.pareto_svg, svg))

    for out_path, content in prepared:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
