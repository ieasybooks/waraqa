"""Unified, acceptance-tested benchmark scorer with paired cluster bootstrap CIs.

Reuses vendored, byte-for-byte unchanged ``eval/vendor/kitab_official.py`` and
``eval/vendor/nuqta_score.py`` for all official KITAB-Bench and Misraj-DocOCR / Baseer metrics.

Additional diagnostic metrics (all strictly NFC, never NFKC):
  - Symmetric plain-text CER (strips HTML/Markdown/<img>/bare ``image here`` while keeping table cells)
  - Order-insensitive token-multiset F1 (separating OCR accuracy from reading-order shifts)
  - Strict CER (NFC) and Exact-Letter CER (NFC with explicit vocalization inventory removed)
  - Legacy Base CER (``waraqa.alphabet.base_text``, diagnostic continuity only)
  - Aligned Tashkeel F1, conditional DER, and invented-mark rate on unvocalized base letters
  - Directional Arabic confusion rates (ي/ى, ة/ه, hamza-alef -> bare alef) per 1,000 eligible chars
  - 10,000-replicate paired cluster / stratified bootstrap 95% CIs of model differences (seed=0)
  - Sensitivity slices: ``never_seen`` (via ``eval/dev_ids.json``) and contamination-clean slices
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from Levenshtein import distance as lev
from Levenshtein import editops

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock, load_locked_references
from eval.vendor import kitab_official, nuqta_score
from waraqa.alphabet import base_text

EVAL_DIR = Path(__file__).resolve().parent
VENDOR_DIR = EVAL_DIR / "vendor"
DEFAULT_DEV_IDS_PATH = EVAL_DIR / "dev_ids.json"

PINNED_VENDOR_SHA256: dict[str, str] = {
    "kitab_official.py": "0b8b3bc815b3484a90fdb62538e44ec6ba2bd8d6084919afbb3fadb8545de05d",
    "nuqta_score.py": "ff7199d05b58e63c6f39cae69ba059cca14d981180f2606274265f16d9b9338e",
    "nuqta_excluded_ids.json": "ffdfa55a63736db30f2d4f153935755630ffdc89e82e7a29e44342b330043698",
}

# Explicit Arabic vocalization inventory (8 core harakat + dagger alef) — NEVER NFKC.
VOCALIZATION_MARKS = frozenset(
    {
        "\u064b",  # fathatan
        "\u064c",  # dammatan
        "\u064d",  # kasratan
        "\u064e",  # fatha
        "\u064f",  # damma
        "\u0650",  # kasra
        "\u0651",  # shadda
        "\u0652",  # sukun
        "\u0670",  # superscript (dagger) alef
    }
)
VOCALIZATION_RE = re.compile(r"[\u064B-\u0652\u0670]")
TATWEEL = "\u0640"

# Symmetric plain-text normalizer regexes (strips markup/placeholders while keeping table cells).
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMG = re.compile(r"<img\b[^>]*>.*?</img>|<image\b[^>]*>.*?</image>|<img\b[^>]*/?>|<image>", re.I | re.S)
_BARE_IMAGE_HERE = re.compile(r"(?im)^\s*(?:\[?\s*image\s+here\s*\]?)\s*$")
_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*")
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_:-]*\b[^>]*/?>")
_PIPE_SEP_LINE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", re.M)
_HR_LINE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,}|—+)[ \t]*$", re.M)
_MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.M)
_MD_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.M)
_MD_LIST_BULLET = re.compile(r"^[ \t]*[-*+][ \t]+", re.M)
_MD_EMPH = re.compile(r"(\*\*|__|\*|_|~~|`)")


def verify_vendor_digests() -> None:
    """Assert vendored KITAB / Nuqta files are byte-for-byte unchanged."""
    for name, expected in PINNED_VENDOR_SHA256.items():
        path = VENDOR_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing vendored file: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"vendored file {name} modified: expected {expected}, got {actual}")


# --------------------------------------------------------------------------- NFC & symmetric normalizers
def normalize_strict_nfc(text: str) -> str:
    """Strict NFC normalization + whitespace collapse (preserves tashkeel, exact letters, digits, punctuation)."""
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def normalize_exact_letter(text: str) -> str:
    """NFC exact-letter form: removes ONLY explicit Arabic vocalization marks & tatweel; preserves ي/ى, ة/ه, hamzas."""
    s = unicodedata.normalize("NFC", text or "")
    s = VOCALIZATION_RE.sub("", s).replace(TATWEEL, "")
    return " ".join(s.split())


def strip_markup_keep_cells(text: str) -> str:
    """Symmetric plain-text extractor for mixed documents: drops markup & image placeholders, KEEPS table cell text."""
    s = unicodedata.normalize("NFC", text or "")
    s = _CODE_FENCE.sub(" ", s)
    s = _HTML_IMG.sub(" ", s)
    s = _MD_IMAGE.sub(" ", s)
    s = _BARE_IMAGE_HERE.sub(" ", s)
    s = _PIPE_SEP_LINE.sub(" ", s)
    s = _HR_LINE.sub(" ", s)
    s = _HTML_TAG.sub(" ", s)
    s = _MD_HEADING.sub("", s)
    s = _MD_QUOTE.sub("", s)
    s = _MD_LIST_BULLET.sub("", s)
    s = _MD_EMPH.sub("", s)
    s = s.replace("|", " ")
    return " ".join(s.split())


def token_multiset_f1(refs: list[str], hyps: list[str]) -> float:
    """Micro order-insensitive token-multiset F1 across a corpus (separates text accuracy from reading order)."""
    tp = total_ref = total_hyp = 0
    for r, h in zip(refs, hyps):
        rc = Counter(r.split())
        hc = Counter(h.split())
        total_ref += sum(rc.values())
        total_hyp += sum(hc.values())
        tp += sum((rc & hc).values())
    if total_ref == 0 and total_hyp == 0:
        return 1.0
    if tp == 0:
        return 0.0
    prec = tp / max(1, total_hyp)
    rec = tp / max(1, total_ref)
    return 2.0 * prec * rec / (prec + rec)


# --------------------------------------------------------------------------- Tashkeel F1/DER & directional confusions
def _base_and_marks(text: str) -> tuple[str, list[str]]:
    """Split NFC text into (base_char_stream, aligned_vocalization_marks_per_base_char)."""
    s = " ".join(unicodedata.normalize("NFC", text or "").replace(TATWEEL, "").split())
    bases: list[str] = []
    marks: list[str] = []
    for ch in s:
        if ch in VOCALIZATION_MARKS:
            if marks:
                marks[-1] += ch
        else:
            bases.append(ch)
            marks.append("")
    # Normalize each mark cluster canonically via NFC.
    norm_marks = [unicodedata.normalize("NFC", m) for m in marks]
    return "".join(bases), norm_marks


def tashkeel_and_confusion_metrics(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute aligned Tashkeel F1, conditional DER, invented-mark rate, and directional letter confusions."""
    matched_bases = 0
    total_ref_bases = 0

    tp = fp = fn = 0
    ref_vocalized = 0
    cond_errors = 0
    ref_unvocalized = 0
    invented_marks = 0

    # Directional confusion tallies over aligned base characters.
    elig = Counter()
    conf = Counter()

    for r_raw, h_raw in zip(refs, hyps):
        rb, rm = _base_and_marks(r_raw)
        hb, hm = _base_and_marks(h_raw)
        total_ref_bases += len(rb)
        for ch in rb:
            if ch in ("ي", "ى", "ة", "ه", "أ", "إ", "آ"):
                elig[ch] += 1

        ops = editops(rb, hb)
        # Walk aligned positions (exact matches & 1-to-1 substitutions).
        r_idx = h_idx = 0
        op_i = 0
        while r_idx < len(rb) and h_idx < len(hb):
            if op_i < len(ops) and ops[op_i][1] == r_idx and ops[op_i][2] == h_idx:
                tag, _, _ = ops[op_i]
                op_i += 1
                if tag == "replace":
                    rc, hc = rb[r_idx], hb[h_idx]
                    if rc == "ي" and hc == "ى":
                        conf["yeh_to_alef_maksura"] += 1
                    elif rc == "ى" and hc == "ي":
                        conf["alef_maksura_to_yeh"] += 1
                    elif rc == "ة" and hc == "ه":
                        conf["teh_marbuta_to_heh"] += 1
                    elif rc == "ه" and hc == "ة":
                        conf["heh_to_teh_marbuta"] += 1
                    elif rc in ("أ", "إ", "آ") and hc == "ا":
                        conf["hamza_alef_to_bare_alef"] += 1
                    r_idx += 1
                    h_idx += 1
                elif tag == "delete":
                    r_idx += 1
                elif tag == "insert":
                    h_idx += 1
                continue

            # Exact base-character match at (r_idx, h_idx).
            matched_bases += 1
            r_mark = rm[r_idx]
            h_mark = hm[h_idx]
            if r_mark:
                ref_vocalized += 1
                if h_mark == r_mark:
                    tp += 1
                else:
                    cond_errors += 1
                    fn += 1
                    if h_mark:
                        fp += 1
            else:
                ref_unvocalized += 1
                if h_mark:
                    invented_marks += 1
                    fp += 1
            r_idx += 1
            h_idx += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (
        (2.0 * prec * rec / (prec + rec))
        if (not math.isnan(prec) and not math.isnan(rec) and (prec + rec) > 0)
        else (0.0 if (tp + fp + fn) > 0 else float("nan"))
    )
    cond_der = cond_errors / ref_vocalized if ref_vocalized > 0 else float("nan")
    inv_rate = invented_marks / ref_unvocalized if ref_unvocalized > 0 else float("nan")
    hamza_elig = elig["أ"] + elig["إ"] + elig["آ"]

    def _per_k(num: int, den: int) -> float:
        return 1000.0 * num / den if den > 0 else float("nan")

    return {
        "alignment_coverage": matched_bases / max(1, total_ref_bases),
        "ref_vocalized_bases": ref_vocalized,
        "ref_unvocalized_bases": ref_unvocalized,
        "tashkeel_precision": prec,
        "tashkeel_recall": rec,
        "tashkeel_f1": f1,
        "tashkeel_conditional_der": cond_der,
        "tashkeel_invented_mark_rate": inv_rate,
        "confusions_per_1k": {
            "yeh_to_alef_maksura": _per_k(conf["yeh_to_alef_maksura"], elig["ي"]),
            "alef_maksura_to_yeh": _per_k(conf["alef_maksura_to_yeh"], elig["ى"]),
            "teh_marbuta_to_heh": _per_k(conf["teh_marbuta_to_heh"], elig["ة"]),
            "heh_to_teh_marbuta": _per_k(conf["heh_to_teh_marbuta"], elig["ه"]),
            "hamza_alef_to_bare_alef": _per_k(conf["hamza_alef_to_bare_alef"], hamza_elig),
        },
        "eligible_counts": {
            "ي": elig["ي"],
            "ى": elig["ى"],
            "ة": elig["ة"],
            "ه": elig["ه"],
            "hamza_alef": hamza_elig,
        },
    }


# --------------------------------------------------------------------------- row loading & strict validation
def load_prediction_rows(
    path: Path,
    *,
    dataset_name: str | None = None,
    lock: dict[str, Any] | None = None,
    data_dir: Path | None = None,
    hyp_field: str = "hyp",
    strict: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Load prediction JSONL, validate exact ID coverage & ref integrity, and score failures as empty ``""``.

    Returns ``(rows, n_errors)`` where every row has ``{"id", "ref", "hyp", "is_error"}`` in canonical order.
    """
    raw_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        sid = str(rec["id"])
        if sid in raw_by_id:
            raise ValueError(f"{path}:{line_no}: duplicate prediction id {sid!r}")
        raw_by_id[sid] = rec
        ordered_ids.append(sid)

    canonical_refs: dict[str, str] | None = None
    if strict and dataset_name is not None and lock is not None and dataset_name in lock.get("datasets", {}):
        canonical_refs = load_locked_references(dataset_name, lock, data_dir=data_dir)
        expected_ids = set(canonical_refs.keys())
        got_ids = set(raw_by_id.keys())
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        if missing or extra:
            raise ValueError(
                f"{path} ({dataset_name}): invalid ID coverage — missing={len(missing)} "
                f"(e.g. {missing[:5]}), extra={len(extra)} (e.g. {extra[:5]})"
            )
        ordered_ids = list(canonical_refs.keys())

    rows: list[dict[str, Any]] = []
    n_errors = 0
    for sid in ordered_ids:
        rec = raw_by_id[sid]
        if canonical_refs is not None:
            ref = canonical_refs[sid]
            if "ref" in rec and rec["ref"] is not None and rec["ref"] != ref:
                raise ValueError(f"{path} ({dataset_name}): reference text mismatch for id {sid!r}")
        else:
            ref = rec["ref"]

        raw_hyp = rec.get(hyp_field)
        if raw_hyp is None and hyp_field != "hyp":
            raw_hyp = rec.get("hyp", "")
        raw_hyp_str = str(raw_hyp or "")
        is_err = raw_hyp_str.startswith("<<ERROR") or bool(rec.get("error"))
        if is_err:
            n_errors += 1
            hyp = ""
        else:
            hyp = raw_hyp_str

        rows.append({"id": sid, "ref": ref, "hyp": hyp, "is_error": is_err})
    return rows, n_errors


# --------------------------------------------------------------------------- per-dataset scoring
def _cer_stats(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    eds: list[int] = []
    ref_lens: list[int] = []
    page_cers: list[float] = []
    for r, h in pairs:
        d = lev(r, h)
        eds.append(d)
        ref_lens.append(len(r))
        if r:
            page_cers.append(d / len(r))
    total_ref = sum(ref_lens)
    return {
        "cer": sum(eds) / max(1, total_ref),
        "cer_page_mean": statistics.fmean(page_cers) if page_cers else float("nan"),
        "cer_page_median": statistics.median(page_cers) if page_cers else float("nan"),
        "cer_page_p90": sorted(page_cers)[min(len(page_cers) - 1, int(0.9 * len(page_cers)))]
        if page_cers
        else float("nan"),
        "ref_chars": total_ref,
        "_eds": eds,
        "_ref_lens": ref_lens,
    }


def score_dataset_rows(
    rows: list[dict[str, Any]],
    *,
    recipe: str,
    teds_jobs: int = 1,
    with_teds: bool = True,
    n_errors: int = 0,
    include_tashkeel: bool = False,
) -> dict[str, Any]:
    """Score one dataset using vendored official KITAB/Misraj recipes plus NFC & symmetric diagnostics."""
    official_rows = [{"id": r["id"], "ref": r["ref"], "hyp": r["hyp"]} for r in rows]
    if recipe == "kitab":
        official = nuqta_score.score_kitab(official_rows)
    elif recipe == "misraj":
        official = nuqta_score.score_misraj(official_rows, teds_jobs=teds_jobs, with_teds=with_teds)
    else:
        raise ValueError(f"unsupported recipe {recipe!r}")

    refs_raw = [r["ref"] for r in rows]
    hyps_raw = [r["hyp"] for r in rows]

    # NFC Strict, Exact-Letter, and Legacy Base CER
    strict_stats = _cer_stats([(normalize_strict_nfc(r), normalize_strict_nfc(h)) for r, h in zip(refs_raw, hyps_raw)])
    exact_letter_stats = _cer_stats(
        [(normalize_exact_letter(r), normalize_exact_letter(h)) for r, h in zip(refs_raw, hyps_raw)]
    )
    base_stats = _cer_stats([(base_text(r), base_text(h)) for r, h in zip(refs_raw, hyps_raw)])

    out: dict[str, Any] = {
        "recipe": recipe,
        "samples": len(rows),
        "errors": n_errors,
        "error_rate": n_errors / max(1, len(rows)),
        "runaways": official["runaways"],
        "runaway_rate": official["runaways"] / max(1, len(rows)),
        # Official KITAB / Misraj headline numbers (unchanged from vendored nuqta_score.py)
        "cer": official["cer"],
        "wer": official["wer"],
        "bleu": official["bleu"],
        "chrf": official["chrf"],
        "chrf3": official["chrf3"],
        "cer_page_mean": official["cer_page_mean"],
        "cer_page_median": official["cer_page_median"],
        "wer_page_mean": official["wer_page_mean"],
        "ref_chars": official["ref_chars"],
        "hyp_chars": official["hyp_chars"],
        "ref_words": official["ref_words"],
        # NFC & Base diagnostics
        "strict_nfc_cer": strict_stats["cer"],
        "exact_letter_cer": exact_letter_stats["cer"],
        "legacy_base_cer": base_stats["cer"],
        # Internal per-item arrays for paired bootstrap (stripped before saving JSON)
        "_ids": official["_ids"],
        "_refs_norm_cluster": [" ".join(r.split()) for r in refs_raw],
        "_eds": official["_eds"],
        "_ref_lens": official["_ref_lens"],
        "_exact_eds": exact_letter_stats["_eds"],
        "_exact_ref_lens": exact_letter_stats["_ref_lens"],
        "_base_eds": base_stats["_eds"],
        "_base_ref_lens": base_stats["_ref_lens"],
    }

    if recipe == "misraj":
        out["gt_tables"] = official["gt_tables"]
        out["pred_tables"] = official["pred_tables"]
        if with_teds:
            out["teds"] = official["teds"]
            out["teds_pages"] = official["teds_pages"]
            out["mars"] = official["mars"]
            out["mars_chrf3"] = official["mars_chrf3"]
            out["_teds"] = official["_teds"]

        # Symmetric plain-text common metric (keeps table cells, drops markup/<img>/bare 'image here')
        plain_refs_exact = [normalize_exact_letter(strip_markup_keep_cells(r)) for r in refs_raw]
        plain_hyps_exact = [normalize_exact_letter(strip_markup_keep_cells(h)) for h in hyps_raw]
        plain_exact = _cer_stats(list(zip(plain_refs_exact, plain_hyps_exact)))

        plain_refs_kitab = [kitab_official.preprocess_arabic_text_ocr(strip_markup_keep_cells(r)) for r in refs_raw]
        plain_hyps_kitab = [kitab_official.preprocess_arabic_text_ocr(strip_markup_keep_cells(h)) for h in hyps_raw]
        plain_kitab = _cer_stats(list(zip(plain_refs_kitab, plain_hyps_kitab)))

        out["symmetric_plain"] = {
            "exact_letter_cer": plain_exact["cer"],
            "exact_letter_page_median": plain_exact["cer_page_median"],
            "exact_letter_page_p90": plain_exact["cer_page_p90"],
            "kitab_cer": plain_kitab["cer"],
            "kitab_page_median": plain_kitab["cer_page_median"],
            "kitab_page_p90": plain_kitab["cer_page_p90"],
            "token_multiset_f1": token_multiset_f1(plain_refs_kitab, plain_hyps_kitab),
        }
        out["_plain_exact_eds"] = plain_exact["_eds"]
        out["_plain_exact_ref_lens"] = plain_exact["_ref_lens"]
        out["_plain_kitab_eds"] = plain_kitab["_eds"]
        out["_plain_kitab_ref_lens"] = plain_kitab["_ref_lens"]

    if include_tashkeel:
        out["tashkeel_and_confusions"] = tashkeel_and_confusion_metrics(refs_raw, hyps_raw)

    # If any rows failed/refused, also compute successful-only diagnostic.
    if n_errors > 0:
        ok_rows = [r for r in rows if not r["is_error"]]
        if ok_rows:
            ok_score = score_dataset_rows(
                ok_rows,
                recipe=recipe,
                teds_jobs=teds_jobs,
                with_teds=with_teds,
                n_errors=0,
                include_tashkeel=False,
            )
            out["successful_only"] = {
                "samples": len(ok_rows),
                "cer": ok_score["cer"],
                "exact_letter_cer": ok_score["exact_letter_cer"],
                **({"teds": ok_score["teds"], "mars": ok_score["mars"]} if recipe == "misraj" and with_teds else {}),
            }

    return out


# --------------------------------------------------------------------------- KITAB macro summaries
def summarize_kitab_groups(per_dataset: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute official All-13 KITAB macro (2-dp rounded & 3-dp unrounded) plus Printed-5 and OOS-8 subgroups."""
    summary: dict[str, Any] = {}
    for group_name, members in (
        ("kitab_all_13", DATASET_GROUPS["kitab"]),
        ("kitab_printed_5", DATASET_GROUPS["kitab_printed"]),
        ("kitab_oos_8", DATASET_GROUPS["kitab_oos"]),
    ):
        present = [m for m in members if m in per_dataset]
        if len(present) == len(members):
            cers = [per_dataset[m]["cer"] for m in present]
            wers = [per_dataset[m]["wer"] for m in present]
            chrfs = [per_dataset[m]["chrf"] for m in present]
            summary[group_name] = {
                "subsets": len(present),
                "items": sum(per_dataset[m]["samples"] for m in present),
                "cer_official_2dp": statistics.fmean(round(c, 2) for c in cers),
                "cer_unrounded": statistics.fmean(cers),
                "wer_official_2dp": statistics.fmean(round(w, 2) for w in wers),
                "wer_unrounded": statistics.fmean(wers),
                "chrf_official_2dp": statistics.fmean(round(ch, 2) for ch in chrfs),
                "chrf_unrounded": statistics.fmean(chrfs),
            }
    return summary


# --------------------------------------------------------------------------- Paired cluster & stratified bootstrap CIs
def _percentile_ci(samples: np.ndarray | list[float]) -> tuple[float, float]:
    xs = np.sort(np.asarray(samples, dtype=np.float64))
    n = len(xs)
    lo = float(xs[int(0.025 * n)])
    hi = float(xs[min(n - 1, int(0.975 * n) - 1)])
    return lo, hi


def _build_clusters(
    ids: list[str],
    default_cluster_keys: list[str],
    cluster_map: dict[str, str] | None = None,
) -> list[list[int]]:
    """Group item indices into independent resampling clusters (by book/work ID or duplicate reference text)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, (sid, fallback_key) in enumerate(zip(ids, default_cluster_keys)):
        key = cluster_map[sid] if cluster_map and sid in cluster_map else fallback_key
        groups[key].append(idx)
    # Deterministic cluster ordering by first canonical ID in each cluster.
    ordered_keys = sorted(groups.keys(), key=lambda k: min(ids[i] for i in groups[k]))
    return [groups[k] for k in ordered_keys]


def _bootstrap_ratio_diffs(
    c_ea: list[int],
    c_eb: list[int],
    c_rl: list[int],
    *,
    n_replicates: int,
    rng: np.random.Generator,
    chunk_size: int = 2000,
) -> np.ndarray:
    k = len(c_ea)
    diff_arr = np.asarray(c_ea, dtype=np.int64) - np.asarray(c_eb, dtype=np.int64)
    rl_arr = np.asarray(c_rl, dtype=np.int64)
    out = np.empty(n_replicates, dtype=np.float64)
    pos = 0
    while pos < n_replicates:
        bs = min(chunk_size, n_replicates - pos)
        idx = rng.integers(0, k, size=(bs, k))
        num = diff_arr[idx].sum(axis=1)
        den = np.maximum(1, rl_arr[idx].sum(axis=1))
        out[pos : pos + bs] = num / den
        pos += bs
    return out


def paired_bootstrap_cer_diff(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    eds_key: str = "_eds",
    ref_len_key: str = "_ref_lens",
    cluster_map: dict[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for ``Δ CER = CER(A) - CER(B)`` (negative favors A)."""
    ids_a, ids_b = score_a["_ids"], score_b["_ids"]
    if ids_a != ids_b:
        if set(ids_a) != set(ids_b):
            raise ValueError("paired bootstrap requires identical ID sets for model A and model B")
        idx_a = {sid: i for i, sid in enumerate(ids_a)}
        idx_b = {sid: i for i, sid in enumerate(ids_b)}
        ids = sorted(ids_a)
        eds_a = [score_a[eds_key][idx_a[sid]] for sid in ids]
        eds_b = [score_b[eds_key][idx_b[sid]] for sid in ids]
        ref_lens = [score_a[ref_len_key][idx_a[sid]] for sid in ids]
        ref_lens_b = [score_b[ref_len_key][idx_b[sid]] for sid in ids]
        if ref_lens != ref_lens_b:
            raise ValueError("paired bootstrap reference lengths differ between model A and model B")
        c_keys = [score_a["_refs_norm_cluster"][idx_a[sid]] for sid in ids]
    else:
        ids = ids_a
        eds_a = score_a[eds_key]
        eds_b = score_b[eds_key]
        ref_lens = score_a[ref_len_key]
        if ref_lens != score_b[ref_len_key]:
            raise ValueError("paired bootstrap reference lengths differ between model A and model B")
        c_keys = score_a["_refs_norm_cluster"]

    clusters = _build_clusters(ids, c_keys, cluster_map)
    c_ea = [sum(eds_a[i] for i in cl) for cl in clusters]
    c_eb = [sum(eds_b[i] for i in cl) for cl in clusters]
    c_rl = [sum(ref_lens[i] for i in cl) for cl in clusters]
    k = len(clusters)

    tot_rl = max(1, sum(c_rl))
    pt_a = sum(c_ea) / tot_rl
    pt_b = sum(c_eb) / tot_rl
    pt_diff = pt_a - pt_b

    rng = np.random.default_rng(seed)
    diffs = _bootstrap_ratio_diffs(c_ea, c_eb, c_rl, n_replicates=n_replicates, rng=rng)
    lo, hi = _percentile_ci(diffs)
    sig = lo > 0.0 or hi < 0.0
    winner = "A" if hi < 0.0 else ("B" if lo > 0.0 else "tie")
    return {
        "metric": "cer",
        "point_a": pt_a,
        "point_b": pt_b,
        "diff_a_minus_b": pt_diff,
        "ci95": [lo, hi],
        "significant": sig,
        "winner": winner,
        "n_items": len(ids),
        "n_clusters": k,
        "n_replicates": n_replicates,
        "seed": seed,
    }


def paired_bootstrap_teds_diff(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    cluster_map: dict[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for ``Δ TEDS = TEDS(A) - TEDS(B)`` on table pages (positive favors A)."""
    idx_a = {sid: i for i, sid in enumerate(score_a["_ids"])}
    idx_b = {sid: i for i, sid in enumerate(score_b["_ids"])}
    if set(idx_a) != set(idx_b):
        raise ValueError("paired TEDS bootstrap requires identical ID sets")
    ids = sorted(idx_a)
    table_ids: list[str] = []
    ta: list[float] = []
    tb: list[float] = []
    c_keys: list[str] = []
    for sid in ids:
        va = score_a["_teds"][idx_a[sid]]
        vb = score_b["_teds"][idx_b[sid]]
        if (va is None) != (vb is None):
            raise ValueError(f"table-page presence mismatch on id {sid!r}")
        if va is not None:
            table_ids.append(sid)
            ta.append(100.0 * va)
            tb.append(100.0 * vb)
            c_keys.append(score_a["_refs_norm_cluster"][idx_a[sid]])

    if not table_ids:
        return {"metric": "teds", "n_table_pages": 0, "significant": False, "winner": "tie"}

    clusters = _build_clusters(table_ids, c_keys, cluster_map)
    diff_arr = np.asarray([sum(ta[i] - tb[i] for i in cl) for cl in clusters], dtype=np.float64)
    n_arr = np.asarray([len(cl) for cl in clusters], dtype=np.int64)
    k = len(clusters)

    pt_a = sum(ta) / len(ta)
    pt_b = sum(tb) / len(tb)
    pt_diff = pt_a - pt_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_replicates, dtype=np.float64)
    pos = 0
    while pos < n_replicates:
        bs = min(2000, n_replicates - pos)
        idx = rng.integers(0, k, size=(bs, k))
        diffs[pos : pos + bs] = diff_arr[idx].sum(axis=1) / np.maximum(1, n_arr[idx].sum(axis=1))
        pos += bs

    lo, hi = _percentile_ci(diffs)
    sig = lo > 0.0 or hi < 0.0
    winner = "A" if lo > 0.0 else ("B" if hi < 0.0 else "tie")
    return {
        "metric": "teds",
        "point_a": pt_a,
        "point_b": pt_b,
        "diff_a_minus_b": pt_diff,
        "ci95": [lo, hi],
        "significant": sig,
        "winner": winner,
        "n_table_pages": len(table_ids),
        "n_clusters": k,
        "n_replicates": n_replicates,
        "seed": seed,
    }


def paired_bootstrap_kitab_macro_diff(
    scores_a: dict[str, dict[str, Any]],
    scores_b: dict[str, dict[str, Any]],
    subset_names: list[str],
    *,
    n_replicates: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Stratified paired cluster bootstrap CI for ``Δ macro CER = macro_CER(A) - macro_CER(B)``."""
    sub_data = []
    for name in sorted(subset_names):
        sa, sb = scores_a[name], scores_b[name]
        idx_a = {sid: i for i, sid in enumerate(sa["_ids"])}
        idx_b = {sid: i for i, sid in enumerate(sb["_ids"])}
        if set(idx_a) != set(idx_b):
            raise ValueError(f"{name}: paired macro bootstrap requires identical ID sets")
        ids = sorted(idx_a)
        eds_a = [sa["_eds"][idx_a[sid]] for sid in ids]
        eds_b = [sb["_eds"][idx_b[sid]] for sid in ids]
        rls = [sa["_ref_lens"][idx_a[sid]] for sid in ids]
        if rls != [sb["_ref_lens"][idx_b[sid]] for sid in ids]:
            raise ValueError(f"{name}: reference length mismatch between models")
        c_keys = [sa["_refs_norm_cluster"][idx_a[sid]] for sid in ids]
        clusters = _build_clusters(ids, c_keys)
        c_ea = [sum(eds_a[i] for i in cl) for cl in clusters]
        c_eb = [sum(eds_b[i] for i in cl) for cl in clusters]
        c_rl = [sum(rls[i] for i in cl) for cl in clusters]
        sub_data.append((c_ea, c_eb, c_rl))

    pt_a = statistics.fmean(sum(ea) / max(1, sum(rl)) for ea, _, rl in sub_data)
    pt_b = statistics.fmean(sum(eb) / max(1, sum(rl)) for _, eb, rl in sub_data)
    pt_diff = pt_a - pt_b

    rng = np.random.default_rng(seed)
    acc = np.zeros(n_replicates, dtype=np.float64)
    for c_ea, c_eb, c_rl in sub_data:
        acc += _bootstrap_ratio_diffs(c_ea, c_eb, c_rl, n_replicates=n_replicates, rng=rng)
    diffs = acc / len(sub_data)

    lo, hi = _percentile_ci(diffs)
    sig = lo > 0.0 or hi < 0.0
    winner = "A" if hi < 0.0 else ("B" if lo > 0.0 else "tie")
    return {
        "metric": "kitab_macro_cer_unrounded",
        "subsets": sorted(subset_names),
        "point_a": pt_a,
        "point_b": pt_b,
        "diff_a_minus_b": pt_diff,
        "ci95": [lo, hi],
        "significant": sig,
        "winner": winner,
        "n_replicates": n_replicates,
        "seed": seed,
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(x) for x in obj]
    return obj


# --------------------------------------------------------------------------- directory scoring & sensitivity slices
def score_model_dir(
    pred_dir: Path,
    *,
    lock: dict[str, Any],
    dev_ids_map: dict[str, set[str]] | None = None,
    contamination_map: dict[str, dict[str, set[str]]] | None = None,
    data_dir: Path | None = None,
    hyp_field: str = "hyp",
    teds_jobs: int = 1,
    with_teds: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Score every locked ``<dataset>.jsonl`` inside ``pred_dir`` plus sensitivity slices."""
    per_dataset: dict[str, dict[str, Any]] = {}
    sensitivity: dict[str, dict[str, Any]] = {}

    for jsonl_path in sorted(pred_dir.glob("*.jsonl")):
        ds_name = jsonl_path.stem
        if ds_name not in lock["datasets"]:
            continue
        spec = lock["datasets"][ds_name]
        rows, n_errors = load_prediction_rows(
            jsonl_path,
            dataset_name=ds_name,
            lock=lock,
            data_dir=data_dir,
            hyp_field=hyp_field,
            strict=strict,
        )
        include_tash = spec["track"] == "turath_case_study"
        per_dataset[ds_name] = score_dataset_rows(
            rows,
            recipe=spec["recipe"],
            teds_jobs=teds_jobs,
            with_teds=with_teds,
            n_errors=n_errors,
            include_tashkeel=include_tash,
        )

        # Sensitivity slices: never-seen & contamination-clean subsets
        ds_sens: dict[str, Any] = {}
        if dev_ids_map and ds_name in dev_ids_map:
            dev_set = dev_ids_map[ds_name]
            unseen_rows = [r for r in rows if r["id"] not in dev_set]
            if 0 < len(unseen_rows) < len(rows):
                unseen_err = sum(1 for r in unseen_rows if r["is_error"])
                s_unseen = score_dataset_rows(
                    unseen_rows,
                    recipe=spec["recipe"],
                    teds_jobs=teds_jobs,
                    with_teds=with_teds,
                    n_errors=unseen_err,
                )
                ds_sens["never_seen"] = _strip_private(s_unseen)
        if contamination_map and ds_name in contamination_map:
            for slice_label, flagged_ids in contamination_map[ds_name].items():
                clean_rows = [r for r in rows if r["id"] not in flagged_ids]
                if 0 < len(clean_rows) < len(rows):
                    clean_err = sum(1 for r in clean_rows if r["is_error"])
                    s_clean = score_dataset_rows(
                        clean_rows,
                        recipe=spec["recipe"],
                        teds_jobs=teds_jobs,
                        with_teds=with_teds,
                        n_errors=clean_err,
                    )
                    ds_sens[slice_label] = _strip_private(s_clean)
        if ds_sens:
            sensitivity[ds_name] = ds_sens

    return {
        "pred_dir": str(pred_dir),
        "hyp_field": hyp_field,
        "datasets": per_dataset,
        "kitab_summary": summarize_kitab_groups(per_dataset),
        "sensitivity": sensitivity,
    }


def load_dev_ids(path: Path = DEFAULT_DEV_IDS_PATH) -> dict[str, set[str]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {ds: set(info["dev_ids"]) for ds, info in data.get("datasets", {}).items()}


def load_contamination_slices(path: Path | None) -> dict[str, dict[str, set[str]]]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, set[str]]] = {}
    for ds, info in data.get("datasets", {}).items():
        w_ids = set(info.get("waraqa_flagged_ids", []))
        n_ids = set(info.get("nuqta_flagged_ids", []))
        slices: dict[str, set[str]] = {}
        if w_ids:
            slices["clean_waraqa"] = w_ids
        if n_ids:
            slices["clean_nuqta"] = n_ids
        if w_ids or n_ids:
            slices["clean_both"] = w_ids | n_ids
        if slices:
            out[ds] = slices
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="one or more model prediction directories (named by dir name)")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    ap.add_argument("--contamination", type=Path, help="optional contamination_audit.json for clean-subset slices")
    ap.add_argument("--data-dir", type=Path, help="optional local parquet mirror")
    ap.add_argument("--hyp-field", default="hyp", help="JSONL field to score (default: hyp)")
    ap.add_argument("--teds-jobs", type=int, default=4)
    ap.add_argument("--no-teds", action="store_true")
    ap.add_argument(
        "--allow-partial", action="store_true", help="skip strict locked-ID coverage check (smoke tests only)"
    )
    ap.add_argument("--bootstrap", type=int, default=10_000, help="paired bootstrap replicates (0 to disable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diff", type=Path, help="optional baseline prediction directory for version-to-version diff")
    ap.add_argument("--json", type=Path, help="write full machine-readable scores JSON")
    args = ap.parse_args(argv)

    verify_vendor_digests()
    lock = load_lock(args.lock)
    dev_map = load_dev_ids(args.dev_ids)
    contam_map = load_contamination_slices(args.contamination)

    all_dirs = [args.diff, *args.dirs] if args.diff is not None else list(args.dirs)
    scored: dict[str, dict[str, Any]] = {}
    for d in all_dirs:
        label = d.name
        if label in scored:
            label = f"{d.parent.name}/{d.name}"
        scored[label] = score_model_dir(
            d,
            lock=lock,
            dev_ids_map=dev_map,
            contamination_map=contam_map,
            data_dir=args.data_dir,
            hyp_field=args.hyp_field,
            teds_jobs=args.teds_jobs,
            with_teds=not args.no_teds,
            strict=not args.allow_partial,
        )
        print(f"\n=== {label} ({d}) ===")
        for ds_name, s in scored[label]["datasets"].items():
            extra = ""
            if s["recipe"] == "misraj" and "mars" in s:
                sp = s["symmetric_plain"]
                extra = (
                    f"  TEDS={s['teds']:.2f}  MARS={s['mars']:.2f}"
                    f"  PlainCER={100 * sp['kitab_cer']:.2f}% (med {100 * sp['kitab_page_median']:.2f}%)"
                    f"  TokF1={100 * sp['token_multiset_f1']:.2f}%"
                )
            print(
                f"  {ds_name:<22} n={s['samples']:>4}  CER={100 * s['cer']:6.2f}%  "
                f"Exact={100 * s['exact_letter_cer']:6.2f}%  runaways={s['runaways']}  err={s['errors']}{extra}"
            )
        for gname, gs in scored[label]["kitab_summary"].items():
            print(
                f"  >> {gname:<18} official_2dp={100 * gs['cer_official_2dp']:.2f}%  "
                f"unrounded={100 * gs['cer_unrounded']:.3f}%  (n={gs['items']})"
            )

    comparisons: dict[str, Any] = {}
    row_winners: dict[str, Any] = {"datasets": {}, "kitab_macro": {}}
    labels = list(scored.keys())
    if args.bootstrap > 0 and len(labels) >= 2:
        # Compute all unordered pairwise comparisons (vectorized numpy makes 10k replicates ~15ms each).
        for i, lbl_a in enumerate(labels):
            for lbl_b in labels[i + 1 :]:
                key = f"{lbl_a}__vs__{lbl_b}"
                comp: dict[str, Any] = {"model_a": lbl_a, "model_b": lbl_b, "datasets": {}, "kitab_macro": {}}
                ds_a = scored[lbl_a]["datasets"]
                ds_b = scored[lbl_b]["datasets"]
                shared = sorted(set(ds_a) & set(ds_b))
                for ds_name in shared:
                    item_comp: dict[str, Any] = {
                        "cer": paired_bootstrap_cer_diff(
                            ds_a[ds_name], ds_b[ds_name], n_replicates=args.bootstrap, seed=args.seed
                        ),
                        "exact_letter_cer": paired_bootstrap_cer_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            eds_key="_exact_eds",
                            ref_len_key="_exact_ref_lens",
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        ),
                    }
                    if ds_a[ds_name]["recipe"] == "misraj":
                        item_comp["symmetric_plain_kitab_cer"] = paired_bootstrap_cer_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            eds_key="_plain_kitab_eds",
                            ref_len_key="_plain_kitab_ref_lens",
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                        if not args.no_teds and "_teds" in ds_a[ds_name] and "_teds" in ds_b[ds_name]:
                            item_comp["teds"] = paired_bootstrap_teds_diff(
                                ds_a[ds_name], ds_b[ds_name], n_replicates=args.bootstrap, seed=args.seed
                            )
                    comp["datasets"][ds_name] = item_comp

                for gname, members in (
                    ("kitab_all_13", DATASET_GROUPS["kitab"]),
                    ("kitab_printed_5", DATASET_GROUPS["kitab_printed"]),
                    ("kitab_oos_8", DATASET_GROUPS["kitab_oos"]),
                ):
                    if all(m in shared for m in members):
                        comp["kitab_macro"][gname] = paired_bootstrap_kitab_macro_diff(
                            ds_a, ds_b, members, n_replicates=args.bootstrap, seed=args.seed
                        )
                comparisons[key] = comp

        # Determine statistically backed row winners (bold ONLY when #1 beats #2 with 95% CI excluding 0).
        all_ds = sorted({ds for m in scored.values() for ds in m["datasets"]})
        for ds_name in all_ds:
            candidates = [
                (lbl, scored[lbl]["datasets"][ds_name]["cer"]) for lbl in labels if ds_name in scored[lbl]["datasets"]
            ]
            if len(candidates) >= 2:
                candidates.sort(key=lambda x: x[1])
                best_lbl, second_lbl = candidates[0][0], candidates[1][0]
                diff_res = paired_bootstrap_cer_diff(
                    scored[best_lbl]["datasets"][ds_name],
                    scored[second_lbl]["datasets"][ds_name],
                    n_replicates=args.bootstrap,
                    seed=args.seed,
                )
                row_winners["datasets"][ds_name] = {
                    "best": best_lbl,
                    "runner_up": second_lbl,
                    "bold_winner": best_lbl if diff_res["winner"] == "A" else None,
                    "ci95_diff": diff_res["ci95"],
                }
        for gname, members in (
            ("kitab_all_13", DATASET_GROUPS["kitab"]),
            ("kitab_printed_5", DATASET_GROUPS["kitab_printed"]),
            ("kitab_oos_8", DATASET_GROUPS["kitab_oos"]),
        ):
            candidates = [
                (lbl, scored[lbl]["kitab_summary"][gname]["cer_unrounded"])
                for lbl in labels
                if gname in scored[lbl]["kitab_summary"]
            ]
            if len(candidates) >= 2:
                candidates.sort(key=lambda x: x[1])
                best_lbl, second_lbl = candidates[0][0], candidates[1][0]
                diff_res = paired_bootstrap_kitab_macro_diff(
                    scored[best_lbl]["datasets"],
                    scored[second_lbl]["datasets"],
                    members,
                    n_replicates=args.bootstrap,
                    seed=args.seed,
                )
                row_winners["kitab_macro"][gname] = {
                    "best": best_lbl,
                    "runner_up": second_lbl,
                    "bold_winner": best_lbl if diff_res["winner"] == "A" else None,
                    "ci95_diff": diff_res["ci95"],
                }

    payload = {
        "schema_version": 1,
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_seed": args.seed,
        "models": {k: _strip_private(v) for k, v in scored.items()},
        "comparisons": comparisons,
        "row_winners": row_winners,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
