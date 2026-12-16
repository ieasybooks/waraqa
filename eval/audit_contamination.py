"""Full-suite training-data contamination audit across all locked benchmarks (4,222 external + Al-Ghayah-50).

Screens every locked benchmark item against a versioned inventory of Waraqa training sources using:
  1. Waraqa's ``base_text`` 5-word n-gram rule (matching ``data/build_corpus.py``).
  2. Nuqta's 50-character KITAB-normalized shingle rule (>= 50% shingle overlap), run BOTH per unit
     AND across concatenated source streams (so short lines in ``corpus.txt`` and shuffled multi-line
     Stage 3 pages sorted by numeric line index cannot evade 50-char shingles!).
  3. Word-boundary substring screening for short items (< 50 chars and < 5 words).

Separately tracks:
  - Active Waraqa training sources (``corpus.txt``, ``stage2_train``, ``stage3_train``, ``v4_freococo``, ``v4_seemorg``)
  - Validation & unmerged stage source pools (``stage2_val``, ``stage3_val``, ``stage2_lines/*``, ``stage3_lines/*``)
  - v1 development exposure from ``eval/dev_ids.json`` (``previously_evaluated`` vs ``same_book_or_cluster``)
  - Nuqta's vendored ``excluded_ids.json`` (114 PATS text overlaps) AND dataset-level upstream disclosures
    from Nuqta's pinned README (``9274f2a``) and paper (``arXiv:2612.03484`` pp. 6-8) + Ketab OCR v9 base model.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_waraqa import (  # noqa: E402
    DATASET_GROUPS,
    DEFAULT_LOCK_PATH,
    atomic_write_json,
    load_lock,
    load_locked_references,
)
from eval.score_suite import DEFAULT_DEV_IDS_PATH, VENDOR_DIR, strip_markup_keep_cells  # noqa: E402
from eval.vendor.kitab_official import preprocess_arabic_text_ocr  # noqa: E402
from waraqa.alphabet import base_text  # noqa: E402

ACTIVE_TRAIN_SOURCES: tuple[tuple[str, str], ...] = (
    ("corpus.txt", "lines"),
    ("stage2_train/labels.tsv", "tsv"),
    ("stage3_train/labels.tsv", "tsv"),
    ("v4_freococo/labels.tsv", "tsv"),
    ("v4_seemorg/labels.tsv", "tsv"),
)
VAL_SOURCES: tuple[tuple[str, str], ...] = (
    ("stage2_val/labels.tsv", "tsv"),
    ("stage3_val/labels.tsv", "tsv"),
)
POOL_GLOBS: tuple[str, ...] = (
    "stage2_lines/*/labels.tsv",
    "stage3_lines/*/labels.tsv",
)

# Matches page prefix + numeric line index at end of filename (e.g., foo_r00096_000608.png -> ("foo_r00096", 608))
_PAGE_LINE_RE = re.compile(r"^(.*?)[_-](\d+)\.[A-Za-z0-9]+$")

# Upstream dataset-level overlap disclosures (pinned Nuqta README 9274f2a & paper arXiv:2612.03484 pp. 6-8)
NUQTA_UPSTREAM_DATASET_DISCLOSURES: dict[str, dict[str, Any]] = {
    "kitab_patsocr": {
        "text_excluded_ids_json": 114,
        "provenance_status": "item_level_text_exclusions_published",
        "note": (
            "114 PATS-OCR lines excluded via excluded_ids.json "
            "(>=50% 50-char shingle overlap with Nuqta synthetic/Wikisource data)."
        ),
    },
    "kitab_historicalbooks": {
        "shared_source_images": 10,
        "retained_in_training": 10,
        "provenance_status": "all_source_images_in_nuqta_training",
        "note": (
            "Nuqta README (9274f2a) & paper (arXiv:2612.03484 §7) confirm all 10/10 "
            "HistoricalBooks source images entered training."
        ),
    },
    "kitab_khattparagraph": {
        "shared_source_images": 200,
        "provenance_status": "shared_source_corpus_disclosed_without_item_ids",
        "note": (
            "Nuqta README (9274f2a) discloses historical source overlap across the 200 "
            "KHATT-paragraph images (distinct from 114 PATS text exclusions)."
        ),
    },
    "kitab_muharaf": {
        "retained_in_training": 15,
        "provenance_status": "retained_training_images_without_item_ids",
        "note": (
            "Nuqta paper (arXiv:2612.03484 §7) reports 15 retained Muharaf training images (item IDs not published)."
        ),
    },
    "misraj_dococr": {
        "dev_panel_items": 60,
        "provenance_status": "dev_panel_and_checkpoint_selection_disclosed",
        "note": (
            "Nuqta paper (arXiv:2612.03484 §7) discloses a 60-page Misraj dev panel and "
            "checkpoint selection using KITAB & Misraj scores."
        ),
    },
    "kitab_khatt": {
        "dev_panel_items": 20,
        "provenance_status": "dev_panel_disclosed",
        "note": "Nuqta paper (arXiv:2612.03484 §7) discloses a 20-item KHATT dev panel.",
    },
}


def _norm_words(text: str) -> list[str]:
    return [w for w in base_text(text).lower().split() if w]


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    words = _norm_words(text)
    if len(words) < 5:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def _shingles_50(kitab_norm: str) -> set[str]:
    if len(kitab_norm) < 50:
        return set()
    return {kitab_norm[i : i + 50] for i in range(len(kitab_norm) - 49)}


def _iter_tsv_ordered_units(path: Path) -> Iterator[str]:
    """Yield individual TSV lines AND numerically ordered adjacent-line page runs (gap <= 1)."""
    by_page: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            img_rel, txt = line.split("\t", 1)
            txt = txt.strip()
            if not txt:
                continue
            yield txt
            fname = Path(img_rel).name
            m = _PAGE_LINE_RE.match(fname)
            if m:
                by_page[m.group(1)].append((int(m.group(2)), txt))

    for items in by_page.values():
        if len(items) <= 1:
            continue
        # Restore exact numeric line order (fixes shuffled Stage 3 TSVs) and split on gaps > 1.
        items.sort(key=lambda x: x[0])
        run: list[str] = [items[0][1]]
        prev_idx = items[0][0]
        for cur_idx, txt in items[1:]:
            if cur_idx - prev_idx <= 1:
                run.append(txt)
            else:
                if len(run) > 1:
                    yield " ".join(run)
                run = [txt]
            prev_idx = cur_idx
        if len(run) > 1:
            yield " ".join(run)


def _iter_source_units(path: Path, kind: str) -> Iterator[str]:
    if kind == "lines":
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    yield s
    elif kind == "tsv":
        yield from _iter_tsv_ordered_units(path)
    else:
        raise ValueError(f"unknown source kind {kind!r}")


def _scan_sources(
    sources: list[tuple[str, Path, str]],
    *,
    all_bench_5grams: set[tuple[str, ...]],
    first_words: set[str],
    all_bench_shingles: set[str],
    shingle_prefixes: set[str],
    short_word_tuples: dict[tuple[str, ...], list[str]],
    short_first_words: set[str],
) -> tuple[dict[tuple[str, ...], set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], int]:
    """Stream training sources once for 5-grams, per-unit shingles, stream shingles, and short substrings."""
    found_5g: dict[tuple[str, ...], set[str]] = defaultdict(set)
    found_unit_sh: dict[str, set[str]] = defaultdict(set)
    found_stream_sh: dict[str, set[str]] = defaultdict(set)
    found_short_sub: dict[str, set[str]] = defaultdict(set)
    max_short_len = max((len(t) for t in short_word_tuples), default=0)
    unit_count = 0

    for rel, path, kind in sources:
        # Maintain a sliding 49-char overlap across consecutive units in the same source file
        # so 50-char shingles spanning short lines in corpus.txt are caught cleanly with O(1) RAM!
        stream_tail = ""
        for text in _iter_source_units(path, kind):
            unit_count += 1
            words = _norm_words(text)
            n_w = len(words)
            if n_w >= 5:
                for i in range(n_w - 4):
                    if words[i] in first_words:
                        ng = (words[i], words[i + 1], words[i + 2], words[i + 3], words[i + 4])
                        if ng in all_bench_5grams:
                            found_5g[ng].add(rel)

            kn = preprocess_arabic_text_ocr(text)
            if max_short_len > 0 and kn:
                kn_words = kn.split()
                n_kw = len(kn_words)
                for i, w in enumerate(kn_words):
                    if w not in short_first_words:
                        continue
                    upper = min(max_short_len, n_kw - i)
                    for span in range(1, upper + 1):
                        tup = tuple(kn_words[i : i + span])
                        if tup in short_word_tuples:
                            for key in short_word_tuples[tup]:
                                found_short_sub[key].add(rel)

            # Per-unit 50-char shingles
            n_kn = len(kn)
            if n_kn >= 50:
                for i in range(n_kn - 49):
                    if kn[i : i + 12] in shingle_prefixes:
                        sh = kn[i : i + 50]
                        if sh in all_bench_shingles:
                            found_unit_sh[sh].add(rel)
                            found_stream_sh[sh].add(rel)

            # Stream-bridged 50-char shingles ONLY for sequential text files (corpus.txt),
            # where consecutive lines < 50 chars can split a passage; TSV files already emit
            # numerically ordered same-page runs via _iter_tsv_ordered_units without false cross-page joins.
            if kind == "lines" and kn:
                joined = f"{stream_tail} {kn}" if stream_tail else kn
                if len(joined) >= 50:
                    start_i = max(0, len(stream_tail) - 48) if stream_tail else 0
                    for i in range(start_i, len(joined) - 49):
                        if joined[i : i + 12] in shingle_prefixes:
                            sh = joined[i : i + 50]
                            if sh in all_bench_shingles:
                                found_stream_sh[sh].add(rel)
                stream_tail = joined[-49:]

    return found_5g, found_unit_sh, found_stream_sh, found_short_sub, unit_count


def run_contamination_audit(
    *,
    lock: dict[str, Any],
    data_root: Path,
    dataset_names: list[str],
    data_dir: Path | None = None,
    dev_ids_path: Path = DEFAULT_DEV_IDS_PATH,
    allow_missing_sources: bool = False,
) -> dict[str, Any]:
    """Audit all requested locked datasets against Waraqa training sources, dev exposure, and competitor disclosures."""
    active_sources: list[tuple[str, Path, str]] = []
    missing_active: list[str] = []
    for rel, kind in ACTIVE_TRAIN_SOURCES:
        p = data_root / rel
        if p.is_file():
            active_sources.append((rel, p, kind))
        else:
            missing_active.append(rel)

    if missing_active and not allow_missing_sources:
        raise FileNotFoundError(
            f"missing required active Waraqa training sources under {data_root}: {missing_active}. "
            "Pass --allow-missing-sources only for synthetic tests."
        )

    val_and_pool_sources: list[tuple[str, Path, str]] = []
    for rel, kind in VAL_SOURCES:
        p = data_root / rel
        if p.is_file():
            val_and_pool_sources.append((rel, p, kind))
    for pattern in POOL_GLOBS:
        for p in sorted(data_root.glob(pattern)):
            if p.is_file():
                rel = str(p.relative_to(data_root))
                val_and_pool_sources.append((rel, p, "tsv"))

    nuqta_excluded_raw = json.loads((VENDOR_DIR / "nuqta_excluded_ids.json").read_text(encoding="utf-8"))
    nuqta_excluded = {k: set(v) for k, v in nuqta_excluded_raw.items() if not k.startswith("_")}
    dev_data = json.loads(dev_ids_path.read_text(encoding="utf-8")) if dev_ids_path.is_file() else {"datasets": {}}

    # 1. Pre-index every benchmark item's 5-grams, 50-char shingles, and short word sequences.
    item_meta: dict[str, dict[str, dict[str, Any]]] = {}
    all_bench_5grams: set[tuple[str, ...]] = set()
    all_bench_shingles: set[str] = set()
    short_word_tuples: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for ds_name in dataset_names:
        spec = lock["datasets"][ds_name]
        refs = load_locked_references(ds_name, lock, data_dir=data_dir)
        ds_items: dict[str, dict[str, Any]] = {}
        for sid, raw_ref in refs.items():
            clean_ref = strip_markup_keep_cells(raw_ref) if spec["recipe"] == "misraj" else raw_ref
            ng5 = _word_5grams(clean_ref)
            kn = preprocess_arabic_text_ocr(clean_ref)
            sh50 = _shingles_50(kn)
            all_bench_5grams.update(ng5)
            all_bench_shingles.update(sh50)
            short_key = None
            if len(kn) < 50 and len(ng5) == 0 and kn:
                tup = tuple(kn.split())
                if tup:
                    short_key = f"{ds_name}/{sid}"
                    short_word_tuples[tup].append(short_key)
            ds_items[sid] = {"ng5": ng5, "sh50": sh50, "short_key": short_key}
        item_meta[ds_name] = ds_items

    first_words = {ng[0] for ng in all_bench_5grams}
    shingle_prefixes = {s[:12] for s in all_bench_shingles}
    short_first_words = {tup[0] for tup in short_word_tuples}

    # 2. Stream active training sources, then validation & stage source pools separately.
    a_5g, a_unit_sh, a_stream_sh, a_short, active_units = _scan_sources(
        active_sources,
        all_bench_5grams=all_bench_5grams,
        first_words=first_words,
        all_bench_shingles=all_bench_shingles,
        shingle_prefixes=shingle_prefixes,
        short_word_tuples=short_word_tuples,
        short_first_words=short_first_words,
    )
    p_5g, p_unit_sh, p_stream_sh, p_short, pool_units = _scan_sources(
        val_and_pool_sources,
        all_bench_5grams=all_bench_5grams,
        first_words=first_words,
        all_bench_shingles=all_bench_shingles,
        shingle_prefixes=shingle_prefixes,
        short_word_tuples=short_word_tuples,
        short_first_words=short_first_words,
    )

    # 3. Aggregate per-dataset flags cleanly without conflating categories.
    results_by_ds: dict[str, Any] = {}
    for ds_name in dataset_names:
        ds_items = item_meta[ds_name]
        w_5g_ids: list[str] = []
        w_unit_sh_ids: list[str] = []
        w_stream_sh_ids: list[str] = []
        w_short_sub_ids: list[str] = []
        w_active_any_ids: list[str] = []
        w_pool_only_ids: list[str] = []
        active_src_counts: dict[str, int] = defaultdict(int)
        pool_src_counts: dict[str, int] = defaultdict(int)
        sample_hits: dict[str, dict[str, Any]] = {}

        for sid, info in ds_items.items():
            ng5: set[tuple[str, ...]] = info["ng5"]
            sh50: set[str] = info["sh50"]
            skey: str | None = info["short_key"]

            m_ng = [ng for ng in ng5 if ng in a_5g]
            m_ush = [sh for sh in sh50 if sh in a_unit_sh]
            m_ssh = [sh for sh in sh50 if sh in a_stream_sh]
            u_ratio = (len(m_ush) / len(sh50)) if sh50 else 0.0
            s_ratio = (len(m_ssh) / len(sh50)) if sh50 else 0.0

            is_5g = len(m_ng) > 0
            is_ush = bool(sh50) and u_ratio >= 0.50
            is_ssh = bool(sh50) and s_ratio >= 0.50
            is_short = skey is not None and skey in a_short

            if is_5g:
                w_5g_ids.append(sid)
            if is_ush:
                w_unit_sh_ids.append(sid)
            if is_ssh:
                w_stream_sh_ids.append(sid)
            if is_short:
                w_short_sub_ids.append(sid)

            is_active_hit = is_5g or is_ush or is_ssh
            if is_active_hit:
                w_active_any_ids.append(sid)
                srcs: set[str] = set()
                for ng in m_ng:
                    srcs.update(a_5g[ng])
                for sh in m_ssh:
                    srcs.update(a_stream_sh[sh])
                for s in srcs:
                    active_src_counts[s] += 1
                sample_hits[sid] = {
                    "matched_5grams": len(m_ng),
                    "total_5grams": len(ng5),
                    "unit_shingle50_ratio": round(u_ratio, 4),
                    "stream_shingle50_ratio": round(s_ratio, 4),
                    "sources": sorted(srcs),
                }

            # Also check val + unmerged stage pools
            pm_ng = [ng for ng in ng5 if ng in p_5g]
            pm_ssh = [sh for sh in sh50 if sh in p_stream_sh]
            p_ratio = (len(pm_ssh) / len(sh50)) if sh50 else 0.0
            if (len(pm_ng) > 0 or (bool(sh50) and p_ratio >= 0.50)) and not is_active_hit:
                w_pool_only_ids.append(sid)
                psrcs: set[str] = set()
                for ng in pm_ng:
                    psrcs.update(p_5g[ng])
                for sh in pm_ssh:
                    psrcs.update(p_stream_sh[sh])
                for s in psrcs:
                    pool_src_counts[s] += 1

        nuqta_text_ids = sorted(nuqta_excluded.get(ds_name, set()) & set(ds_items.keys()))
        dev_info = dev_data.get("datasets", {}).get(ds_name, {})
        dev_ids = sorted(set(dev_info.get("dev_ids", [])) & set(ds_items.keys()))

        # All item-level flagged IDs across Waraqa active+pool text screens & Nuqta item-level exclusions.
        w_all_text_ids = sorted(set(w_active_any_ids) | set(w_pool_only_ids))
        unflagged_ids = sorted(set(ds_items.keys()) - (set(w_all_text_ids) | set(nuqta_text_ids)))
        upstream_disc = NUQTA_UPSTREAM_DATASET_DISCLOSURES.get(ds_name)
        has_unresolved_upstream = bool(
            upstream_disc
            and upstream_disc.get("provenance_status")
            in (
                "all_source_images_in_nuqta_training",
                "shared_source_corpus_disclosed_without_item_ids",
                "retained_training_images_without_item_ids",
            )
        )

        results_by_ds[ds_name] = {
            "total_items": len(ds_items),
            "waraqa_active_5gram_hits": len(w_5g_ids),
            "waraqa_active_unit_shingle50_hits": len(w_unit_sh_ids),
            "waraqa_active_stream_shingle50_hits": len(w_stream_sh_ids),
            "waraqa_active_short_substring_hits": len(w_short_sub_ids),
            "waraqa_active_flagged_count": len(w_active_any_ids),
            "waraqa_active_flagged_ids": w_active_any_ids,
            "waraqa_pool_or_val_only_count": len(w_pool_only_ids),
            "waraqa_pool_or_val_only_ids": w_pool_only_ids,
            "waraqa_flagged_ids": w_all_text_ids,
            "waraqa_active_source_counts": dict(sorted(active_src_counts.items())),
            "waraqa_pool_source_counts": dict(sorted(pool_src_counts.items())),
            "waraqa_dev_exposed_count": len(dev_ids),
            "nuqta_text_excluded_count": len(nuqta_text_ids),
            "nuqta_flagged_ids": nuqta_text_ids,
            "nuqta_upstream_dataset_disclosure": upstream_disc,
            "has_unresolved_upstream_provenance": has_unresolved_upstream,
            "unflagged_by_available_screens_count": len(unflagged_ids),
            "sample_hit_details": dict(list(sample_hits.items())[:25]),
        }

    return {
        "schema_version": 2,
        "training_data_root": str(data_root),
        "active_sources_scanned": [rel for rel, _, _ in active_sources],
        "active_sources_missing": missing_active,
        "val_and_pool_sources_scanned": [rel for rel, _, _ in val_and_pool_sources],
        "active_units_scanned": active_units,
        "val_and_pool_units_scanned": pool_units,
        "model_provenance_disclosures": {
            "waraqa_base_weights": (
                "Waraqa v1 line reader warm-started from iw4p/ketab-ocr pytorch/v9.safetensors (NOTICE:13). "
                "The upstream Ketab OCR v9 Persian/Arabic base corpus is external and not available locally "
                "for n-gram screening."
            ),
            "waraqa_layout_synthetic": (
                "data/synth_turath contains synthetic page layout bounding boxes only (no OCR line transcriptions); "
                "its generator draws text from data/corpus.txt which is screened above."
            ),
            "waraqa_checkpoint_note": (
                "Published models/v1.onnx corresponds to the Stage 4 (v4) training iteration over "
                "corpus.txt + stage2_train + stage3_train + v4_freococo + v4_seemorg."
            ),
        },
        "competitor_disclosures": {
            "nuqta_ocr": {
                "readme_commit": "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6",
                "pats_text_exclusions": 114,
                "readme_shared_source_kitab_images": 234,
                "paper_arxiv": "2612.03484",
                "paper_source_image_matches": 468,
                "paper_removed_before_training": 443,
                "paper_retained_in_training": 25,
                "paper_dev_panel": "60 Misraj pages + 20 KHATT items; checkpoint selection used KITAB & Misraj scores.",
            },
            "qari_0_4_0": {
                "note": (
                    "Qari-OCR-0.4.0 training data includes ~45,000 Seemorg examples; "
                    "Seemorg-20 is therefore demoted to a disclosed legacy diagnostic."
                ),
            },
        },
        "datasets": results_by_ds,
    }


def render_contamination_markdown(audit: dict[str, Any]) -> str:
    """Render human-readable ``CONTAMINATION.md`` separating text overlap, dev exposure, and upstream provenance."""
    lines = [
        "# Benchmark Contamination, Dev Exposure & Provenance Audit",
        "",
        "Screens all **4,222** locked external benchmark items plus **Al-Ghayah-50** (4,272 items total) against",
        "Waraqa's local training sources using BOTH Waraqa's 5-word `base_text` n-gram rule AND Nuqta's",
        "50-character KITAB-normalized shingle rule (>= 50% overlap, evaluated both per unit and across",
        "concatenated source streams with numerically ordered page lines).",
        "",
        "## Model & Source Provenance",
        "",
        f"- **Active Waraqa training sources ({len(audit['active_sources_scanned'])}):** "
        + ", ".join(f"`{s}`" for s in audit["active_sources_scanned"]),
        f"- **Validation & unmerged stage line pools ({len(audit['val_and_pool_sources_scanned'])}):** "
        + ", ".join(f"`{s}`" for s in audit["val_and_pool_sources_scanned"]),
        f"- **Base model warm start:** {audit['model_provenance_disclosures']['waraqa_base_weights']}",
        f"- **Synthetic layout data:** {audit['model_provenance_disclosures']['waraqa_layout_synthetic']}",
        f"- **Checkpoint provenance:** {audit['model_provenance_disclosures']['waraqa_checkpoint_note']}",
        "",
        "## Per-Dataset Overlap & Exposure Table",
        "",
        (
            "| Dataset | n | Waraqa 5-gram | Waraqa Shingle-50 (stream) | Waraqa Active Any | "
            "Val/Pool Only | Waraqa Dev (`dev_ids`) | Nuqta Text Excl. | Unflagged by Avail. Screens | "
            "Short (<50ch) Substring |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_name, info in audit["datasets"].items():
        caveat = " *" if info["has_unresolved_upstream_provenance"] else ""
        lines.append(
            f"| `{ds_name}` | {info['total_items']} | {info['waraqa_active_5gram_hits']} | "
            f"{info['waraqa_active_stream_shingle50_hits']} | {info['waraqa_active_flagged_count']} | "
            f"{info['waraqa_pool_or_val_only_count']} | {info['waraqa_dev_exposed_count']} | "
            f"{info['nuqta_text_excluded_count']} | {info['unflagged_by_available_screens_count']}{caveat} | "
            f"{info['waraqa_active_short_substring_hits']} |"
        )

    lines.extend(
        [
            "",
            "*`*` Datasets marked with an asterisk have dataset-level upstream source-image or retained-training",
            'disclosures without item-level ID lists; "Unflagged by Avail. Screens" only removes item-level',
            "flags available locally and MUST NOT be interpreted as proven zero-overlap for all models.*",
            "",
            "## Upstream Competitor Provenance Disclosures",
            "",
        ]
    )
    nq = audit["competitor_disclosures"]["nuqta_ocr"]
    lines.extend(
        [
            f"- **Nuqta OCR (README `{nq['readme_commit'][:12]}` + paper arXiv:{nq['paper_arxiv']} pp. 6–8):**",
            f"  - Item-level text exclusions (`excluded_ids.json`): **{nq['pats_text_exclusions']}** PATS-OCR lines.",
            f"  - Shared-source KITAB images (README): **{nq['readme_shared_source_kitab_images']}** "
            "(separate from the 114 PATS text exclusions).",
            f"  - Source-image audit (paper): **{nq['paper_source_image_matches']}** matches "
            f"(**{nq['paper_removed_before_training']}** removed before training, "
            f"**{nq['paper_retained_in_training']}** retained: 10 HistoricalBooks + 15 Muharaf).",
            f"  - Dev panel & checkpoint selection: {nq['paper_dev_panel']}",
            f"- **Qari-OCR-0.4.0:** {audit['competitor_disclosures']['qari_0_4_0']['note']}",
            "",
            "### Per-Dataset Upstream Notes",
            "",
        ]
    )
    for ds_name, disc in NUQTA_UPSTREAM_DATASET_DISCLOSURES.items():
        lines.append(f"- **`{ds_name}`** (`{disc['provenance_status']}`): {disc['note']}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Waraqa training data root")
    ap.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    ap.add_argument("--data-dir", type=Path, help="optional local parquet mirror")
    ap.add_argument("--sets", nargs="+", default=["all"], help="groups or dataset names to audit")
    ap.add_argument("--allow-missing-sources", action="store_true", help="allow missing active sources (tests only)")
    ap.add_argument("--json-out", type=Path, required=True, help="output contamination_audit.json")
    ap.add_argument("--md-out", type=Path, help="optional output CONTAMINATION.md")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    names: list[str] = []
    for s in args.sets:
        for ds in DATASET_GROUPS.get(s, [s]):
            if ds not in names:
                names.append(ds)

    audit = run_contamination_audit(
        lock=lock,
        data_root=args.data_root,
        dataset_names=names,
        data_dir=args.data_dir,
        dev_ids_path=args.dev_ids,
        allow_missing_sources=args.allow_missing_sources,
    )
    atomic_write_json(args.json_out, audit)
    print(f"Saved {args.json_out}")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_contamination_markdown(audit), encoding="utf-8")
        print(f"Saved {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
