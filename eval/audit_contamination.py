"""Full-suite training-data contamination audit across all locked benchmarks (4,222 external + Al-Ghayah-50).

Screens every locked benchmark item against all local Waraqa training text sources using BOTH:
  1. Waraqa's ``base_text`` 5-word n-gram rule (matching ``data/build_corpus.py``).
  2. Nuqta's 50-character KITAB-normalized shingle rule (>= 50% shingle overlap, matching
     ``eval/vendor/nuqta_excluded_ids.json``).

Also merges competitor overlap disclosures symmetrically:
  - Nuqta's vendored ``excluded_ids.json`` (114 PATS-OCR lines) + dated README / paper disclosures.
  - Qari-0.4.0's documented Seemorg training overlap.

Uses an inverted benchmark-first index so all 4,272 items x ~35 MB training text runs in a few
seconds with zero hash collisions and < 200 MB RAM.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.run_waraqa import DATASET_GROUPS, DEFAULT_LOCK_PATH, load_lock, load_locked_references
from eval.score_suite import VENDOR_DIR, strip_markup_keep_cells
from eval.vendor.kitab_official import preprocess_arabic_text_ocr
from waraqa.alphabet import base_text

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAINING_SOURCES: tuple[tuple[str, str], ...] = (
    ("corpus.txt", "lines"),
    ("stage2_train/labels.tsv", "tsv"),
    ("stage2_val/labels.tsv", "tsv"),
    ("stage3_train/labels.tsv", "tsv"),
    ("stage3_val/labels.tsv", "tsv"),
    ("v4_freococo/labels.tsv", "tsv"),
    ("v4_seemorg/labels.tsv", "tsv"),
)

_PAGE_PREFIX_RE = re.compile(r"^(.*?)[_-]\d+\.[A-Za-z0-9]+$")


def _norm_words(text: str) -> list[str]:
    return [w for w in base_text(text).lower().split() if w]


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    words = _norm_words(text)
    if len(words) < 5:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def _shingles_50(text: str) -> list[str]:
    norm = preprocess_arabic_text_ocr(text)
    if len(norm) < 50:
        return []
    return [norm[i : i + 50] for i in range(len(norm) - 49)]


def _iter_training_documents(data_root: Path) -> list[tuple[str, str]]:
    """Load training text units from ``data_root`` (lines for corpus.txt, lines + page-grouped passages for TSVs)."""
    docs: list[tuple[str, str]] = []
    for rel, kind in DEFAULT_TRAINING_SOURCES:
        path = data_root / rel
        if not path.is_file():
            continue
        if kind == "lines":
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    docs.append((rel, line))
        elif kind == "tsv":
            by_page: dict[str, list[str]] = defaultdict(list)
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "\t" not in line:
                    continue
                img_rel, txt = line.split("\t", 1)
                txt = txt.strip()
                if not txt:
                    continue
                docs.append((rel, txt))
                fname = Path(img_rel).name
                m = _PAGE_PREFIX_RE.match(fname)
                if m:
                    by_page[m.group(1)].append(txt)
            for page_lines in by_page.values():
                if len(page_lines) > 1:
                    docs.append((rel, " ".join(page_lines)))
    return docs


def run_contamination_audit(
    *,
    lock: dict[str, Any],
    data_root: Path,
    dataset_names: list[str],
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit all requested locked datasets against Waraqa training texts + competitor disclosures."""
    nuqta_excluded_raw = json.loads((VENDOR_DIR / "nuqta_excluded_ids.json").read_text(encoding="utf-8"))
    nuqta_excluded = {k: set(v) for k, v in nuqta_excluded_raw.items() if not k.startswith("_")}

    # 1. Pre-index every benchmark item's 5-grams, 50-char shingles, and short exact strings.
    item_meta: dict[str, dict[str, dict[str, Any]]] = {}
    all_bench_5grams: set[tuple[str, ...]] = set()
    all_bench_shingles: set[str] = set()
    all_bench_short_exact: set[str] = set()

    for ds_name in dataset_names:
        spec = lock["datasets"][ds_name]
        refs = load_locked_references(ds_name, lock, data_dir=data_dir)
        ds_items: dict[str, dict[str, Any]] = {}
        for sid, raw_ref in refs.items():
            clean_ref = strip_markup_keep_cells(raw_ref) if spec["recipe"] == "misraj" else raw_ref
            ng5 = _word_5grams(clean_ref)
            sh50 = set(_shingles_50(clean_ref))
            kitab_norm = preprocess_arabic_text_ocr(clean_ref)
            all_bench_5grams.update(ng5)
            all_bench_shingles.update(sh50)
            if 0 < len(kitab_norm) < 50:
                all_bench_short_exact.add(kitab_norm)
            ds_items[sid] = {
                "ng5": ng5,
                "sh50": sh50,
                "kitab_norm": kitab_norm,
            }
        item_meta[ds_name] = ds_items

    # 2. Single streaming pass over all Waraqa training sources.
    found_5grams: dict[tuple[str, ...], set[str]] = defaultdict(set)
    found_shingles: dict[str, set[str]] = defaultdict(set)
    found_short_exact: dict[str, set[str]] = defaultdict(set)

    # Pre-index first word of bench 5-grams and 12-char prefixes of bench 50-char shingles for fast skipping.
    first_words = {ng[0] for ng in all_bench_5grams}
    shingle_prefixes = {s[:12] for s in all_bench_shingles}

    present_sources = [rel for rel, _ in DEFAULT_TRAINING_SOURCES if (data_root / rel).is_file()]
    missing_sources = [rel for rel, _ in DEFAULT_TRAINING_SOURCES if not (data_root / rel).is_file()]

    docs = _iter_training_documents(data_root)
    for src_name, text in docs:
        words = _norm_words(text)
        if len(words) >= 5:
            for i in range(len(words) - 4):
                if words[i] in first_words:
                    ng = (words[i], words[i + 1], words[i + 2], words[i + 3], words[i + 4])
                    if ng in all_bench_5grams:
                        found_5grams[ng].add(src_name)

        kn = preprocess_arabic_text_ocr(text)
        if kn in all_bench_short_exact:
            found_short_exact[kn].add(src_name)
        n_kn = len(kn)
        if n_kn >= 50:
            for i in range(n_kn - 49):
                if kn[i : i + 12] in shingle_prefixes:
                    sh = kn[i : i + 50]
                    if sh in all_bench_shingles:
                        found_shingles[sh].add(src_name)

    # 3. Aggregate per-dataset overlap counts and flagged ID lists.
    results_by_ds: dict[str, Any] = {}
    for ds_name in dataset_names:
        ds_items = item_meta[ds_name]
        w_5gram_ids: list[str] = []
        w_shingle50_ids: list[str] = []
        w_short_exact_ids: list[str] = []
        w_any_ids: list[str] = []
        source_hits: dict[str, int] = defaultdict(int)
        hit_details: dict[str, dict[str, Any]] = {}

        for sid, info in ds_items.items():
            ng5: set[tuple[str, ...]] = info["ng5"]
            sh50: set[str] = info["sh50"]
            kn: str = info["kitab_norm"]

            matched_ng = [ng for ng in ng5 if ng in found_5grams]
            matched_sh = [sh for sh in sh50 if sh in found_shingles]
            sh_ratio = (len(matched_sh) / len(sh50)) if sh50 else 0.0
            is_5gram = len(matched_ng) > 0
            is_sh50 = bool(sh50) and sh_ratio >= 0.50
            is_short_exact = (not sh50) and (kn in found_short_exact)

            if is_5gram:
                w_5gram_ids.append(sid)
            if is_sh50:
                w_shingle50_ids.append(sid)
            if is_short_exact:
                w_short_exact_ids.append(sid)

            # Headline Waraqa flag = 5-gram hit OR 50-char shingle >= 50% hit.
            if is_5gram or is_sh50:
                w_any_ids.append(sid)
                srcs: set[str] = set()
                for ng in matched_ng:
                    srcs.update(found_5grams[ng])
                for sh in matched_sh:
                    srcs.update(found_shingles[sh])
                for s in srcs:
                    source_hits[s] += 1
                hit_details[sid] = {
                    "matched_5grams": len(matched_ng),
                    "total_5grams": len(ng5),
                    "shingle50_ratio": round(sh_ratio, 4),
                    "sources": sorted(srcs),
                }

        nuqta_ids = sorted(nuqta_excluded.get(ds_name, set()) & set(ds_items.keys()))
        both_flagged = sorted(set(w_any_ids) | set(nuqta_ids))
        total = len(ds_items)
        results_by_ds[ds_name] = {
            "total_items": total,
            "waraqa_5gram_hits": len(w_5gram_ids),
            "waraqa_shingle50_hits": len(w_shingle50_ids),
            "waraqa_short_exact_hits": len(w_short_exact_ids),
            "waraqa_flagged_count": len(w_any_ids),
            "waraqa_flagged_ids": w_any_ids,
            "waraqa_source_counts": dict(sorted(source_hits.items())),
            "nuqta_flagged_count": len(nuqta_ids),
            "nuqta_flagged_ids": nuqta_ids,
            "joint_flagged_count": len(both_flagged),
            "clean_both_count": total - len(both_flagged),
            "sample_hit_details": dict(list(hit_details.items())[:25]),
        }

    return {
        "schema_version": 1,
        "training_data_root": str(data_root),
        "training_sources_scanned": present_sources,
        "training_sources_missing": missing_sources,
        "training_documents_scanned": len(docs),
        "rules": {
            "waraqa_5gram": "Any >= 1 shared 5-word tuple after waraqa.alphabet.base_text() normalization",
            "nuqta_shingle50": ">= 50% of 50-char KITAB-normalized substrings shared with training text",
            "short_exact_diagnostic": (
                "Exact KITAB-normalized string match for items shorter than 50 chars (reported separately)"
            ),
        },
        "competitor_disclosures": {
            "nuqta_ocr": {
                "excluded_ids_json_commit": "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6",
                "excluded_ids_count": sum(len(v) for v in nuqta_excluded.values()),
                "readme_note": (
                    "Nuqta README reports 234 shared-source items across KITAB/Misraj corpora "
                    "(114 PATS-OCR in excluded_ids.json)."
                ),
                "paper_note": (
                    "Nuqta paper (arXiv:2612.03484 §7) reports 25 retained overlap items "
                    "plus a 60-page Misraj / 20-item KHATT dev panel."
                ),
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
    """Render human-readable ``CONTAMINATION.md`` report from audit JSON."""
    lines = [
        "# Benchmark Contamination & Overlap Audit",
        "",
        "This report screens all **4,222** locked external benchmark items plus **Al-Ghayah-50** (4,272 items total)",
        "against all Waraqa training text sources using **both**:",
        "1. **Waraqa 5-gram rule:** >= 1 shared 5-word `base_text` tuple.",
        (
            "2. **Nuqta 50-char shingle rule:** >= 50% of 50-character KITAB-normalized substrings "
            "present in training text."
        ),
        "",
        f"- **Training sources scanned:** {', '.join(f'`{s}`' for s in audit['training_sources_scanned'])}",
    ]
    if audit["training_sources_missing"]:
        lines.append(f"- **Missing local sources:** {', '.join(f'`{s}`' for s in audit['training_sources_missing'])}")
    lines.extend(
        [
            f"- **Training text units indexed:** {audit['training_documents_scanned']:,}",
            "",
            "## Per-Dataset Overlap Summary",
            "",
            (
                "| Dataset | Total | Waraqa 5-gram | Waraqa Shingle-50 (>=50%) | Waraqa Any | "
                "Nuqta Excluded (`excluded_ids.json`) | Clean for Both | Short (<50ch) Exact |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    tot_n = tot_5g = tot_sh = tot_wa = tot_nq = tot_cb = tot_se = 0
    for ds_name, info in audit["datasets"].items():
        tot_n += info["total_items"]
        tot_5g += info["waraqa_5gram_hits"]
        tot_sh += info["waraqa_shingle50_hits"]
        tot_wa += info["waraqa_flagged_count"]
        tot_nq += info["nuqta_flagged_count"]
        tot_cb += info["clean_both_count"]
        tot_se += info["waraqa_short_exact_hits"]
        lines.append(
            f"| `{ds_name}` | {info['total_items']} | {info['waraqa_5gram_hits']} | "
            f"{info['waraqa_shingle50_hits']} | {info['waraqa_flagged_count']} | "
            f"{info['nuqta_flagged_count']} | {info['clean_both_count']} | {info['waraqa_short_exact_hits']} |"
        )
    lines.append(
        f"| **Total** | **{tot_n}** | **{tot_5g}** | **{tot_sh}** | **{tot_wa}** | "
        f"**{tot_nq}** | **{tot_cb}** | **{tot_se}** |"
    )

    lines.extend(
        [
            "",
            "## Breakdown by Waraqa Training Source",
            "",
        ]
    )
    for ds_name, info in audit["datasets"].items():
        if info["waraqa_source_counts"]:
            src_str = ", ".join(f"`{k}`: {v}" for k, v in info["waraqa_source_counts"].items())
            lines.append(f"- **`{ds_name}`** ({info['waraqa_flagged_count']} flagged): {src_str}")

    nuqta_disc = audit["competitor_disclosures"]["nuqta_ocr"]
    qari_disc = audit["competitor_disclosures"]["qari_0_4_0"]
    lines.extend(
        [
            "",
            "## Competitor Overlap Disclosures (Symmetric Accounting)",
            "",
            (
                f"- **Nuqta OCR:** {nuqta_disc['readme_note']} {nuqta_disc['paper_note']} "
                f"(Pinned `excluded_ids.json` commit: `{nuqta_disc['excluded_ids_json_commit'][:12]}`)."
            ),
            f"- **Qari-OCR-0.4.0:** {qari_disc['note']}",
            "",
            "## Policy",
            "",
            "- Headline benchmark tables always report **Full Official Sets** for comparability.",
            "- `eval/score_suite.py --contamination contamination_audit.json` reports `clean_waraqa`, `clean_nuqta`, "
            "and `clean_both` sensitivity scores alongside `never_seen` (`eval/dev_ids.json`) so readers can verify "
            "that no ranking depends on overlapping or previously inspected passages.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Waraqa training data root")
    ap.add_argument("--data-dir", type=Path, help="optional local parquet mirror")
    ap.add_argument("--sets", nargs="+", default=["all"], help="groups or dataset names to audit")
    ap.add_argument("--json-out", type=Path, required=True, help="output contamination_audit.json")
    ap.add_argument("--md-out", type=Path, help="optional output CONTAMINATION.md")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    names: list[str] = []
    for s in args.sets:
        for ds in DATASET_GROUPS.get(s, [s]):
            if ds not in names:
                names.append(ds)

    audit = run_contamination_audit(lock=lock, data_root=args.data_root, dataset_names=names, data_dir=args.data_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {args.json_out}")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_contamination_markdown(audit), encoding="utf-8")
        print(f"Saved {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
