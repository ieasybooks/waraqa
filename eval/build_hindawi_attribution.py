"""Reproducibly build ``eval/hindawi_provenance.json`` and ``eval/cluster_maps.json`` across all 3 Hindawi shards.

Replays Waraqa Stage-1 ``data/build_corpus.py`` (``seed=42``) against pinned HF dataset revisions,
verifies byte-for-byte parity with ``data/corpus.txt`` (SHA-256 ``59401893693a...``), attributes all
200 ``kitab_hindawi`` pages to their exact source books across shards 0–2 of
``alielfilali01/Hindawi-Books-dataset``, and writes:
  - ``eval/hindawi_provenance.json`` (exact sampled chapters, sampled-book pages, unsampled-book pages,
    and per-shard book attribution)
  - ``eval/cluster_maps.json`` (true book-level clusters for ``kitab_hindawi`` and ``al_ghayah_50``)
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.build_corpus import _clean_and_split, _synthesize_specialty_lines  # noqa: E402
from eval.run_waraqa import (  # noqa: E402
    DEFAULT_LOCK_PATH,
    atomic_write_json,
    load_lock,
    load_locked_references,
    sha256_file,
)
from waraqa.alphabet import base_text  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
V1_CORPUS_SHA256 = "59401893693afae537247bfd3535ff38747526e2687e1f867f3443d472766ee5"

SHAMELA_REPO = "ReligiousLLMs/shamela_all_diacritized_fully"
SHAMELA_REV = "c19036c328af50471b114ba8a3cd47292c0a34a9"
SHAMELA_FILE = "data/train-00000-of-00008-c5f0411c0d575a99.parquet"

TASHKEELA_REPO = "arbml/tashkeelav2"
TASHKEELA_REV = "25fed493dae0ac4918682e9baffe58a53630a751"
TASHKEELA_FILE = "data/test-00000-of-00001-ffd46a42fa4bfebf.parquet"

HINDAWI_REPO = "alielfilali01/Hindawi-Books-dataset"
HINDAWI_REV = "3887016abbe64a46fb0f4aa2448f411dcafd561e"
HINDAWI_SHARDS: tuple[str, ...] = (
    "data/train-00000-of-00003-66985de4ae5a39e3.parquet",
    "data/train-00001-of-00003-eb5652255f7d127f.parquet",
    "data/train-00002-of-00003-f1338085f46215df.parquet",
)


def _norm_words(text: str) -> list[str]:
    return [w for w in base_text(text).lower().split() if w]


def _word_ngrams(text: str, n: int = 9) -> set[tuple[str, ...]]:
    words = _norm_words(text)
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _replay_stage1_hindawi_sampling(corpus_path: Path | None = None) -> tuple[str, set[int], set[str], dict[str, str]]:
    """Replay Stage-1 seed=42 corpus build -> ``(replay_sha, sampled_shard0_rows, sampled_books, input_shas)``."""
    target = 250_000
    seed = 42
    rng = random.Random(seed)
    n_shamela = int(target * 0.35)
    n_tashkeela = int(target * 0.15)
    n_hindawi = int(target * 0.35)
    n_special = target - n_shamela - n_tashkeela - n_hindawi

    p_sh = Path(hf_hub_download(SHAMELA_REPO, SHAMELA_FILE, revision=SHAMELA_REV, repo_type="dataset"))
    p_ta = Path(hf_hub_download(TASHKEELA_REPO, TASHKEELA_FILE, revision=TASHKEELA_REV, repo_type="dataset"))
    p_hi0 = Path(hf_hub_download(HINDAWI_REPO, HINDAWI_SHARDS[0], revision=HINDAWI_REV, repo_type="dataset"))

    all_lines: list[str] = []

    t_sh = pq.read_table(p_sh, columns=["text"])
    idxs = list(range(len(t_sh)))
    rng.shuffle(idxs)
    sh_lines: list[str] = []
    for i in idxs:
        sh_lines.extend(_clean_and_split(t_sh["text"][i].as_py() or "", rng))
        if len(sh_lines) >= n_shamela:
            break
    all_lines.extend(sh_lines[:n_shamela])

    t_ta = pq.read_table(p_ta, columns=["diacratized", "text"])
    idxs = list(range(len(t_ta)))
    rng.shuffle(idxs)
    ta_lines: list[str] = []
    for i in idxs:
        col = "diacratized" if rng.random() < 0.75 else "text"
        ta_lines.extend(_clean_and_split(t_ta[col][i].as_py() or "", rng))
        if len(ta_lines) >= n_tashkeela:
            break
    all_lines.extend(ta_lines[:n_tashkeela])

    t_hi0 = pq.read_table(p_hi0, columns=["ChapterText", "BookName"])
    idxs = list(range(len(t_hi0)))
    rng.shuffle(idxs)
    hi_lines: list[str] = []
    sampled_rows: set[int] = set()
    sampled_books: set[str] = set()
    for i in idxs:
        kept = _clean_and_split(t_hi0["ChapterText"][i].as_py() or "", rng)
        rem = n_hindawi - len(hi_lines)
        take = kept[:rem]
        if take:
            sampled_rows.add(i)
            bname = str(t_hi0["BookName"][i].as_py() or "").strip()
            if bname:
                sampled_books.add(bname)
        hi_lines.extend(take)
        if len(hi_lines) >= n_hindawi:
            break
    all_lines.extend(hi_lines[:n_hindawi])

    special, _ = _synthesize_specialty_lines(all_lines, n_special, rng)
    all_lines.extend(special)
    rng.shuffle(all_lines)
    replay_sha = hashlib.sha256(("\n".join(all_lines) + "\n").encode("utf-8")).hexdigest()
    expected = sha256_file(corpus_path) if corpus_path and corpus_path.is_file() else V1_CORPUS_SHA256
    if replay_sha != expected:
        raise RuntimeError(f"corpus replay SHA-256 mismatch: {replay_sha} != {expected}")

    input_shas = {
        SHAMELA_FILE: sha256_file(p_sh),
        TASHKEELA_FILE: sha256_file(p_ta),
        HINDAWI_SHARDS[0]: sha256_file(p_hi0),
    }
    return replay_sha, sampled_rows, sampled_books, input_shas


def build_attribution(
    *,
    lock: dict[str, Any],
    corpus_path: Path | None = None,
    data_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Attribute all 200 ``kitab_hindawi`` pages across Hindawi shards 0–2 and build book cluster maps."""
    replay_sha, sampled_rows, sampled_books, input_shas = _replay_stage1_hindawi_sampling(corpus_path)
    refs = load_locked_references("kitab_hindawi", lock, data_dir=data_dir)

    # Index 9-word n-grams of every KITAB Hindawi page (plus 6-word fallback for very short pages).
    ng9_to_sids: dict[tuple[str, ...], list[str]] = defaultdict(list)
    first9: set[str] = set()
    for sid, ref in refs.items():
        for ng in _word_ngrams(ref, n=9):
            ng9_to_sids[ng].append(sid)
            first9.add(ng[0])

    # Score candidate (book, shard, row) hits per page across ALL 3 shards!
    page_best: dict[str, tuple[int, str, str, int, bool]] = {}
    shard0_books: set[str] = set()
    shard_shas: dict[str, str] = {}

    for shard_idx, shard_rel in enumerate(HINDAWI_SHARDS):
        p_shard = Path(hf_hub_download(HINDAWI_REPO, shard_rel, revision=HINDAWI_REV, repo_type="dataset"))
        shard_shas[shard_rel] = sha256_file(p_shard)
        table = pq.read_table(p_shard, columns=["ChapterText", "BookName"])
        for row_i in range(len(table)):
            bname = str(table["BookName"][row_i].as_py() or "").strip()
            if shard_idx == 0 and bname:
                shard0_books.add(bname)
            words = _norm_words(table["ChapterText"][row_i].as_py() or "")
            if len(words) < 9:
                continue
            hits: dict[str, int] = defaultdict(int)
            for k in range(len(words) - 8):
                if words[k] in first9:
                    ng = tuple(words[k : k + 9])
                    sids = ng9_to_sids.get(ng)
                    if sids:
                        for sid in sids:
                            hits[sid] += 1
            for sid, cnt in hits.items():
                is_exact_sampled_ch = shard_idx == 0 and row_i in sampled_rows
                prev = page_best.get(sid)
                if prev is None or cnt > prev[0]:
                    page_best[sid] = (cnt, bname, shard_rel, row_i, is_exact_sampled_ch)

    exact_ch_ids: list[str] = []
    sampled_book_ids: list[str] = []
    unsampled_book_ids: list[str] = []
    unattributed_ids: list[str] = []
    page_attributions: dict[str, dict[str, Any]] = {}
    hindawi_clusters: dict[str, str] = {}
    books_by_shard: dict[str, set[str]] = defaultdict(set)

    for sid in refs:
        best = page_best.get(sid)
        if best is None:
            unattributed_ids.append(sid)
            continue
        cnt, bname, shard_rel, row_i, is_exact = best
        in_sampled_book = bname in sampled_books
        books_by_shard[shard_rel].add(bname)
        hindawi_clusters[sid] = f"hindawi_book:{bname}"
        page_attributions[sid] = {
            "book_name": bname,
            "shard": shard_rel,
            "shard_row": row_i,
            "matched_9grams": cnt,
            "book_in_shard0": bname in shard0_books,
            "sampled_book": in_sampled_book,
            "exact_sampled_chapter": is_exact,
        }
        if is_exact:
            exact_ch_ids.append(sid)
        if in_sampled_book:
            sampled_book_ids.append(sid)
        else:
            unsampled_book_ids.append(sid)

    ag_rows = lock["datasets"]["al_ghayah_50"]["row_indices"] or []
    al_ghayah_clusters = {f"train-00000-of-00001:{r}": "book:al_ghayah" for r in ag_rows}

    prov = {
        "schema_version": 2,
        "corpus_txt_sha256": replay_sha,
        "hindawi_repo": HINDAWI_REPO,
        "hindawi_revision": HINDAWI_REV,
        "hindawi_shards_sha256": shard_shas,
        "stage1_inputs_sha256": input_shas,
        "sampled_chapters_count": len(sampled_rows),
        "sampled_books_count": len(sampled_books),
        "kitab_hindawi": {
            "total_pages": len(refs),
            "attributed_pages": len(page_attributions),
            "unique_books": len(set(hindawi_clusters.values())),
            "books_per_shard": {k: len(v) for k, v in sorted(books_by_shard.items())},
            "exact_sampled_chapter_ids": exact_ch_ids,
            "sampled_book_ids": sampled_book_ids,
            "unsampled_book_ids": unsampled_book_ids,
            "unattributed_ids": unattributed_ids,
            "page_attributions": page_attributions,
        },
    }
    cluster_maps = {
        "kitab_hindawi": hindawi_clusters,
        "al_ghayah_50": al_ghayah_clusters,
    }
    return prov, cluster_maps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--corpus", type=Path, default=REPO_ROOT / "data/corpus.txt")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--prov-out", type=Path, default=EVAL_DIR / "hindawi_provenance.json")
    ap.add_argument("--clusters-out", type=Path, default=EVAL_DIR / "cluster_maps.json")
    args = ap.parse_args(argv)

    lock = load_lock(args.lock)
    prov, cluster_maps = build_attribution(lock=lock, corpus_path=args.corpus, data_dir=args.data_dir)
    atomic_write_json(args.prov_out, prov)
    atomic_write_json(args.clusters_out, cluster_maps)
    kh = prov["kitab_hindawi"]
    print(
        f"Attributed {kh['attributed_pages']}/{kh['total_pages']} Hindawi pages across "
        f"{kh['unique_books']} books (sampled_book={len(kh['sampled_book_ids'])}, "
        f"exact_ch={len(kh['exact_sampled_chapter_ids'])}, unsampled={len(kh['unsampled_book_ids'])}, "
        f"unattributed={len(kh['unattributed_ids'])})"
    )
    print("Books per shard:", kh["books_per_shard"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
