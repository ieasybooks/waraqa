"""Build Arabic and classical turath synthetic text corpus and export held-out real Arabic OCR benchmarks.

Downloads compact single shards (~400 MB total) from open Hugging Face datasets:
1. ``ReligiousLLMs/shamela_all_diacritized_fully`` (shard 0): classical Islamic turath with full tashkeel
2. ``arbml/tashkeelav2`` (test shard): vocalized & unvocalized classical Arabic
3. ``alielfilali01/Hindawi-Books-dataset`` (shard 0): modern Standard Arabic books (Hindawi)
4. ``ahmedheakl/arocrbench_patsocr``: 500 real printed PATS-A01 Arabic line images (held-out eval)
5. ``ahmedheakl/arocrbench_hindawi``: 200 real Hindawi Arabic book pages (held-out whole-page eval)

Usage:
    python data/build_corpus.py --out-corpus data/corpus.txt --eval-dir data/eval --max-lines 250000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import re
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waraqa.alphabet import DEFAULT_ALPHABET, base_text, normalize_label, strip_diacritics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "data" / "eval",
    REPO_ROOT / "out" / "vlm_bench",
)
DEFAULT_EXCLUSION_DIGEST: Path = REPO_ROOT / "data" / "benchmark_exclusions.bin.gz"
_DIGEST_MAGIC = b"WQEX0001"
_DIGEST_HEADER = struct.Struct(">8sHIII")
_DIGEST_BYTES = 8
ALLOWED = set(DEFAULT_ALPHABET)
ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
MULTI_SPACE = re.compile(r"\s+")
_SHAMELA_SECTION_PREFIX_RE = re.compile(
    r"^(?:القسم|الجزء|المجلد)\s+"
    r"(?:الأول|الاول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر|[0-9٠-٩۰-۹]+)\s+من\s+"
)
_SHAMELA_VOLUME_RE = re.compile(
    r"\s*(?:[-–—]\s*)?(?:(?:\(\s*)?(?:جـ?|الجزء|مجلد|المجلد|القسم)\s*[0-9٠-٩۰-۹]+(?:\s*\))?|المقدمة)\s*$"
)
_SHAMELA_EDITION_RE = re.compile(
    r"(?:\s*[-–—]\s*(?:(?:ط|ت)\s+[^-–—]+|مخطوط|محذوف الأسانيد|وحاشية\s+[^-–—]+|بهامش\s+[^-–—]+)"
    r"|\s+(?:ط|ت)\s+[^-–—]+)\s*$"
)


def _normalize_shamela_work_title(title: str) -> str:
    """Strip ordinal section prefixes and terminal volume/edition suffixes to identify a Shamela work."""
    cur = title.strip()
    while True:
        nxt = _SHAMELA_SECTION_PREFIX_RE.sub("", cur).strip()
        nxt = _SHAMELA_VOLUME_RE.sub("", nxt).strip()
        nxt = _SHAMELA_EDITION_RE.sub("", nxt).strip()
        if nxt == cur:
            break
        cur = nxt
    return cur or title.strip()


def _norm_eval_words(text: str) -> list[str]:
    return [w for w in base_text(text).lower().split() if w]


def _word_ngrams(words: list[str], n: int = 5) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _digest_str(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=_DIGEST_BYTES).digest()


@dataclass
class BenchmarkExclusionIndex:
    """Normalized n-gram and short-line index for excluding held-out eval benchmarks from training corpora."""

    ngram_size: int = 5
    ngrams: set[tuple[str, ...]] = field(default_factory=set)
    short_lines: set[str] = field(default_factory=set)
    ngram_digests: set[bytes] = field(default_factory=set)
    short_line_digests: set[bytes] = field(default_factory=set)
    eval_dirs: list[str] = field(default_factory=list)
    indexed_files: int = 0
    digest_paths: list[str] = field(default_factory=list)
    digest_indexed_files: int = 0

    @classmethod
    def from_eval_dirs(
        cls,
        eval_dirs: Sequence[Path],
        *,
        ngram_size: int = 5,
        digest_path: Path | None = None,
    ) -> BenchmarkExclusionIndex:
        idx = cls(ngram_size=ngram_size)
        if digest_path is not None and digest_path.is_file():
            idx.load_digest(digest_path)
        seen_files: set[Path] = set()
        for raw_dir in eval_dirs:
            root = Path(raw_dir)
            if not root.exists():
                continue
            idx.eval_dirs.append(str(root))
            for txt_path in sorted(root.rglob("*.txt")):
                if txt_path.parent.name != "truth" and (txt_path.parent.parent / "truth").is_dir():
                    continue
                resolved = txt_path.resolve(strict=False)
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                idx._add_text(txt_path.read_text(encoding="utf-8", errors="ignore"))
                idx.indexed_files += 1
            for tsv_path in sorted(root.rglob("*.tsv")):
                resolved = tsv_path.resolve(strict=False)
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                for row in tsv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if "\t" not in row:
                        continue
                    _, label = row.split("\t", 1)
                    idx._add_text(label)
                idx.indexed_files += 1
        return idx

    def save_digest(self, path: Path) -> Path:
        """Persist hashed 5-grams and short-line digests to a compact gzipped binary table (no raw text)."""
        ng = sorted(self.ngram_digests)
        sl = sorted(self.short_line_digests)
        header = _DIGEST_HEADER.pack(_DIGEST_MAGIC, self.ngram_size, self.indexed_files, len(ng), len(sl))
        payload = header + b"".join(ng) + b"".join(sl)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
        return path

    def load_digest(self, path: Path) -> None:
        raw = gzip.decompress(path.read_bytes())
        if len(raw) < _DIGEST_HEADER.size:
            raise ValueError(f"corrupt exclusion digest header in {path}")
        magic, n_size, file_count, n_ngrams, n_short = _DIGEST_HEADER.unpack_from(raw, 0)
        if magic != _DIGEST_MAGIC:
            raise ValueError(f"unexpected exclusion digest magic in {path}: {magic!r}")
        if n_size != self.ngram_size:
            raise ValueError(f"exclusion digest ngram_size {n_size} != requested {self.ngram_size}")
        expected_len = _DIGEST_HEADER.size + (n_ngrams + n_short) * _DIGEST_BYTES
        if len(raw) != expected_len:
            raise ValueError(f"corrupt exclusion digest length in {path}: {len(raw)} != {expected_len}")
        offset = _DIGEST_HEADER.size
        ng_end = offset + n_ngrams * _DIGEST_BYTES
        for pos in range(offset, ng_end, _DIGEST_BYTES):
            self.ngram_digests.add(raw[pos : pos + _DIGEST_BYTES])
        for pos in range(ng_end, expected_len, _DIGEST_BYTES):
            self.short_line_digests.add(raw[pos : pos + _DIGEST_BYTES])
        self.digest_paths.append(str(path))
        self.digest_indexed_files += file_count

    def _add_text(self, text: str) -> None:
        words = _norm_eval_words(text)
        if not words:
            return
        if len(words) >= self.ngram_size:
            grams = _word_ngrams(words, self.ngram_size)
            self.ngrams.update(grams)
            self.ngram_digests.update(_digest_str(" ".join(g)) for g in grams)
        else:
            joined = " ".join(words)
            if len(joined) >= 12:
                self.short_lines.add(joined)
                self.short_line_digests.add(_digest_str(joined))
        for raw_line in text.splitlines():
            lw = _norm_eval_words(raw_line)
            if not lw:
                continue
            if len(lw) >= self.ngram_size:
                grams = _word_ngrams(lw, self.ngram_size)
                self.ngrams.update(grams)
                self.ngram_digests.update(_digest_str(" ".join(g)) for g in grams)
            else:
                joined = " ".join(lw)
                if len(joined) >= 12:
                    self.short_lines.add(joined)
                    self.short_line_digests.add(_digest_str(joined))

    @property
    def is_empty(self) -> bool:
        return not self.ngram_digests and not self.short_line_digests

    def document_ngram_hits(self, text: str) -> int:
        if not self.ngram_digests:
            return 0
        words = _norm_eval_words(text)
        if len(words) < self.ngram_size:
            return 0
        return sum(1 for g in _word_ngrams(words, self.ngram_size) if _digest_str(" ".join(g)) in self.ngram_digests)

    def matches_document(self, text: str, *, min_ngram_hits: int = 3) -> bool:
        if self.is_empty:
            return False
        return self.document_ngram_hits(text) >= min_ngram_hits

    def matches_line(self, line: str) -> bool:
        if self.is_empty:
            return False
        words = _norm_eval_words(line)
        if not words:
            return False
        if len(words) >= self.ngram_size:
            return any(_digest_str(" ".join(g)) in self.ngram_digests for g in _word_ngrams(words, self.ngram_size))
        return _digest_str(" ".join(words)) in self.short_line_digests


HONORIFIC_TEMPLATES = [
    "قَالَ رَسُولُ اللَّهِ ﷺ: «{}».",
    "عَنْ أَبِي هُرَيْرَةَ ؓ قَالَ: قَالَ النَّبِيُّ ﷺ: {}",
    "قَالَ اللَّهُ ﷻ: ﴿{}﴾.",
    "قَالَ الْإِمَامُ النَّوَوِيُّ ؒ: {}",
    "ذَكَرَهُ ابْنُ حَجَرٍ ؒ فِي فَتْحِ الْبَارِي ({}/{}): {}",
    "({}) أَخْرَجَهُ الْبُخَارِيُّ رَقْم {} وَمُسْلِمٌ رَقْم {}.",
    "فَصْلٌ {}: {} — صَفْحَة {} مِنْ {}.",
    "سَنَة {} هـ / {} م — النِّسْبَة {}٫{}٪.",
    "قَالَ تَعَالَى: ﴿{}﴾ [سُورَةُ {} : {}].",
    "تَقْنِيَة {} فِي مُعَالَجَةِ النُّصُوصِ الْعَرَبِيَّةِ ({}).",
]

TECH_TERMS = [
    "ONNX Runtime",
    "Python 3.12",
    "PyTorch",
    "Unicode UAX #9",
    "UTF-8",
    "EPUB 3",
    "PDF/A",
    "HTTP/2",
    "CPU/GPU",
    "RT-DETRv2",
    "CTC",
    "SQL",
    "JSON",
    "HTML5",
]

SURAH_NAMES = ["الْبَقَرَةِ", "آلِ عِمْرَانَ", "النِّسَاءِ", "الْمَائِدَةِ", "الْأَنْعَامِ", "يُوسُفَ", "الْكَهْفِ", "الْحِجْرِ", "النُّورِ"]


def _clean_and_split(raw: str, rng: random.Random, min_len: int = 20, max_len: int = 85) -> list[str]:
    """Split a paragraph into natural printed-book line lengths whose characters are all in DEFAULT_ALPHABET."""
    out: list[str] = []
    for para in raw.splitlines():
        para = MULTI_SPACE.sub(" ", normalize_label(para)).strip()
        if len(para) < min_len:
            continue
        # Strip characters outside our alphabet (rare exotic Unicode / control chars)
        para = "".join(ch for ch in para if ch in ALLOWED)
        para = MULTI_SPACE.sub(" ", para).strip()
        if len(para) < min_len:
            continue
        words = para.split(" ")
        cur: list[str] = []
        cur_len = 0
        target = rng.randint(36, max_len)
        for w in words:
            if not w:
                continue
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > target:
                line = " ".join(cur)
                if len(strip_diacritics(line)) >= 10:
                    out.append(line)
                cur, cur_len = [w], len(w)
                target = rng.randint(36, max_len)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            line = " ".join(cur)
            if len(strip_diacritics(line)) >= 12:
                out.append(line)
    return out


def _synthesize_specialty_lines(
    base_lines: list[str],
    count: int,
    rng: random.Random,
    exclusion: BenchmarkExclusionIndex | None = None,
) -> tuple[list[str], int]:
    """Synthesize realistic turath footnotes, Quranic quotes, honorifics, dates, numbers, and mixed Latin."""
    out: list[str] = []
    excluded_count = 0
    if count <= 0 or not base_lines:
        return out, excluded_count
    short_pool = [ln for ln in base_lines if 18 <= len(strip_diacritics(ln)) <= 50]
    if not short_pool:
        short_pool = base_lines[:1000]
    max_attempts = max(count * 5, count + 50)
    attempts = 0
    while len(out) < count and attempts < max_attempts:
        attempts += 1
        k = rng.randint(0, 10)
        frag = rng.choice(short_pool)
        words = frag.split()
        clip = " ".join(words[: rng.randint(1, min(8, max(1, len(words))))])
        if k == 0:
            line = f"قَالَ رَسُولُ اللَّهِ ﷺ: «{clip}»."
        elif k == 1:
            line = f"عَنْ عُمَرَ ؓ قَالَ: {clip}."
        elif k == 2:
            surah = rng.choice(SURAH_NAMES)
            ayah = str(rng.randint(1, 200)).translate(ARABIC_DIGITS)
            line = f"قَالَ اللَّهُ ﷻ: ﴿{clip}﴾ [{surah}: {ayah}]."
        elif k == 3:
            v, p = str(rng.randint(1, 25)).translate(ARABIC_DIGITS), str(rng.randint(1, 600)).translate(ARABIC_DIGITS)
            line = f"قَالَ الْإِمَامُ النَّوَوِيُّ ؒ ({v}/{p}): {clip}."
        elif k == 4:
            n = str(rng.randint(1, 15)).translate(ARABIC_DIGITS)
            r1 = str(rng.randint(1, 7500)).translate(ARABIC_DIGITS)
            r2 = str(rng.randint(1, 3000)).translate(ARABIC_DIGITS)
            line = f"({n}) أخرجه البخاري (رقم {r1})، ومسلم (رقم {r2})."
        elif k == 5:
            p = str(rng.randint(1, 500)).translate(ARABIC_DIGITS)
            tot = str(rng.randint(500, 999)).translate(ARABIC_DIGITS)
            line = f"صفحة {p} من {tot} — {clip}"
        elif k == 6:
            yr_h = str(rng.randint(1280, 1447)).translate(ARABIC_DIGITS)
            yr_m = str(rng.randint(1860, 2026)).translate(ARABIC_DIGITS)
            a, b = str(rng.randint(0, 99)).translate(ARABIC_DIGITS), str(rng.randint(0, 99)).translate(ARABIC_DIGITS)
            line = f"طبعة سنة {yr_h} هـ / {yr_m} م — نسبة {a}٫{b}٪ (عدد {rng.randint(10, 9050)})."
        elif k == 7:
            # Explicit ring-zero vs five discrimination practice (٠ vs ٥, 0 vs 5)
            nums_ar = " ".join(
                str(rng.choice([0, 5, 10, 50, 105, 500, 1050, 2005, 5050])).translate(ARABIC_DIGITS) for _ in range(5)
            )
            nums_en = " ".join(str(rng.choice([0, 5, 10, 50, 105, 500, 1050, 2005, 5050])) for _ in range(4))
            line = f"الأرقام: {nums_ar} — ({nums_en})، ص {str(rng.randint(100, 950)).translate(ARABIC_DIGITS)}."
        elif k == 8:
            # Egyptian/classical dotless final ى (strictly printed)
            egy = " ".join(w[:-1] + "ى" if len(w) >= 2 and w.endswith("ي") else w for w in clip.split())
            line = f"فى كتابه الذى ألفه بالقاهرة: {egy}"
        elif k == 9:
            term = rng.choice(TECH_TERMS)
            yr = rng.randint(1990, 2026)
            line = f"يستخدم نظام {term} في {clip} ({yr})."
        else:
            # Dagger alef & alef wasla classical spelling
            line = f"بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ — ٱلْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ {str(rng.randint(1, 99)).translate(ARABIC_DIGITS)}."
        line = "".join(ch for ch in normalize_label(line) if ch in ALLOWED)
        if not line:
            continue
        if exclusion is not None and exclusion.matches_line(line):
            excluded_count += 1
            continue
        out.append(line)
    return out, excluded_count


def _filter_source_lines(
    raw_lines: list[str],
    exclusion: BenchmarkExclusionIndex | None,
) -> tuple[list[str], int]:
    if exclusion is None or exclusion.is_empty:
        return raw_lines, 0
    kept: list[str] = []
    dropped = 0
    for line in raw_lines:
        if exclusion.matches_line(line):
            dropped += 1
        else:
            kept.append(line)
    return kept, dropped


def build_corpus(
    out_path: Path,
    max_lines: int = 250_000,
    seed: int = 42,
    *,
    exclude_eval_dirs: Sequence[Path] | None = None,
    exclusion_digest_path: Path | None = None,
    exclusion_manifest_path: Path | None = None,
    ngram_size: int = 5,
    doc_min_ngram_hits: int = 3,
    allow_empty_exclusions: bool = False,
) -> Path:
    rng = random.Random(seed)
    n_shamela = int(max_lines * 0.35)
    n_tashkeela = int(max_lines * 0.15)
    n_hindawi = int(max_lines * 0.35)
    n_special = max_lines - (n_shamela + n_tashkeela + n_hindawi)

    explicitly_disabled = (
        exclude_eval_dirs is not None and len(exclude_eval_dirs) == 0 and exclusion_digest_path is None
    )
    if explicitly_disabled:
        exclusion = BenchmarkExclusionIndex(ngram_size=ngram_size)
    else:
        eval_dirs = DEFAULT_EVAL_DIRS if exclude_eval_dirs is None else exclude_eval_dirs
        digest_to_load = (
            DEFAULT_EXCLUSION_DIGEST
            if (exclude_eval_dirs is None and exclusion_digest_path is None)
            else exclusion_digest_path
        )
        exclusion = BenchmarkExclusionIndex.from_eval_dirs(eval_dirs, ngram_size=ngram_size, digest_path=digest_to_load)
        if exclusion.is_empty and not allow_empty_exclusions:
            raise FileNotFoundError(
                "no held-out benchmark exclusion data found "
                f"(eval_dirs={[str(d) for d in eval_dirs]}, digest={digest_to_load}); "
                "populate benchmark eval dirs, provide --exclusion-digest, or pass --no-exclude-eval explicitly"
            )
    source_stats: dict[str, dict] = {}
    lines: list[str] = []

    print("[corpus] downloading Shamela fully-diacritized shard 0...")
    p_shamela = hf_hub_download(
        "ReligiousLLMs/shamela_all_diacritized_fully",
        "data/train-00000-of-00008-c5f0411c0d575a99.parquet",
        repo_type="dataset",
    )
    shamela_schema = set(pq.read_schema(p_shamela).names)
    shamela_book_col = next((c for c in ("title", "BookName", "book_id") if c in shamela_schema), None)
    shamela_cols = ["text", shamela_book_col] if shamela_book_col else ["text"]
    t_shamela = pq.read_table(p_shamela, columns=shamela_cols)
    excluded_shamela_works: set[str] = set()
    excluded_shamela_volumes: set[str] = set()
    if shamela_book_col is not None and not exclusion.is_empty:
        for i in range(len(t_shamela)):
            bname = t_shamela[shamela_book_col][i].as_py()
            if not bname:
                continue
            work = _normalize_shamela_work_title(str(bname))
            if work in excluded_shamela_works:
                continue
            txt = t_shamela["text"][i].as_py() or ""
            if exclusion.matches_document(txt, min_ngram_hits=doc_min_ngram_hits):
                excluded_shamela_works.add(work)
        if excluded_shamela_works:
            for i in range(len(t_shamela)):
                bname = t_shamela[shamela_book_col][i].as_py()
                if bname and _normalize_shamela_work_title(str(bname)) in excluded_shamela_works:
                    excluded_shamela_volumes.add(str(bname))
    shamela_lines: list[str] = []
    shamela_excl_docs = 0
    shamela_excl_lines = 0
    idxs = list(range(len(t_shamela)))
    rng.shuffle(idxs)
    for i in idxs:
        if shamela_book_col is not None:
            bname = t_shamela[shamela_book_col][i].as_py()
            if bname and _normalize_shamela_work_title(str(bname)) in excluded_shamela_works:
                shamela_excl_docs += 1
                continue
        txt = t_shamela["text"][i].as_py() or ""
        if exclusion.matches_document(txt, min_ngram_hits=doc_min_ngram_hits):
            shamela_excl_docs += 1
            continue
        kept, dropped = _filter_source_lines(_clean_and_split(txt, rng), exclusion)
        shamela_excl_lines += dropped
        shamela_lines.extend(kept)
        if len(shamela_lines) >= n_shamela:
            break
    lines.extend(shamela_lines[:n_shamela])
    source_stats["shamela"] = {
        "excluded_books": len(excluded_shamela_works),
        "excluded_works": len(excluded_shamela_works),
        "excluded_work_names": sorted(excluded_shamela_works),
        "excluded_volumes": len(excluded_shamela_volumes),
        "excluded_book_names": sorted(excluded_shamela_volumes),
        "excluded_documents": shamela_excl_docs,
        "excluded_lines": shamela_excl_lines,
        "kept_lines": len(shamela_lines[:n_shamela]),
    }
    print(
        f"[corpus] Shamela diacritized: {len(shamela_lines[:n_shamela])} lines "
        f"(excluded works: {len(excluded_shamela_works)}, volumes: {len(excluded_shamela_volumes)})"
    )

    print("[corpus] downloading Tashkeela v2 shard...")
    p_tash = hf_hub_download(
        "arbml/tashkeelav2",
        "data/test-00000-of-00001-ffd46a42fa4bfebf.parquet",
        repo_type="dataset",
    )
    t_tash = pq.read_table(p_tash, columns=["diacratized", "text"])
    tash_lines: list[str] = []
    tash_excl_docs = 0
    tash_excl_lines = 0
    idxs = list(range(len(t_tash)))
    rng.shuffle(idxs)
    for i in idxs:
        # 75% vocalized, 25% unvocalized classical Arabic
        col = "diacratized" if rng.random() < 0.75 else "text"
        txt = t_tash[col][i].as_py() or ""
        if exclusion.matches_document(txt, min_ngram_hits=doc_min_ngram_hits):
            tash_excl_docs += 1
            continue
        kept, dropped = _filter_source_lines(_clean_and_split(txt, rng), exclusion)
        tash_excl_lines += dropped
        tash_lines.extend(kept)
        if len(tash_lines) >= n_tashkeela:
            break
    lines.extend(tash_lines[:n_tashkeela])
    source_stats["tashkeela"] = {
        "excluded_documents": tash_excl_docs,
        "excluded_lines": tash_excl_lines,
        "kept_lines": len(tash_lines[:n_tashkeela]),
    }
    print(f"[corpus] Tashkeela v2: {len(tash_lines[:n_tashkeela])} lines")

    print("[corpus] downloading Hindawi Books shard 0...")
    p_hind = hf_hub_download(
        "alielfilali01/Hindawi-Books-dataset",
        "data/train-00000-of-00003-66985de4ae5a39e3.parquet",
        repo_type="dataset",
    )
    hind_schema = set(pq.read_schema(p_hind).names)
    book_col = "BookName" if "BookName" in hind_schema else None
    hind_cols = ["ChapterText", book_col] if book_col else ["ChapterText"]
    t_hind = pq.read_table(p_hind, columns=hind_cols)

    # First identify whole Hindawi books that overlap held-out benchmarks so all chapters of those books are excluded.
    excluded_books: set[str] = set()
    if book_col is not None and not exclusion.is_empty:
        for i in range(len(t_hind)):
            bname = t_hind[book_col][i].as_py()
            if not bname or bname in excluded_books:
                continue
            txt = t_hind["ChapterText"][i].as_py() or ""
            if exclusion.matches_document(txt, min_ngram_hits=doc_min_ngram_hits):
                excluded_books.add(str(bname))

    hind_lines: list[str] = []
    hind_excl_docs = 0
    hind_excl_lines = 0
    idxs = list(range(len(t_hind)))
    rng.shuffle(idxs)
    for i in idxs:
        if book_col is not None:
            bname = t_hind[book_col][i].as_py()
            if bname and str(bname) in excluded_books:
                hind_excl_docs += 1
                continue
        txt = t_hind["ChapterText"][i].as_py() or ""
        if exclusion.matches_document(txt, min_ngram_hits=doc_min_ngram_hits):
            hind_excl_docs += 1
            continue
        kept, dropped = _filter_source_lines(_clean_and_split(txt, rng), exclusion)
        hind_excl_lines += dropped
        hind_lines.extend(kept)
        if len(hind_lines) >= n_hindawi:
            break
    lines.extend(hind_lines[:n_hindawi])
    source_stats["hindawi"] = {
        "excluded_books": len(excluded_books),
        "excluded_book_names": sorted(excluded_books),
        "excluded_documents": hind_excl_docs,
        "excluded_lines": hind_excl_lines,
        "kept_lines": len(hind_lines[:n_hindawi]),
    }
    print(f"[corpus] Hindawi modern books: {len(hind_lines[:n_hindawi])} lines (excluded books: {len(excluded_books)})")

    special, special_excl = _synthesize_specialty_lines(lines, n_special, rng, exclusion=exclusion)
    lines.extend(special)
    source_stats["specialty"] = {
        "excluded_lines": special_excl,
        "kept_lines": len(special),
    }
    print(f"[corpus] Specialty turath/numbers/mixed: {len(special)} lines")

    rng.shuffle(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    manifest_path = exclusion_manifest_path or out_path.with_suffix(".exclusions.json")
    manifest = {
        "corpus_path": str(out_path),
        "total_lines": len(lines),
        "seed": seed,
        "ngram_size": exclusion.ngram_size,
        "doc_min_ngram_hits": doc_min_ngram_hits,
        "eval_dirs": exclusion.eval_dirs,
        "indexed_eval_files": exclusion.indexed_files,
        "digest_paths": exclusion.digest_paths,
        "digest_indexed_files": exclusion.digest_indexed_files,
        "indexed_ngrams": len(exclusion.ngram_digests),
        "indexed_short_lines": len(exclusion.short_line_digests),
        "sources": source_stats,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[corpus] saved {len(lines)} total lines -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def export_eval_benchmarks(eval_dir: Path) -> None:
    """Export real printed KITAB-Bench benchmarks (PATS-A01 lines + Hindawi pages) to ``eval_dir``."""
    # 1. PATS-A01 (500 printed Arabic lines)
    pats_dir = eval_dir / "pats"
    (pats_dir / "images").mkdir(parents=True, exist_ok=True)
    p_pats = hf_hub_download("ahmedheakl/arocrbench_patsocr", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t_pats = pq.read_table(p_pats)
    rows: list[str] = []
    for i in range(len(t_pats)):
        im_bytes = t_pats["image"][i].as_py()["bytes"]
        ans = normalize_label(t_pats["answer"][i].as_py() or "")
        if not ans:
            continue
        rel = f"images/pats_{i:04d}.png"
        Image.open(io.BytesIO(im_bytes)).convert("L").save(pats_dir / rel)
        rows.append(f"{rel}\t{ans}")
    (pats_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[eval] exported PATS-A01: {len(rows)} lines -> {pats_dir}")

    # 2. Hindawi pages (200 real Arabic book pages)
    hind_dir = eval_dir / "hindawi_pages"
    (hind_dir / "images").mkdir(parents=True, exist_ok=True)
    (hind_dir / "truth").mkdir(parents=True, exist_ok=True)
    p_hind = hf_hub_download("ahmedheakl/arocrbench_hindawi", "data/train-00000-of-00001.parquet", repo_type="dataset")
    t_hind = pq.read_table(p_hind)
    for i in range(len(t_hind)):
        im_bytes = t_hind["image"][i].as_py()["bytes"]
        txt = normalize_label(t_hind["text"][i].as_py() or "")
        stem = f"hindawi_{i:04d}"
        Image.open(io.BytesIO(im_bytes)).convert("RGB").save(hind_dir / "images" / f"{stem}.png")
        (hind_dir / "truth" / f"{stem}.txt").write_text(txt + "\n", encoding="utf-8")
    print(f"[eval] exported Hindawi pages: {len(t_hind)} pages -> {hind_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Arabic Stage-1 corpus and export held-out OCR benchmarks.")
    parser.add_argument("--out-corpus", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"))
    parser.add_argument(
        "--exclude-eval-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional held-out benchmark directory to exclude from the training corpus (repeatable).",
    )
    parser.add_argument(
        "--exclusion-digest",
        type=Path,
        default=DEFAULT_EXCLUSION_DIGEST,
        help="Path to compact gzipped held-out benchmark digest table (default: data/benchmark_exclusions.bin.gz).",
    )
    parser.add_argument(
        "--no-exclude-eval",
        action="store_true",
        help="Disable benchmark overlap exclusion when building the training corpus.",
    )
    parser.add_argument(
        "--exclusion-manifest",
        type=Path,
        default=None,
        help="Optional JSON path for recording excluded books/documents/lines (default: <out-corpus>.exclusions.json).",
    )
    parser.add_argument("--max-lines", type=int, default=250_000)
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.skip_eval:
        export_eval_benchmarks(args.eval_dir)
    if not args.skip_corpus:
        excl_dirs = (
            () if args.no_exclude_eval else [args.eval_dir, REPO_ROOT / "out" / "vlm_bench", *args.exclude_eval_dir]
        )
        digest_path = None if args.no_exclude_eval else args.exclusion_digest
        build_corpus(
            args.out_corpus,
            max_lines=args.max_lines,
            seed=args.seed,
            exclude_eval_dirs=excl_dirs,
            exclusion_digest_path=digest_path,
            exclusion_manifest_path=args.exclusion_manifest,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
