"""Zero-cost GPU forced-alignment builder for multi-publisher real Arabic book lines.

Aligns real book scans from:
  1. ``seemorg/books-ocr`` (MIT license, human-reviewed Islamic & Arabic books; shards 0-2 for
     train, shard 4 strictly reserved for a held-out blind eval set).
  2. ``freococo/ocr_arabic_books`` books (``al_musnad_al_muallal``, ``jam_al_jawami``,
     ``jami_al_masanid``, ``musannaf_ibn_abi_shaibah``; ``al_ghayah`` always excluded as held-out test).

Quality gates (no noisy pseudo-labels, zero eval leakage):
  - Rejects any page with >= 5% 5-gram overlap against any evaluation set.
  - Matches each DBNet line crop (read via a GPU Waraqa checkpoint) to an exact word span in the human
    ground truth, requiring strict first/last word agreement, <= 15% base CER, and tashkeel consistency
    (never pairing bare ink with diacritized text or vice versa).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import re
import sys
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from rapidfuzz.distance import Levenshtein

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.align_books import _TorchReader  # noqa: E402
from waraqa.alphabet import DEFAULT_ALPHABET, base_text, normalize_label  # noqa: E402
from waraqa.bidi import paragraph_base, visual_label  # noqa: E402
from waraqa.book.analyze import line_crop  # noqa: E402
from waraqa.book.text_lines import TextLineDetector  # noqa: E402
from waraqa.ocr import AUX_HUB_REPO, LINE_FINDER  # noqa: E402

HAR_RE = re.compile(r"[\u064B-\u065F\u0670]")
VALID_SET = set(DEFAULT_ALPHABET)
UNUSED_FREOCOCO = [
    "al_musnad_al_muallal",
    "jam_al_jawami",
    "jami_al_masanid",
    "musannaf_ibn_abi_shaibah",
]


class _HtmlText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_plain(s: str | None) -> str:
    if not s:
        return ""
    p = _HtmlText()
    p.feed(s)
    p.close()
    return normalize_label(re.sub(r"[ \t]+", " ", "".join(p.parts)))


def build_eval_5grams(extra_roots: list[Path] | tuple[Path, ...] = ()) -> set[str]:
    """Index 5-grams of every evaluation dataset (plus any custom blind-out directories) for zero leakage."""
    ng: set[str] = set()
    extra_paths = [Path(r) for r in extra_roots if r is not None]
    extra_set = set(extra_paths)
    roots = [
        REPO / "data/eval/turath_pages/truth",
        REPO / "data/eval/hindawi_pages/truth",
        REPO / "out/hf_gauntlet",
        REPO / "out/vlm_bench",
        *extra_paths,
    ]
    for root in roots:
        if not root.exists():
            continue
        for tf in root.rglob("*.txt"):
            if tf.parent.name != "truth" and root.name not in ("truth",) and root not in extra_set:
                continue
            ws = base_text(tf.read_text(encoding="utf-8", errors="ignore")).split()
            for i in range(len(ws) - 4):
                ng.add(" ".join(ws[i : i + 5]))
        for tsv in root.rglob("*.tsv"):
            for ln in tsv.read_text(encoding="utf-8", errors="ignore").splitlines():
                if "\t" in ln:
                    ws = base_text(ln.split("\t", 1)[1]).split()
                    for i in range(len(ws) - 4):
                        ng.add(" ".join(ws[i : i + 5]))
    pats = REPO / "data/eval/pats/labels.tsv"
    if pats.exists():
        for ln in pats.read_text(encoding="utf-8").splitlines():
            if "\t" in ln:
                ws = base_text(ln.split("\t", 1)[1]).split()
                for i in range(len(ws) - 4):
                    ng.add(" ".join(ws[i : i + 5]))
    return ng


def overlaps_eval(text: str, eval_5g: set[str]) -> bool:
    ws = base_text(text).split()
    if len(ws) < 5:
        return False
    hits = sum(1 for i in range(len(ws) - 4) if " ".join(ws[i : i + 5]) in eval_5g)
    return hits / (len(ws) - 4) >= 0.05


def align_line_to_page(
    pred: str, gt_words: list[str], gt_base_words: list[str], word_index: dict[str, list[int]]
) -> str | None:
    """Find the exact human-verified word span matching ``pred`` with strict boundary & tashkeel checks."""
    pred = normalize_label(pred)
    bpred = base_text(pred)
    if len(bpred) < 8:
        return None
    pwords = pred.split()
    bpwords = [base_text(w) for w in pwords]
    bpwords = [w for w in bpwords if w]
    if len(bpwords) < 2:
        return None

    # Gather candidate start positions using exact base-word hits from first 3 words
    starts: set[int] = set()
    for offset, bw in enumerate(bpwords[:3]):
        for pos in word_index.get(bw, ()):
            s = pos - offset
            if 0 <= s < len(gt_words):
                starts.add(s)
    if not starts:
        return None

    nw = len(bpwords)
    best_span: str | None = None
    best_cer = 1.0
    for s in starts:
        for span_len in range(max(2, nw - 2), min(len(gt_words) - s, nw + 2) + 1):
            e = s + span_len
            # Fast boundary word check before computing full Levenshtein
            w0_g, w1_g = gt_base_words[s], gt_base_words[e - 1]
            if not w0_g or not w1_g:
                continue
            if Levenshtein.distance(bpwords[0], w0_g) > max(1, len(bpwords[0]) // 3):
                continue
            if Levenshtein.distance(bpwords[-1], w1_g) > max(1, len(bpwords[-1]) // 3):
                continue
            cand_b = " ".join(w for w in gt_base_words[s:e] if w)
            if not cand_b:
                continue
            ratio = len(cand_b) / len(bpred)
            if not (0.85 <= ratio <= 1.15):
                continue
            cer = Levenshtein.distance(bpred, cand_b) / max(1, len(cand_b))
            if cer < best_cer:
                best_cer = cer
                best_span = " ".join(gt_words[s:e])

    if best_span is None or best_cer > 0.15:
        return None

    # Clean punctuation spacing noise & verify alphabet coverage
    label = normalize_label(best_span)
    vis = visual_label(label, base=paragraph_base(label))
    if any(ch not in VALID_SET for ch in vis):
        return None

    # Faithful tashkeel consistency gate: never pair bare scans with vocalized editorial text or vice versa
    hp = len(HAR_RE.findall(pred))
    hg = len(HAR_RE.findall(label))
    if (hp == 0 and hg >= 4) or (hg == 0 and hp >= 4):
        return None
    if max(hp, hg) >= 6 and abs(hp - hg) > max(4, int(0.45 * max(hp, hg))):
        return None

    return label


def process_page(
    img: Image.Image,
    gt_text: str,
    prefix: str,
    lines_det: TextLineDetector,
    reader: _TorchReader,
    img_out_dir: Path,
) -> list[tuple[str, str]]:
    """Detect lines, run GPU reader, align to human ground truth, and save verified line crops."""
    if max(img.size) > 2000:
        s = 2000.0 / max(img.size)
        img = img.resize((max(32, int(img.width * s)), max(32, int(img.height * s))), Image.LANCZOS)
    gray = np.asarray(img.convert("L"))
    boxes = lines_det.detect(gray)
    if not boxes:
        return []
    crops = [line_crop(gray, b, neighbors=boxes) for b in boxes]
    reads = reader.recognize(crops, split=False)

    gt_words = gt_text.split()
    gt_base_words = [base_text(w) for w in gt_words]
    word_index: dict[str, list[int]] = {}
    for idx, bw in enumerate(gt_base_words):
        if bw:
            word_index.setdefault(bw, []).append(idx)

    kept: list[tuple[str, str]] = []
    for k, (crop, rec) in enumerate(zip(crops, reads)):
        if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 32:
            continue
        if rec.confidence < 0.72:
            continue
        label = align_line_to_page(rec.text, gt_words, gt_base_words, word_index)
        if label is None:
            continue
        fname = f"images/{prefix}_{k:03d}.png"
        Image.fromarray(crop).save(img_out_dir / f"{prefix}_{k:03d}.png")
        kept.append((fname, label))
    return kept


def _fetch_url(url: str) -> Image.Image | None:
    for _ in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "waraqa/0.4"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except Exception:
            time.sleep(0.5)
    return None


def build_seemorg(max_pages: int, out_dir: Path, checkpoint: Path, blind_out: Path | None = None) -> None:
    extra = [blind_out] if blind_out is not None else []
    eval_5g = build_eval_5grams(extra_roots=extra)
    print(f"[seemorg] Loaded {len(eval_5g):,} eval 5-grams for leakage guard", flush=True)

    # First reserve 20 clean reviewed pages from shard 4 as a brand-new blind benchmark!
    if blind_out is not None and not (blind_out / "manifest.json").exists():
        p4 = hf_hub_download("seemorg/books-ocr", "finetune-data-4.json", repo_type="dataset")
        rows4 = json.loads(Path(p4).read_text(encoding="utf-8"))
        cands4 = [
            r
            for r in rows4
            if r.get("url") and r.get("reviewedContent") and 400 <= len(html_to_plain(r["reviewedContent"])) <= 2200
        ]
        step = max(1, len(cands4) // 40)
        picked4 = cands4[::step]
        (blind_out / "images").mkdir(parents=True, exist_ok=True)
        (blind_out / "truth").mkdir(parents=True, exist_ok=True)
        saved_blind = 0
        for r in picked4:
            if saved_blind >= 20:
                break
            gt = html_to_plain(r["reviewedContent"])
            fn = html_to_plain(r.get("reviewedFootnotes"))
            full_gt = f"{gt}\n{fn}".strip() if fn else gt
            if overlaps_eval(full_gt, eval_5g):
                continue
            im = _fetch_url(r["url"])
            if im is None or min(im.size) < 400:
                continue
            stem = f"seemorg_blind_{saved_blind:04d}"
            im.save(blind_out / "images" / f"{stem}.png")
            (blind_out / "truth" / f"{stem}.txt").write_text(full_gt, encoding="utf-8")
            # Add blind 5-grams to guard so train shards never overlap blind set!
            ws = base_text(full_gt).split()
            for i in range(len(ws) - 4):
                eval_5g.add(" ".join(ws[i : i + 5]))
            saved_blind += 1
        (blind_out / "manifest.json").write_text(
            json.dumps({"count": saved_blind, "source": "seemorg/books-ocr:finetune-data-4.json"}, indent=2)
        )
        print(f"[seemorg] Created {saved_blind}-page zero-touch blind benchmark -> {blind_out}", flush=True)

    # Sample evenly across shards 0 and 1 for maximum publisher/font diversity
    candidates = []
    for shard in ("finetune-data-0.json", "finetune-data-1.json"):
        p = hf_hub_download("seemorg/books-ocr", shard, repo_type="dataset")
        rows = json.loads(Path(p).read_text(encoding="utf-8"))
        good = [r for r in rows if r.get("url") and r.get("reviewedContent") and len(r["reviewedContent"]) >= 250]
        stride = max(1, len(good) // (max_pages // 2 + 100))
        candidates.extend(good[::stride])
    candidates = candidates[: max_pages + 200]
    print(f"[seemorg] Selected {len(candidates)} candidate pages across shards 0-1", flush=True)

    lines_det = TextLineDetector(hf_hub_download(AUX_HUB_REPO, LINE_FINDER))
    reader = _TorchReader(checkpoint)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / "labels.tsv"
    existing_prefixes: set[str] = set()
    all_rows: list[tuple[str, str]] = []
    if tsv.exists():
        for ln in tsv.read_text(encoding="utf-8").splitlines():
            if "\t" in ln:
                f, t = ln.split("\t", 1)
                all_rows.append((f, t))
                existing_prefixes.add(Path(f).stem.rsplit("_", 1)[0])

    t0 = time.time()
    processed = skipped_overlap = 0
    batch_size = 24
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for b0 in range(0, len(candidates), batch_size):
            if processed >= max_pages:
                break
            chunk = candidates[b0 : b0 + batch_size]
            todo = []
            for r in chunk:
                pid = str(r.get("pageId", f"p{b0}"))
                if pid in existing_prefixes:
                    processed += 1
                    continue
                gt = html_to_plain(r["reviewedContent"])
                fn = html_to_plain(r.get("reviewedFootnotes"))
                full_gt = f"{gt}\n{fn}".strip() if fn else gt
                if len(base_text(full_gt)) < 120 or overlaps_eval(full_gt, eval_5g):
                    skipped_overlap += 1
                    continue
                todo.append((pid, r["url"], full_gt))
            if not todo:
                continue
            imgs = list(pool.map(lambda x: _fetch_url(x[1]), todo))
            for (pid, _, full_gt), im in zip(todo, imgs):
                if im is None or min(im.size) < 300:
                    continue
                kept = process_page(im, full_gt, pid, lines_det, reader, img_dir)
                all_rows.extend(kept)
                processed += 1
                if processed >= max_pages:
                    break
            if processed % 100 < batch_size or processed >= max_pages:
                tsv.write_text("\n".join(f"{f}\t{t}" for f, t in all_rows) + "\n", encoding="utf-8")
                print(
                    f"  [seemorg] pages={processed:4d}/{max_pages} lines={len(all_rows):6d} "
                    f"({len(all_rows) / max(1, processed):.1f}/pg) skip={skipped_overlap} "
                    f"elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
    tsv.write_text("\n".join(f"{f}\t{t}" for f, t in all_rows) + "\n", encoding="utf-8")
    print(f"[seemorg DONE] {processed} pages -> {len(all_rows):,} verified real lines in {out_dir}", flush=True)


def build_freococo(pages_per_book: int, out_dir: Path, checkpoint: Path, blind_out: Path | None = None) -> None:
    import pyarrow.parquet as pq

    extra = [blind_out] if blind_out is not None else []
    eval_5g = build_eval_5grams(extra_roots=extra)
    api = HfApi()
    lines_det = TextLineDetector(hf_hub_download(AUX_HUB_REPO, LINE_FINDER))
    reader = _TorchReader(checkpoint)

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / "labels.tsv"
    all_rows: list[tuple[str, str]] = []
    seen_books: set[str] = set()
    if tsv.exists():
        for ln in tsv.read_text(encoding="utf-8").splitlines():
            if "\t" in ln:
                f, t = ln.split("\t", 1)
                all_rows.append((f, t))
                seen_books.add(Path(f).stem.split("__")[0])

    files = api.list_repo_files("freococo/ocr_arabic_books", repo_type="dataset")
    for book in UNUSED_FREOCOCO:
        if book in seen_books:
            print(f"[freococo] skipping already aligned {book}", flush=True)
            continue
        pqs = sorted(f for f in files if f.startswith(f"{book}/") and f.endswith(".parquet"))
        if not pqs:
            print(f"[freococo] no parquet found for {book}", flush=True)
            continue
        t0 = time.time()
        book_rows = 0
        book_pages = 0
        # Spread across up to 2 parquet shards
        per_shard = max(1, pages_per_book // min(2, len(pqs)))
        for pq_rel in pqs[:2]:
            local = hf_hub_download("freococo/ocr_arabic_books", pq_rel, repo_type="dataset")
            tbl = pq.read_table(local)
            n = tbl.num_rows
            stride = max(1, n // per_shard)
            for idx in range(0, n, stride):
                if book_pages >= pages_per_book:
                    break
                img_cell = tbl["image"][idx].as_py()
                img_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else img_cell
                if not img_bytes:
                    continue
                parts = []
                for col in ("page_header", "body", "footnotes"):
                    if col in tbl.column_names:
                        val = tbl[col][idx].as_py()
                        if val and val != "None":
                            parts.append(str(val))
                gt = normalize_label("\n".join(parts))
                if len(base_text(gt)) < 120 or overlaps_eval(gt, eval_5g):
                    continue
                im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                kept = process_page(im, gt, f"{book}__{book_pages:04d}", lines_det, reader, img_dir)
                all_rows.extend(kept)
                book_rows += len(kept)
                book_pages += 1
        tsv.write_text("\n".join(f"{f}\t{t}" for f, t in all_rows) + "\n", encoding="utf-8")
        print(
            f"[freococo DONE] {book:26s}: {book_pages:3d} pages -> {book_rows:5d} lines in {time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"[freococo TOTAL] {len(all_rows):,} verified real lines -> {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GPU forced-alignment builder for multi-publisher real Arabic book lines.")
    ap.add_argument("source", choices=["seemorg", "freococo"])
    ap.add_argument("--checkpoint", type=Path, required=True, help="path to a Waraqa .safetensors reader checkpoint")
    ap.add_argument("--pages", type=int, default=1600)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--blind-out", type=Path, default=None)
    args = ap.parse_args()
    if args.source == "seemorg":
        build_seemorg(args.pages, args.out, args.checkpoint, args.blind_out)
    else:
        build_freococo(args.pages, args.out, args.checkpoint, args.blind_out)
