"""Real scanned Arabic book alignment & two-reader consensus pipeline.

Builds clean real-book training lines from paired scans and digital texts (Hindawi PDF<->EPUB,
Shamela/OpenITI texts paired with scanned PDFs, or dual-reader consensus on un-digitized prints):

1. Detect & crop every text line on scanned PDF pages using ``book/lines.onnx`` + a seed ``Waraqa`` reader.
2. Verify each page independently using a pluggable second reader:
   - ``GeminiBatchVerifier`` (default): **Gemini Batch API** (~50% discount, prompted to
     copy exact printed tashkeel, dotless ``ى`` vs ``ي``, and ``٠-٩`` vs ``0-9`` literally).
   - ``QwenVLVerifier``: OpenAI-compatible open-weight Qwen-VL endpoint (DeepInfra/OpenRouter/vLLM).
   - ``PrecomputedTextVerifier``: pre-extracted per-page text files.
   - ``LocalReaderVerifier``: second local ONNX checkpoint.
3. Align detected lines against the book's digital EPUB/text and keep ONLY lines where BOTH readers
   and the ground-truth text agree within strict thresholds — writing ``images/`` + ``labels.tsv``
   plus a book-level ``manifest.json`` that prevents train/test leakage.

Usage:
    # Step 1: Prepare page crops + initial readings + Gemini Batch JSONL
    python data/align_books.py prepare \
        --pdf book.pdf --epub book.epub --reader runs/seed.onnx \
        --work-dir data/work/book1

    # Step 2: Submit Gemini Batch job (requires GEMINI_API_KEY)
    python data/align_books.py submit-gemini --work-dir data/work/book1

    # Step 3: Poll/download Gemini Batch results & run strict consensus filtering -> labels.tsv
    python data/align_books.py collect \
        --work-dir data/work/book1 --out data/aligned/book1
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import posixpath
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote

import numpy as np
from PIL import Image

from waraqa.alphabet import base_text, normalize_label, strip_diacritics
from waraqa.book.analyze import line_crop
from waraqa.book.source import iter_pages, parse_page_range
from waraqa.book.text_lines import TextLineDetector
from waraqa.ocr import AUX_HUB_REPO, LINE_FINDER, PAD_RIGHT, Recognition, Waraqa, line_crops, scale_to_height


class _TorchReader:
    """GPU-accelerated drop-in for ``Waraqa.recognize`` when passed a ``.safetensors`` checkpoint."""

    def __init__(self, weights_path: Path):
        import sys

        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file

        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from train.reader import Reader

        with safe_open(str(weights_path), "pt") as f:
            meta = f.metadata()
        self.alphabet: list[str] = json.loads(meta["alphabet"])
        self.line_height = int(meta.get("line_height", 48))
        self.max_width = int(meta.get("max_width", 2048))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = json.loads(meta["config"]) if "config" in meta else {}
        self.model = Reader(
            n_classes=len(self.alphabet) + 1,
            d=int(cfg.get("d", 256)),
            layers=int(cfg.get("layers", 6)),
            heads=int(cfg.get("heads", 4)),
            line_height=self.line_height,
        )
        self.model.load_state_dict(load_file(str(weights_path)))
        self.model.to(self.device).eval()

    def recognize(self, crops: list[np.ndarray], split: bool = False) -> list[Recognition]:
        import torch

        from waraqa.bidi import logical_from_visual

        if not crops:
            return []
        arrs = [scale_to_height(line_crops(c, split=False)[0], self.line_height, self.max_width) for c in crops]
        width = -(-(max(a.shape[1] for a in arrs) + PAD_RIGHT) // 4) * 4
        x = np.zeros((len(arrs), 1, self.line_height, width), np.float32)
        for i, a in enumerate(arrs):
            x[i, 0, :, : a.shape[1]] = a
        widths = torch.tensor([a.shape[1] for a in arrs], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logprobs, lengths = self.model(torch.from_numpy(x).to(self.device), widths)
        lp = logprobs.cpu().numpy()
        lens = lengths.cpu().tolist()
        out: list[Recognition] = []
        for row, n in zip(lp, lens):
            best = row[:n].argmax(-1)
            probs = np.exp(row[:n].max(-1))
            chars, confs, prev = [], [], 0
            for k, p in zip(best, probs):
                if k != 0 and k != prev:
                    chars.append(self.alphabet[k - 1])
                    confs.append(float(p))
                elif k != 0:
                    confs[-1] = max(confs[-1], float(p))
                prev = k
            vis = "".join(chars).strip()
            conf = float(np.mean(confs)) if confs else 0.0
            out.append(Recognition(logical_from_visual(vis).strip(), vis, conf))
        return out


def _load_reader(path: Path):
    if path.suffix == ".safetensors":
        return _TorchReader(path)
    return Waraqa(path)


DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

STRICT_PRINTED_ARABIC_PROMPT = (
    "أنت ناسخ دقيق للكتب العربية المطبوعة والتراثية.\n"
    "اقرأ جميع الأسطر المطبوعة في هذه الصفحة سطراً بسطر، بالترتيب من الأعلى إلى الأسفل "
    "(ومن اليمين إلى اليسار للأعمدة أو الأبيات).\n\n"
    "قواعد إلزامية:\n"
    "1. انسخ ما هو مطبوع على الصفحة حرفياً دون تصحيح إملائي أو تعديل.\n"
    "2. حافظ على جميع علامات التشكيل (الفتحة، الضمة، الكسرة، الشدة، السكون، التنوين، "
    "الألف الخنجرية) كما هي مطبوعة تماماً؛ لا تضف تشكيلاً غير مطبوع ولا تحذف تشكيلاً مطبوعاً.\n"
    "3. حافظ على النقط كما هي مطبوعة تماماً: إذا كانت الياء الأخيرة مطبوعة بدون نقطتين "
    "فاكتبها (ى)، وإذا كانت بنقطتين فاكتبها (ي). وكذلك (ه) و(ة).\n"
    "4. حافظ على الأرقام كما هي مطبوعة تماماً (٠١٢٣٤٥٦٧٨٩ أو 0123456789).\n"
    "5. حافظ على الرموز التراثية مثل ﴿ ﴾ ﷺ ﷻ ؓ ؒ وعلامات الترقيم والأقواس، "
    "ولا تضف مسافات زائدة قبل النقطة أو الفاصلة أو النقطتين إلا إذا كانت مطبوعة هكذا.\n"
    "6. اكتب كل سطر مطبوع في سطر مستقل فقط، بدون أي شرح أو تنسيق Markdown أو تعليقات."
)


# ---- EPUB / digital text extraction


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "head", "title"):
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote", "dt", "dd"):
            self.chunks.append("\n")
        elif tag in ("td", "th"):
            self.chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "head", "title") and self._skip > 0:
            self._skip -= 1
        elif tag in ("td", "th"):
            self.chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            self.chunks.append(data)


def _epub_spine_files(z: zipfile.ZipFile) -> list[str]:
    """Return XHTML/HTML archive members in OPF ``<spine>`` reading order, falling back to sorted names."""
    names = set(z.namelist())
    try:
        if "META-INF/container.xml" in names:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            rootfile = next((el for el in container.iter() if el.tag.endswith("rootfile")), None)
            opf_path = rootfile.attrib.get("full-path") if rootfile is not None else None
            if opf_path and opf_path in names:
                opf = ET.fromstring(z.read(opf_path))
                opf_dir = posixpath.dirname(opf_path)
                manifest: dict[str, tuple[str, str]] = {}
                for el in opf.iter():
                    if el.tag.endswith("item") and "id" in el.attrib and "href" in el.attrib:
                        href = unquote(el.attrib["href"].split("#", 1)[0])
                        rel = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else posixpath.normpath(href)
                        manifest[el.attrib["id"]] = (rel, el.attrib.get("properties", ""))
                ordered: list[str] = []
                for el in opf.iter():
                    if el.tag.endswith("itemref") and "idref" in el.attrib:
                        entry = manifest.get(el.attrib["idref"])
                        if entry is None:
                            continue
                        member, props = entry
                        if "nav" in props.split():
                            continue
                        if member in names and member.lower().endswith((".xhtml", ".html", ".htm")):
                            ordered.append(member)
                if ordered:
                    return ordered
    except ET.ParseError:
        pass
    return sorted(n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")) and "nav" not in n.lower())


def extract_digital_text(path: Path) -> str:
    """Extract clean logical Arabic text from an ``.epub`` or ``.txt`` file."""
    if path.suffix.lower() != ".epub":
        return normalize_label(path.read_text(encoding="utf-8"))
    parts: list[str] = []
    with zipfile.ZipFile(path) as z:
        for name in _epub_spine_files(z):
            parser = _TextExtractor()
            parser.feed(z.read(name).decode("utf-8", errors="ignore"))
            parser.close()
            parts.append("".join(parser.chunks))
    raw = "\n".join(parts)
    lines = [normalize_label(" ".join(ln.split())) for ln in raw.splitlines() if ln.strip()]
    return "\n".join(lines)


# ---- Consensus Verifiers (pluggable)


class PageVerifier(Protocol):
    def transcribe_page(self, image_path: Path) -> list[str]: ...


class GeminiBatchVerifier:
    """Gemini 3.8 Flash Batch API (and optional synchronous fallback) verifier."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_GEMINI_MODEL):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model

    def build_request(self, key: str, image_path: Path) -> dict:
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        return {
            "key": key,
            "request": {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": STRICT_PRINTED_ARABIC_PROMPT},
                            {"inline_data": {"mime_type": mime, "data": b64}},
                        ],
                    }
                ],
                "generation_config": {
                    "temperature": 0.0,
                    "max_output_tokens": 4096,
                    "thinking_config": {"thinking_budget": 0},
                },
            },
        }

    def write_batch_jsonl(self, page_images: list[tuple[str, Path]], out_jsonl: Path) -> Path:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for key, img_path in page_images:
                f.write(json.dumps(self.build_request(key, img_path), ensure_ascii=False) + "\n")
        return out_jsonl

    def submit_batch(self, jsonl_path: Path, display_name: str = "waraqa-align") -> dict:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is required to submit a Gemini Batch job.")
        # Upload JSONL via Gemini File API (resumable/multipart simple upload)
        upload_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={self.api_key}"
        raw_bytes = jsonl_path.read_bytes()
        req = urllib.request.Request(
            upload_url,
            data=raw_bytes,
            headers={
                "X-Goog-Upload-Protocol": "raw",
                "Content-Type": "application/jsonl",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            uploaded = json.loads(resp.read().decode("utf-8"))
        file_name = uploaded["file"]["name"]

        # Create Batch GenerateContent job
        batch_url = f"{GEMINI_API_BASE}/models/{self.model}:batchGenerateContent?key={self.api_key}"
        payload = json.dumps(
            {"batch": {"display_name": display_name, "input_config": {"file_name": file_name}}}
        ).encode("utf-8")
        req2 = urllib.request.Request(
            batch_url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req2, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def poll_and_download(self, batch_name: str, out_jsonl: Path, poll_interval: float = 15.0) -> dict[str, list[str]]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required.")
        status_url = f"{GEMINI_API_BASE}/{batch_name}?key={self.api_key}"
        while True:
            with urllib.request.urlopen(status_url, timeout=60) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            state = info.get("metadata", {}).get("state") or info.get("state", "")
            if info.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
                break
            time.sleep(poll_interval)
        if state == "JOB_STATE_FAILED" or info.get("error"):
            raise RuntimeError(f"Gemini batch job failed: {info.get('error') or info}")
        out_file = (
            info.get("response", {}).get("responsesFile")
            or info.get("dest", {}).get("fileName")
            or info.get("metadata", {}).get("output", {}).get("responsesFile")
        )
        if not out_file:
            raise RuntimeError(f"Could not find output file in Gemini batch response: {info}")
        dl_url = f"https://generativelanguage.googleapis.com/download/v1beta/{out_file}:download?alt=media&key={self.api_key}"
        with urllib.request.urlopen(dl_url, timeout=120) as resp:
            out_jsonl.write_bytes(resp.read())
        return parse_gemini_batch_results(out_jsonl)

    def transcribe_page(self, image_path: Path) -> list[str]:
        """Synchronous single-page fallback (handy for quick tests without batching)."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required.")
        req_body = self.build_request(image_path.stem, image_path)["request"]
        url = f"{GEMINI_API_BASE}/models/{self.model}:generateContent?key={self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _extract_gemini_lines(data)


class QwenVLVerifier:
    """OpenAI-compatible vision API verifier (DeepInfra / OpenRouter / self-hosted vLLM Qwen-VL)."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def transcribe_page(self, image_path: Path) -> list[str]:
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": STRICT_PRINTED_ARABIC_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return [normalize_label(ln) for ln in text.splitlines() if ln.strip()]


class PrecomputedTextVerifier:
    """Reads pre-existing per-page OCR text files (e.g. from tahweel / Google Drive OCR / Kraken)."""

    def __init__(self, text_dir: Path):
        self.text_dir = text_dir

    def transcribe_page(self, image_path: Path) -> list[str]:
        txt = self.text_dir / f"{image_path.stem}.txt"
        if not txt.exists():
            return []
        return [normalize_label(ln) for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]


_LATEX_SUP = re.compile(r"\^\{\s*([(\[]?[0-9۰-۹٠-٩*]+[)\]]?)\s*\}")
_PERSIAN_TO_ARABIC_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")


def _clean_vlm_line(line: str) -> str:
    """Clean VLM formatting artifacts (LaTeX superscripts, Persian digit codepoints) from Arabic transcripts."""
    s = _LATEX_SUP.sub(r"\1", line)
    s = s.translate(_PERSIAN_TO_ARABIC_DIGITS)
    return normalize_label(s)


def _extract_gemini_lines(response: dict) -> list[str]:
    candidates = response.get("candidates") or []
    if not candidates:
        return []
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts)
    return [_clean_vlm_line(ln) for ln in text.splitlines() if ln.strip()]


def parse_gemini_batch_results(jsonl_path: Path) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for row in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        item = json.loads(row)
        key = item.get("key")
        resp = item.get("response") or {}
        if key:
            results[key] = _extract_gemini_lines(resp)
    return results


# ---- Consensus Alignment Core


try:
    from rapidfuzz.distance import Levenshtein as _RFLev
except ImportError:  # pragma: no cover
    _RFLev = None


def _cer(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0
    if _RFLev is not None:
        return _RFLev.distance(a, b) / max(len(a), len(b))
    m, n = len(a), len(b)
    row = list(range(n + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1] / max(m, n)


def best_matching_line(query: str, candidates: list[str]) -> tuple[str | None, float]:
    """Find the candidate line with lowest base-letter CER against ``query``."""
    q_base = base_text(query)
    if len(q_base) < 3:
        return None, 1.0
    best_cand: str | None = None
    best_score = 1.0
    for cand in candidates:
        c_base = base_text(cand)
        if not c_base or abs(len(c_base) - len(q_base)) > max(6, 0.35 * len(q_base)):
            continue
        if SequenceMatcher(None, q_base, c_base).quick_ratio() < 0.75:
            continue
        d = _cer(q_base, c_base)
        if d < best_score:
            best_score = d
            best_cand = cand
    return best_cand, best_score


def align_line_to_digital_corpus(
    query: str,
    digital_words: list[str],
    digital_base_words: list[str],
    word_index: dict[str, list[int]] | None = None,
) -> tuple[str | None, float]:
    """Locate the exact contiguous word span in an EPUB/Shamela book matching ``query``."""
    q_words = base_text(query).split()
    k = len(q_words)
    if k < 2 or len(digital_base_words) < k:
        return None, 1.0
    q_str = " ".join(q_words)
    # Pick the rarest (or longest) word as anchor for O(hits) lookup
    if word_index is not None:
        anchor_pos = min(range(k), key=lambda i: len(word_index.get(q_words[i], ())) or 10**9)
        raw_positions = word_index.get(q_words[anchor_pos], ())
        hits = [pos - anchor_pos for pos in raw_positions if pos >= anchor_pos]
    else:
        anchor_pos = max(range(k), key=lambda i: len(q_words[i]))
        anchor_word = q_words[anchor_pos]
        hits = [i - anchor_pos for i, w in enumerate(digital_base_words) if w == anchor_word and i >= anchor_pos]
    if len(hits) > 250 and k >= 2:
        other_pos = 0 if anchor_pos != 0 else 1
        hits = [
            s
            for s in hits
            if 0 <= s + other_pos < len(digital_base_words) and digital_base_words[s + other_pos] == q_words[other_pos]
        ]
    best_span: str | None = None
    best_cer = 1.0
    for start in hits[:300]:
        for delta in (0, -1, 1):
            s0 = start + delta
            if s0 < 0:
                continue
            for length in (k, k - 1, k + 1):
                if length < 2 or s0 + length > len(digital_base_words):
                    continue
                cand_base = " ".join(digital_base_words[s0 : s0 + length])
                d = _cer(q_str, cand_base)
                if d < best_cer:
                    best_cer = d
                    best_span = " ".join(digital_words[s0 : s0 + length])
                    if best_cer == 0.0:
                        return best_span, 0.0
    return best_span, best_cer


@dataclass
class ConsensusConfig:
    min_confidence: float = 0.70
    max_s1_verifier_base_cer: float = 0.22  # confirms Stage-1 crop corresponds to the exact verifier line
    max_base_cer: float = 0.03  # >= 97% base-letter agreement between Verifier (Gemini) and EPUB/Shamela
    max_strict_cer: float = 0.08  # fallback strict Stage-1 <-> Verifier agreement when digital text lacks footnotes
    min_chars: int = 6


def filter_consensus_lines(
    stage1_records: list[dict],
    verifier_pages: dict[str, list[str]],
    digital_text: str | None = None,
    config: ConsensusConfig | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Apply two-reader consensus filtering preserving strictly-as-printed Arabic ink.

    - **Three-way verified (body lines):** The seed reader matches the verifier crop (``<= max_s1_verifier_base_cer``)
      AND the verifier agrees with the book's digital EPUB/Shamela text at ``<= max_base_cer``.
      Because digital editions often add edited tashkeel that isn't printed, we keep the strictly-printed
      verifier transcript (or EPUB when both match strictly) — capturing the hard 2-20% seed-reader errors
      that drive real-book generalization.
    - **Two-reader fallback (footnotes / un-digitized books):** When digital text omits a line (e.g. footnotes) or
      is absent, require tight seed <-> verifier agreement (``base <= 0.06`` and ``strict <= max_strict_cer``)
      and high seed confidence (``>= 0.85``).
    """
    config = config or ConsensusConfig()
    digital_words = re.split(r"\s+", normalize_label(digital_text)) if digital_text else []
    digital_base_words = [base_text(w) for w in digital_words]
    word_index: dict[str, list[int]] = {}
    for pos, w in enumerate(digital_base_words):
        if w:
            word_index.setdefault(w, []).append(pos)

    kept: list[dict] = []
    stats = {
        "total": 0,
        "kept": 0,
        "kept_3way": 0,
        "kept_2reader": 0,
        "drop_short": 0,
        "drop_conf": 0,
        "drop_verifier": 0,
        "drop_consensus": 0,
    }
    for rec in stage1_records:
        stats["total"] += 1
        s1_text = normalize_label(rec["stage1_text"])
        if len(strip_diacritics(s1_text)) < config.min_chars:
            stats["drop_short"] += 1
            continue
        conf = float(rec.get("confidence", 0.0))
        if conf < config.min_confidence:
            stats["drop_conf"] += 1
            continue

        page_lines = verifier_pages.get(rec["page_name"], [])
        v_match, s1_v_base_cer = best_matching_line(s1_text, page_lines)
        if v_match is None or s1_v_base_cer > config.max_s1_verifier_base_cer:
            stats["drop_verifier"] += 1
            continue

        label: str | None = None
        source = ""
        if digital_words:
            epub_span, epub_base_cer = align_line_to_digital_corpus(
                v_match, digital_words, digital_base_words, word_index
            )
            if epub_span is not None and epub_base_cer <= config.max_base_cer:
                v_norm = normalize_label(v_match)
                epub_norm = normalize_label(epub_span)
                # Preserve unanimous printed ink when Stage-1 and Verifier agree identically; only borrow
                # digital-edition spelling when the two visual readers disagree and the EPUB is a near-exact match.
                label = epub_norm if s1_text != v_norm and _cer(epub_norm, v_norm) <= 0.02 else v_norm
                source = "3way_printed"
                stats["kept_3way"] += 1

        if label is None:
            # Footnotes or un-digitized scans: require tight Stage-1 <-> Verifier agreement
            if s1_v_base_cer <= 0.06 and _cer(s1_text, v_match) <= config.max_strict_cer and conf >= 0.85:
                label = normalize_label(v_match)
                source = "2reader_strict"
                stats["kept_2reader"] += 1
            else:
                stats["drop_consensus"] += 1
                continue

        kept.append({**rec, "label": label, "verifier_text": v_match, "consensus_source": source})
        stats["kept"] += 1
    return kept, stats


# ---- CLI Commands


def cmd_prepare(args: argparse.Namespace) -> int:
    pages_sel = parse_page_range(args.pages) if args.pages is not None else None
    work = args.work_dir
    (work / "pages").mkdir(parents=True, exist_ok=True)
    (work / "crops").mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    lines_onnx = str(args.lines_model) if args.lines_model else hf_hub_download(AUX_HUB_REPO, LINE_FINDER)
    detector = TextLineDetector(lines_onnx)
    reader = _load_reader(args.reader)

    stage1_records: list[dict] = []
    page_images: list[tuple[str, Path]] = []

    for page_img in iter_pages(args.pdf, pages_sel):
        gray = page_img.image.convert("L")
        arr = np.asarray(gray)
        page_jpg = work / "pages" / f"{page_img.name}.jpg"
        page_img.image.save(page_jpg, quality=85)
        page_images.append((page_img.name, page_jpg))

        boxes = sorted(detector.detect(arr), key=lambda b: (b[1], -b[2]))
        crops = [line_crop(arr, b) for b in boxes]
        reads = reader.recognize(crops, split=False) if crops else []
        for idx, (box, crop, rec) in enumerate(zip(boxes, crops, reads)):
            crop_rel = f"crops/{page_img.name}_l{idx:03d}.png"
            Image.fromarray(crop).save(work / crop_rel)
            stage1_records.append(
                {
                    "book_id": args.book_id or args.pdf.stem,
                    "page_name": page_img.name,
                    "crop_rel": crop_rel,
                    "box": [round(v, 1) for v in box],
                    "stage1_text": rec.text,
                    "confidence": round(rec.confidence, 4),
                }
            )

    (work / "stage1.json").write_text(json.dumps(stage1_records, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.epub:
        (work / "digital.txt").write_text(extract_digital_text(args.epub), encoding="utf-8")

    verifier = GeminiBatchVerifier(model=args.gemini_model)
    jsonl = verifier.write_batch_jsonl(page_images, work / "gemini_batch_in.jsonl")
    print(f"prepared {len(page_images)} pages, {len(stage1_records)} lines -> {jsonl}")
    return 0


def cmd_prepare_hf(args: argparse.Namespace) -> int:
    """Prepare real scanned pages from a Hugging Face parquet dataset (e.g. freococo/ocr_arabic_books)."""
    import io

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    work = args.work_dir
    (work / "pages").mkdir(parents=True, exist_ok=True)
    (work / "crops").mkdir(parents=True, exist_ok=True)

    lines_onnx = str(args.lines_model) if args.lines_model else hf_hub_download(AUX_HUB_REPO, LINE_FINDER)
    detector = TextLineDetector(lines_onnx)
    reader = _load_reader(args.reader)

    parquet_path = hf_hub_download(args.repo, args.parquet, repo_type="dataset")
    table = pq.read_table(parquet_path)
    total_rows = len(table)
    start = max(0, args.start)
    step = max(1, args.stride)
    indices = list(range(start, total_rows, step))[: args.max_pages]

    stage1_records: list[dict] = []
    page_images: list[tuple[str, Path]] = []
    digital_parts: list[str] = []
    book_id = args.book_id or Path(args.parquet).parent.name or "hf_book"

    for row_i in indices:
        im_bytes = table["image"][row_i].as_py()["bytes"]
        pil = Image.open(io.BytesIO(im_bytes))
        if max(pil.size) > 2200:
            pil.thumbnail((2200, 2200), Image.Resampling.LANCZOS)
        gray = pil.convert("L")
        arr = np.asarray(gray)
        page_name = f"{book_id}_r{row_i:05d}"
        page_jpg = work / "pages" / f"{page_name}.jpg"
        rgb = pil.convert("RGB")
        if max(rgb.size) > 1800:
            rgb.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        rgb.save(page_jpg, quality=85)
        page_images.append((page_name, page_jpg))

        for col in ("page_header", "body", "footnotes", "text"):
            if col in table.column_names:
                val = table[col][row_i].as_py()
                if val:
                    digital_parts.append(normalize_label(val))

        boxes = sorted(detector.detect(arr), key=lambda b: (b[1], -b[2]))
        crops = [line_crop(arr, b) for b in boxes]
        reads = reader.recognize(crops, split=False) if crops else []
        for idx, (box, crop, rec) in enumerate(zip(boxes, crops, reads)):
            crop_rel = f"crops/{page_name}_l{idx:03d}.png"
            Image.fromarray(crop).save(work / crop_rel)
            stage1_records.append(
                {
                    "book_id": book_id,
                    "page_name": page_name,
                    "crop_rel": crop_rel,
                    "box": [round(v, 1) for v in box],
                    "stage1_text": rec.text,
                    "confidence": round(rec.confidence, 4),
                }
            )

    (work / "stage1.json").write_text(json.dumps(stage1_records, ensure_ascii=False, indent=2), encoding="utf-8")
    if digital_parts:
        (work / "digital.txt").write_text("\n".join(digital_parts), encoding="utf-8")
    verifier = GeminiBatchVerifier(model=args.gemini_model)
    jsonl = verifier.write_batch_jsonl(page_images, work / "gemini_batch_in.jsonl")
    print(f"prepared {len(page_images)} pages ({book_id}), {len(stage1_records)} lines -> {jsonl}")
    return 0


def cmd_submit_gemini(args: argparse.Namespace) -> int:
    work = args.work_dir
    verifier = GeminiBatchVerifier(model=args.gemini_model)
    job = verifier.submit_batch(work / "gemini_batch_in.jsonl", display_name=f"waraqa-{work.name}")
    (work / "gemini_job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"submitted Gemini Batch job: {job.get('name')}")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    work = args.work_dir
    stage1_records = json.loads((work / "stage1.json").read_text(encoding="utf-8"))
    digital = (work / "digital.txt").read_text(encoding="utf-8") if (work / "digital.txt").exists() else None

    if args.verifier_jsonl:
        verifier_pages = parse_gemini_batch_results(args.verifier_jsonl)
    elif args.precomputed_dir:
        v = PrecomputedTextVerifier(args.precomputed_dir)
        verifier_pages = {p.stem: v.transcribe_page(p) for p in sorted((work / "pages").glob("*.jpg"))}
    else:
        job = json.loads((work / "gemini_job.json").read_text(encoding="utf-8"))
        verifier = GeminiBatchVerifier(model=args.gemini_model)
        verifier_pages = verifier.poll_and_download(job["name"], work / "gemini_batch_out.jsonl")

    cfg = ConsensusConfig(
        min_confidence=args.min_conf,
        max_base_cer=args.max_base_cer,
        max_strict_cer=args.max_strict_cer,
    )
    kept, stats = filter_consensus_lines(stage1_records, verifier_pages, digital, cfg)

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    tsv_rows: list[str] = []
    for k, rec in enumerate(kept):
        src = work / rec["crop_rel"]
        dst_rel = f"images/{rec['page_name']}_{k:06d}.png"
        (out / dst_rel).write_bytes(src.read_bytes())
        tsv_rows.append(f"{dst_rel}\t{rec['label']}")

    (out / "labels.tsv").write_text("\n".join(tsv_rows) + ("\n" if tsv_rows else ""), encoding="utf-8")
    (out / "manifest.json").write_text(
        json.dumps({"stats": stats, "kept_count": len(kept), "books": sorted({r["book_id"] for r in kept})}, indent=2),
        encoding="utf-8",
    )
    print(f"consensus stats: {stats} -> wrote {len(tsv_rows)} lines to {out / 'labels.tsv'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arabic real-book consensus alignment pipeline.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare", help="detect/read lines with a seed reader and build Gemini Batch JSONL")
    p1.add_argument("--pdf", type=Path, required=True)
    p1.add_argument("--epub", type=Path, help="matching EPUB or UTF-8 .txt digital book (optional)")
    p1.add_argument("--reader", type=Path, required=True, help="seed reader .onnx model")
    p1.add_argument("--lines-model", type=Path, help="optional local book/lines.onnx path")
    p1.add_argument("--pages", help="optional 1-based PDF page range, e.g. 5-150")
    p1.add_argument("--book-id", help="unique book id for leak-free train/test splitting")
    p1.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    p1.add_argument("--work-dir", type=Path, required=True)
    p1.set_defaults(func=cmd_prepare)

    p1b = sub.add_parser("prepare-hf", help="extract real scanned pages from a HF parquet dataset + build Gemini JSONL")
    p1b.add_argument("--repo", default="freococo/ocr_arabic_books")
    p1b.add_argument("--parquet", required=True, help="parquet path inside the HF dataset repo")
    p1b.add_argument("--reader", type=Path, required=True, help="Stage-1 reader .onnx model")
    p1b.add_argument("--lines-model", type=Path, help="optional local book/lines.onnx path")
    p1b.add_argument("--book-id", help="unique book id for leak-free splitting")
    p1b.add_argument("--start", type=int, default=15, help="skip frontmatter pages")
    p1b.add_argument("--stride", type=int, default=3, help="sample every Nth page for diversity")
    p1b.add_argument("--max-pages", type=int, default=200)
    p1b.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    p1b.add_argument("--work-dir", type=Path, required=True)
    p1b.set_defaults(func=cmd_prepare_hf)

    p2 = sub.add_parser("submit-gemini", help="upload JSONL and launch Gemini 3.8 Flash Batch job")
    p2.add_argument("--work-dir", type=Path, required=True)
    p2.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    p2.set_defaults(func=cmd_submit_gemini)

    p3 = sub.add_parser("collect", help="download verifier results and write consensus-filtered labels.tsv")
    p3.add_argument("--work-dir", type=Path, required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--verifier-jsonl", type=Path, help="existing Gemini Batch output JSONL (skip polling)")
    p3.add_argument("--precomputed-dir", type=Path, help="folder of <page_name>.txt files from tahweel/local OCR")
    p3.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    p3.add_argument("--min-conf", type=float, default=0.70)
    p3.add_argument("--max-base-cer", type=float, default=0.03)
    p3.add_argument("--max-strict-cer", type=float, default=0.08)
    p3.set_defaults(func=cmd_collect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
