"""Unified, acceptance-tested benchmark scorer with paired cluster bootstrap CIs & Holm correction.

Reuses vendored, byte-for-byte unchanged ``eval/vendor/kitab_official.py`` and
``eval/vendor/nuqta_score.py`` for all official KITAB-Bench and Misraj-DocOCR / Baseer metrics.

Additional diagnostic metrics (all strictly NFC, never NFKC):
  - Symmetric plain-text Exact-Letter CER (strips HTML/Markdown/<img>/bare ``image here`` while
    keeping table cells) + Order-insensitive token-multiset F1
  - Exact paired cluster bootstrap for CER, TEDS, chrF2, MARS, and KITAB macro averages (10,000
    replicates, seed=0) with minimum-cluster guard (k >= 20) and Holm-Bonferroni correction across
    headline row-winner bolding decisions
  - Strict validation against ``eval/datasets.lock.json`` (dataset provenance, image SHA-256,
    reference integrity, 400-row KHATT-paragraph rejection, per-model ``--hyp-field`` without
    silent fallback, refusal/error accounting + matched successful-only subsets)
  - Optional Tashkeel F1/DER & directional letter confusions (Arabic-letter eligibility denominator;
    enabled ONLY on explicitly marked print-verified vocalized sets, never on Al-Ghayah-50)
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from Levenshtein import distance as lev  # noqa: E402
from Levenshtein import editops  # noqa: E402
from sacrebleu.metrics.chrf import CHRF  # noqa: E402

from eval.run_waraqa import (  # noqa: E402
    DATASET_GROUPS,
    DEFAULT_LOCK_PATH,
    atomic_write_json,
    iter_jsonl_strict,
    load_lock,
    load_locked_metadata,
    route_image,
    sha256_file,
)
from eval.vendor import kitab_official, nuqta_score  # noqa: E402
from waraqa.alphabet import ARABIC_LETTER_RE, base_text  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
VENDOR_DIR = EVAL_DIR / "vendor"
DEFAULT_DEV_IDS_PATH = EVAL_DIR / "dev_ids.json"
DEFAULT_CLUSTER_MAPS_PATH = EVAL_DIR / "cluster_maps.json"
DEFAULT_COMPETITORS_LOCK_PATH = EVAL_DIR / "competitors.lock.json"

MIN_CLUSTERS_FOR_CI = 20
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _norm_sha256(val: Any, *, field: str, context: str) -> str:
    s = str(val or "").strip()
    if not _SHA256_HEX_RE.fullmatch(s):
        raise ValueError(f"{context}: invalid SHA-256 hex for {field!r}: {val!r}")
    return s.lower()


def _is_waraqa_fresh_run(run_config: dict[str, Any] | None, raw_rows: dict[str, dict[str, Any]]) -> bool:
    """Detect fresh Waraqa runs independently of ``reader_sha256`` truthiness (so ``""``/``None`` cannot bypass)."""
    if not run_config or run_config.get("provenance_kind") != "fresh_run":
        return False
    if run_config.get("model_family") == "waraqa":
        return True
    waraqa_cfg_keys = ("reader_sha256", "models_sha256", "waraqa_version", "router", "primary_misraj_serialization")
    if any(k in run_config for k in waraqa_cfg_keys):
        return True
    return any("model_reader_sha256" in r for r in raw_rows.values())


FORBIDDEN_HYP_FIELDS = frozenset(
    {
        "ref",
        "reference",
        "id",
        "dataset",
        "dataset_commit_sha",
        "image_sha256",
        "model_reader_sha256",
        "waraqa_version",
        "git_sha",
        "error",
        "finish_reason",
        "route",
        "width",
        "height",
        "elapsed_s",
    }
)

# Row fields that must agree with run_config.json under strict scoring, so predictions from one model or
# setting cannot be scored under another's run record: (row key, run_config keys in order of preference).
ROW_IDENTITY_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("competitor_key", ("competitor_key",)),
    ("variant", ("variant",)),
    ("model_commit_sha", ("hf_commit_sha", "adapter_commit_sha")),
    ("decoding_sha256", ("decoding_sha256",)),
    ("runner_sha256", ("runner_sha256",)),
    ("base_commit_sha", ("base_commit_sha",)),
    ("model_id", ("model_id",)),
    ("tahweel_binary_sha256", ("tahweel_binary_sha256",)),
    ("cli_config_sha256", ("cli_config_sha256",)),
)

# Fields each competitor runner writes on every row of a fresh run (``model_family`` in run_config.json).
# Strict scoring requires them, so rows written by another runner, which lack them, cannot pass as this one's.
# Runs from other families (Waraqa, which has its own checks, and the GGUF timing runs) are not covered.
REQUIRED_ROW_IDENTITY_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "nuqta": ("competitor_key", "variant", "model_commit_sha", "decoding_sha256", "runner_sha256"),
    "qari": ("competitor_key", "variant", "model_commit_sha", "base_commit_sha", "decoding_sha256", "runner_sha256"),
    "gemini": ("competitor_key", "model_id", "decoding_sha256", "runner_sha256"),
    "tahweel": ("competitor_key", "tahweel_binary_sha256", "cli_config_sha256", "runner_sha256"),
    "tesseract": ("route",),
}

# The page segmentation mode run_tesseract.py uses for each route.
TESSERACT_ROUTE_PSM: dict[str, int] = {"page": 3, "line-split": 6, "psm6": 6, "psm7": 7}

# The model family each pinned competitor key belongs to (keys of eval/competitors.lock.json). Fresh Waraqa
# runs have no competitor key.
COMPETITOR_FAMILY: dict[str, str] = {
    "nuqta-0.8b": "nuqta",
    "nuqta-4b": "nuqta",
    "nuqta-0.8b-gguf-cpu": "nuqta-gguf",
    "qari-0.4.0": "qari",
    "tesseract-5": "tesseract",
    "tahweel": "tahweel",
    "gemini": "gemini",
}

# Image policies of the competitor runners, as in eval/competitors/nuqta_upstream/preprocess.py: "native" feeds
# the image as it is, "cap" is plain() (shrink to 2.4 MP when larger) and "enlarge" is prepare(enlarge_pages=True)
# (also grow page-shaped images to 2.4 MP). Rows record the fed size as prep_width/prep_height.
NUQTA_TRAIN_PIXELS = 2_400_000
NUQTA_PAGE_MIN_SHORT_SIDE = 450
NUQTA_PAGE_MAX_ASPECT = 2.0
NUQTA_VARIANT_IMAGE_POLICY: dict[str, str] = {"recommended": "enlarge", "as-given": "cap"}
QARI_VARIANT_IMAGE_POLICY: dict[str, str] = {"native_cap_2.4mp": "cap"}
# diag_wrap_v*.py --prep replaces plain() only, so it changes "cap" runs and leaves prepare() runs alone.
DIAG_PREP_OVERRIDE_POLICY: dict[str, str | None] = {"unchanged": None, "identity": "native", "enlarge": "enlarge"}

PINNED_VENDOR_SHA256: dict[str, str] = {
    "kitab_official.py": "0b8b3bc815b3484a90fdb62538e44ec6ba2bd8d6084919afbb3fadb8545de05d",
    "nuqta_score.py": "ff7199d05b58e63c6f39cae69ba059cca14d981180f2606274265f16d9b9338e",
    "nuqta_excluded_ids.json": "ffdfa55a63736db30f2d4f153935755630ffdc89e82e7a29e44342b330043698",
}

# Kept in step with run_gemini.py REFUSAL_REASONS (plus CONTENT_FILTER for other clouds). A row only counts
# as a refusal when its finish reason is listed here AND its output is empty.
REFUSAL_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "OTHER", "CONTENT_FILTER"}
)

# Explicit Arabic vocalization inventory (8 core harakat + dagger alef) — NEVER NFKC.
VOCALIZATION_MARKS = frozenset(
    {
        "\u064b",
        "\u064c",
        "\u064d",
        "\u064e",
        "\u064f",
        "\u0650",
        "\u0651",
        "\u0652",
        "\u0670",
    }
)
VOCALIZATION_RE = re.compile(r"[\u064B-\u0652\u0670]")
TATWEEL = "\u0640"

# Symmetric plain-text normalizer regexes:
# Paired <img|image>...</img|image> runs FIRST with negative lookahead forbidding nested <img|<image opens,
# so `<image>image here</image>` is stripped cleanly AND `<img src="a"> text <img>b</img>` keeps `text`!
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_IMG_PAIRED = re.compile(
    r"<(img|image)\b(?![^>]*/>)[^>]*>(?:(?!<(?:img|image)\b).)*?</\1>",
    re.I | re.S,
)
_HTML_IMG_SELF = re.compile(r"<(?:img|image)\b[^>]*/>", re.I)
_HTML_IMG_OPEN = re.compile(r"</?(?:img|image)\b[^>]*>", re.I)
_BARE_IMAGE_HERE = re.compile(r"(?im)^\s*(?:\[?\s*image\s+here\s*\]?)\s*$")
_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*")
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_:-]*\b[^>]*/?>")
_PIPE_SEP_LINE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", re.M)
_HR_LINE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,}|—+)[ \t]*$", re.M)
_MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.M)
_MD_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.M)
_MD_LIST_BULLET = re.compile(r"^[ \t]*[-*+][ \t]+", re.M)
_MD_EMPH = re.compile(r"(\*\*|__|\*|_|~~|`)")
_MD_ESCAPED = re.compile(r"\\([\\`*_\[\]<>|#.+\-=()])")


def verify_vendor_digests() -> None:
    """Assert vendored KITAB / Nuqta files are byte-for-byte unchanged."""
    for name, expected in PINNED_VENDOR_SHA256.items():
        path = VENDOR_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing vendored file: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"vendored file {name} modified: expected {expected}, got {actual}")


def sanitize_json(obj: Any) -> Any:
    """Recursively strip private ``_`` keys and replace non-finite floats (NaN/Inf) with ``None``."""
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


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
    # Paired innermost <img|image>...</img|image> runs BEFORE self-closing/unclosed opens!
    s = _HTML_IMG_PAIRED.sub(" ", s)
    s = _HTML_IMG_SELF.sub(" ", s)
    s = _HTML_IMG_OPEN.sub(" ", s)
    s = _MD_IMAGE.sub(" ", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _BARE_IMAGE_HERE.sub(" ", s)
    s = _PIPE_SEP_LINE.sub(" ", s)
    s = _HR_LINE.sub(" ", s)
    s = _HTML_TAG.sub(" ", s)
    s = html_lib.unescape(s)
    s = _MD_HEADING.sub("", s)
    s = _MD_QUOTE.sub("", s)
    s = _MD_LIST_BULLET.sub("", s)
    s = _MD_EMPH.sub("", s)
    s = _MD_ESCAPED.sub(r"\1", s)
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
    norm_marks = [unicodedata.normalize("NFC", m) for m in marks]
    return "".join(bases), norm_marks


def tashkeel_and_confusion_metrics(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute aligned Tashkeel F1, conditional DER, Arabic-letter invented-mark rate, and directional confusions."""
    matched_bases = total_ref_bases = 0
    matched_arabic = total_ref_arabic = 0

    tp = fp = fn = 0
    ref_vocalized = cond_errors = 0
    ref_unvocalized_arabic = invented_marks_arabic = 0

    elig: Counter[str] = Counter()
    conf: Counter[str] = Counter()

    for r_raw, h_raw in zip(refs, hyps):
        rb, rm = _base_and_marks(r_raw)
        hb, hm = _base_and_marks(h_raw)
        total_ref_bases += len(rb)
        for ch in rb:
            if ARABIC_LETTER_RE.fullmatch(ch):
                total_ref_arabic += 1
            if ch in ("ي", "ى", "ة", "ه", "أ", "إ", "آ"):
                elig[ch] += 1

        ops = editops(rb, hb)
        r_idx = h_idx = op_i = 0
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
            is_arabic = bool(ARABIC_LETTER_RE.fullmatch(rb[r_idx]))
            if is_arabic:
                matched_arabic += 1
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
            elif is_arabic:
                ref_unvocalized_arabic += 1
                if h_mark:
                    invented_marks_arabic += 1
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
    inv_rate = invented_marks_arabic / ref_unvocalized_arabic if ref_unvocalized_arabic > 0 else float("nan")
    hamza_elig = elig["أ"] + elig["إ"] + elig["آ"]

    def _per_k(num: int, den: int) -> float:
        return 1000.0 * num / den if den > 0 else float("nan")

    return {
        "alignment_coverage": matched_bases / max(1, total_ref_bases),
        "arabic_letter_alignment_coverage": matched_arabic / max(1, total_ref_arabic),
        "ref_vocalized_bases": ref_vocalized,
        "ref_unvocalized_arabic_letters": ref_unvocalized_arabic,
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
def _check_tesseract_row(rec: dict[str, Any], *, context: str) -> None:
    """Check a Tesseract row's PSM against its route.

    The route itself is checked against the run's mode and the image geometry by the caller.
    """
    route, psm = rec.get("route"), rec.get("psm")
    if psm != TESSERACT_ROUTE_PSM.get(str(route)):
        raise ValueError(f"{context} psm={psm!r} does not match route={route!r}")


def expected_prep_size(width: int, height: int, policy: str) -> tuple[int, int]:
    """The image size a competitor runner feeds its model under ``policy`` (see ``NUQTA_TRAIN_PIXELS``)."""
    area = width * height

    def scaled() -> tuple[int, int]:
        k = (NUQTA_TRAIN_PIXELS / area) ** 0.5
        return (max(32, int(width * k)), max(32, int(height * k)))

    if policy == "native":
        return (width, height)
    if policy == "cap":
        return scaled() if area > NUQTA_TRAIN_PIXELS else (width, height)
    if policy == "enlarge":
        is_page = (
            max(width, height) / max(min(width, height), 1) <= NUQTA_PAGE_MAX_ASPECT
            and min(width, height) >= NUQTA_PAGE_MIN_SHORT_SIDE
        )
        grow = is_page and area < NUQTA_TRAIN_PIXELS
        return scaled() if grow or area > NUQTA_TRAIN_PIXELS else (width, height)
    raise ValueError(f"unknown image policy {policy!r}")


def run_image_policy(
    family: str | None, run_config: dict[str, Any], diag_meta: dict[str, Any] | None, *, context: str
) -> str | None:
    """The image policy a fresh competitor run used, from run_config.json and any diag_meta.json sidecar."""
    if family == "tesseract":
        return "enlarge" if run_config.get("enlarge_24mp") else "native"
    if family in ("nuqta", "nuqta-gguf"):
        table = NUQTA_VARIANT_IMAGE_POLICY
    elif family == "qari":
        table = QARI_VARIANT_IMAGE_POLICY
    else:
        return None
    variant = run_config.get("variant")
    if variant not in table:
        raise ValueError(f"{context}: unknown {family} variant {variant!r} (known: {sorted(table)})")
    base = table[variant]
    override = (diag_meta or {}).get("prep_override", "unchanged")
    if override not in DIAG_PREP_OVERRIDE_POLICY:
        raise ValueError(f"{context}: unknown diag_meta.json prep_override {override!r}")
    return (DIAG_PREP_OVERRIDE_POLICY[override] or base) if base == "cap" else base


def _check_prep_size(rec: dict[str, Any], family: str, policy: str, *, context: str) -> None:
    """Check that a row's recorded model-input size is what the run's image policy gives for its image."""
    w, h = rec.get("width"), rec.get("height")
    prep = (rec.get("prep_width"), rec.get("prep_height"))
    if prep == (None, None):
        # Native Tesseract runs from before prep_* was recorded have neither field.
        if family == "tesseract" and policy == "native":
            return
        which = "enlarged Tesseract run" if family == "tesseract" else f"{family!r} run"
        raise ValueError(f"{context} lacks prep_width/prep_height, which every {which} records")
    if rec.get("error") and prep == (0, 0):
        return  # the image failed to load, so nothing was fed
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (w, h, *prep)):
        raise ValueError(f"{context} has non-integer image sizes ({w!r}x{h!r} -> {prep[0]!r}x{prep[1]!r})")
    want = expected_prep_size(w, h, policy)
    if prep != want:
        raise ValueError(
            f"{context} fed a {prep[0]}x{prep[1]} image from {w}x{h}, but the run's {policy!r} image policy "
            f"gives {want[0]}x{want[1]} (run_config.json and any diag_meta.json)"
        )


def load_prediction_rows(
    path: Path,
    *,
    dataset_name: str | None = None,
    lock: dict[str, Any] | None = None,
    data_dir: Path | None = None,
    hyp_field: str = "hyp",
    strict: bool = True,
    run_config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Load prediction JSONL strictly on ``\\n``, validate provenance, and score failures as ``""``.

    Returns ``(rows, n_errors, n_refusals)``. Rejects forbidden fields (e.g. ``ref``) as ``hyp_field``
    and never silently falls back when ``hyp_field`` is missing on a non-error row.
    """
    if hyp_field in FORBIDDEN_HYP_FIELDS:
        raise ValueError(
            f"forbidden --hyp-field {hyp_field!r}: cannot score reference or metadata fields as predictions"
        )

    raw_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    for rec in iter_jsonl_strict(path):
        sid = str(rec["id"])
        if sid in raw_by_id:
            raise ValueError(f"{path}: duplicate prediction id {sid!r}")
        # Always forbid obsolete old-split rows in kitab_khattparagraph even under --allow-partial!
        if dataset_name == "kitab_khattparagraph" and sid.startswith("old-"):
            raise ValueError(f"{path}: obsolete 'old-' split row {sid!r} is forbidden in kitab_khattparagraph")
        if (
            dataset_name is not None
            and "dataset" in rec
            and rec["dataset"] is not None
            and rec["dataset"] != dataset_name
        ):
            raise ValueError(f"{path}: row {sid!r} declares dataset={rec['dataset']!r} != {dataset_name!r}")
        raw_by_id[sid] = rec
        ordered_ids.append(sid)

    if dataset_name == "kitab_khattparagraph" and len(raw_by_id) > 200:
        raise ValueError(f"{path}: kitab_khattparagraph has {len(raw_by_id)} rows (> 200 train-only limit)")

    spec: dict[str, Any] | None = None
    canonical_refs: dict[str, str] | None = None
    canonical_img_hashes: dict[str, str] | None = None
    canonical_sizes: dict[str, tuple[int, int]] = {}
    is_fresh_waraqa = bool(strict and _is_waraqa_fresh_run(run_config, raw_by_id))
    has_any_img_hash = any("image_sha256" in r and r["image_sha256"] for r in raw_by_id.values())
    check_sizes = bool(is_fresh_waraqa or (strict and run_config and run_config.get("force_mode") == "router"))
    if dataset_name is not None and lock is not None and dataset_name in lock.get("datasets", {}):
        spec = lock["datasets"][dataset_name]
        canonical_refs, canonical_img_hashes = load_locked_metadata(
            dataset_name,
            lock,
            data_dir=data_dir,
            include_image_hashes=has_any_img_hash or is_fresh_waraqa,
            out_sizes=canonical_sizes if check_sizes else None,
        )
        expected_ids = set(canonical_refs.keys())
        got_ids = set(raw_by_id.keys())
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        if extra:
            raise ValueError(
                f"{path} ({dataset_name}): unknown/extra IDs not in locked dataset — "
                f"extra={len(extra)} (e.g. {extra[:5]})"
            )
        if strict and missing:
            raise ValueError(
                f"{path} ({dataset_name}): invalid ID coverage — missing={len(missing)} (e.g. {missing[:5]})"
            )
        ordered_ids = [sid for sid in canonical_refs if sid in raw_by_id]

    if is_fresh_waraqa:
        for req_k in ("git_sha", "waraqa_version", "force_mode", "reader_sha256"):
            if not run_config or not run_config.get(req_k):
                raise ValueError(f"{path}: fresh_run run_config.json missing required field {req_k!r}")
    cfg_reader_sha = (
        _norm_sha256(run_config.get("reader_sha256"), field="reader_sha256", context=f"{path.parent}/run_config.json")
        if run_config and (is_fresh_waraqa or "reader_sha256" in run_config)
        else None
    )
    cfg_force_mode = run_config.get("force_mode") if run_config else None
    cfg_git_sha = run_config.get("git_sha") if run_config else None
    cfg_waraqa_ver = run_config.get("waraqa_version") if run_config else None
    family: str | None = None
    image_policy: str | None = None
    if strict and run_config and run_config.get("provenance_kind") == "fresh_run":
        cfg_ctx = f"{path.parent}/run_config.json"
        family = run_config.get("model_family")
        comp_key = run_config.get("competitor_key")
        known = sorted({*COMPETITOR_FAMILY.values(), "waraqa"})
        if family not in known:
            raise ValueError(f"{cfg_ctx}: a fresh_run must declare model_family, one of {known} (got {family!r})")
        if comp_key is not None and comp_key not in COMPETITOR_FAMILY:
            raise ValueError(f"{cfg_ctx}: unknown competitor_key {comp_key!r} (known: {sorted(COMPETITOR_FAMILY)})")
        expected_family = COMPETITOR_FAMILY[comp_key] if comp_key is not None else "waraqa"
        if family != expected_family:
            raise ValueError(
                f"{cfg_ctx}: model_family {family!r} does not match competitor_key {comp_key!r} "
                f"(expected {expected_family!r})"
            )
        diag_path = path.parent / "diag_meta.json"
        diag_meta = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else None
        image_policy = run_image_policy(family, run_config, diag_meta, context=cfg_ctx)
    required_row_keys = REQUIRED_ROW_IDENTITY_BY_FAMILY.get(str(family), ())

    rows: list[dict[str, Any]] = []
    n_errors = 0
    n_refusals = 0
    for sid in ordered_ids:
        rec = raw_by_id[sid]
        if canonical_refs is not None:
            ref = canonical_refs[sid]
            if "ref" in rec and rec["ref"] is not None and rec["ref"] != ref:
                raise ValueError(f"{path} ({dataset_name}): reference text mismatch for id {sid!r}")
            # If the JSONL omits raw refs, require either matching image_sha256 OR matching dataset binding!
            if (
                ("ref" not in rec or rec["ref"] is None)
                and not rec.get("image_sha256")
                and rec.get("dataset") != dataset_name
            ):
                raise ValueError(
                    f"{path} ({dataset_name}): reference-free row {sid!r} lacks both 'image_sha256' and "
                    "matching 'dataset' binding (prevents cross-dataset file substitution)"
                )
        else:
            ref = rec["ref"]

        if (
            spec is not None
            and (rec.get("dataset_commit_sha") or is_fresh_waraqa)
            and rec.get("dataset_commit_sha") != spec["commit_sha"]
        ):
            raise ValueError(
                f"{path} ({dataset_name}): dataset_commit_sha mismatch for {sid!r} "
                f"({rec.get('dataset_commit_sha')!r} != {spec['commit_sha']!r})"
            )
        if strict and cfg_reader_sha is not None:
            row_rsha = _norm_sha256(
                rec.get("model_reader_sha256"), field="model_reader_sha256", context=f"{path} ({sid})"
            )
            if row_rsha != cfg_reader_sha:
                raise ValueError(
                    f"{path} ({dataset_name}): model_reader_sha256 mismatch for {sid!r} "
                    f"({row_rsha!r} != {cfg_reader_sha!r})"
                )
        if (
            strict
            and cfg_git_sha is not None
            and (is_fresh_waraqa or rec.get("git_sha") is not None)
            and rec.get("git_sha") != cfg_git_sha
        ):
            raise ValueError(
                f"{path} ({dataset_name}): git_sha mismatch for {sid!r} ({rec.get('git_sha')!r} != {cfg_git_sha!r})"
            )
        if (
            strict
            and cfg_waraqa_ver is not None
            and (is_fresh_waraqa or rec.get("waraqa_version") is not None)
            and rec.get("waraqa_version") != cfg_waraqa_ver
        ):
            raise ValueError(
                f"{path} ({dataset_name}): waraqa_version mismatch for {sid!r} "
                f"({rec.get('waraqa_version')!r} != {cfg_waraqa_ver!r})"
            )
        if strict and run_config:
            for row_key, cfg_keys in ROW_IDENTITY_KEYS:
                expected = next((run_config[k] for k in cfg_keys if run_config.get(k) is not None), None)
                if expected is not None and rec.get(row_key) is not None and rec[row_key] != expected:
                    raise ValueError(
                        f"{path} ({dataset_name}): {row_key} mismatch for {sid!r} "
                        f"({rec[row_key]!r} != run_config.json {expected!r})"
                    )
            for row_key in required_row_keys:
                if rec.get(row_key) is None:
                    raise ValueError(
                        f"{path} ({dataset_name}): row {sid!r} lacks {row_key!r}, which every {family!r} run records"
                    )
            row_ctx = f"{path} ({dataset_name}): row {sid!r}"
            if family == "tesseract" and rec.get("route") != "error":
                _check_tesseract_row(rec, context=row_ctx)
            if image_policy is not None and not (family == "tesseract" and rec.get("route") == "error"):
                _check_prep_size(rec, str(family), image_policy, context=row_ctx)
        if canonical_img_hashes and (is_fresh_waraqa or rec.get("image_sha256")):
            row_isha = _norm_sha256(rec.get("image_sha256"), field="image_sha256", context=f"{path} ({sid})")
            if row_isha != canonical_img_hashes[sid].lower():
                raise ValueError(
                    f"{path} ({dataset_name}): image_sha256 mismatch for {sid!r} "
                    f"({row_isha!r} != {canonical_img_hashes[sid]!r})"
                )

        # Detect explicit errors / safety refusals BEFORE requiring alternate serialization fields.
        raw_base = rec.get("hyp")
        base_hyp = "" if raw_base is None else str(raw_base)
        finish_reason = str(rec.get("finish_reason") or "").upper()
        is_refusal_reason = finish_reason in REFUSAL_FINISH_REASONS
        has_err_flag = base_hyp.startswith("<<ERROR") or bool(rec.get("error"))
        is_failure_row = (
            base_hyp.startswith("<<ERROR")
            or (is_refusal_reason and not base_hyp.strip())
            or (has_err_flag and (hyp_field not in rec or rec[hyp_field] is None or not str(rec[hyp_field]).strip()))
        )

        # Validate fresh-run geometry & route metadata BEFORE any early return (covers error/refusal rows too!).
        if is_fresh_waraqa and cfg_force_mode is not None:
            row_route = rec.get("route")
            w_val = rec.get("width")
            h_val = rec.get("height")
            if (
                isinstance(w_val, bool)
                or isinstance(h_val, bool)
                or not isinstance(w_val, int)
                or not isinstance(h_val, int)
            ):
                raise ValueError(
                    f"{path} ({dataset_name}): row {sid!r} missing integer width/height ({w_val!r}x{h_val!r})"
                )
            if is_failure_row and row_route == "error":
                if w_val != 0 or h_val != 0:
                    raise ValueError(
                        f"{path} ({dataset_name}): pre-decode error row {sid!r} must record 0x0, got {w_val}x{h_val}"
                    )
            elif sid in canonical_sizes:
                cw, ch = canonical_sizes[sid]
                if (w_val, h_val) != (cw, ch):
                    raise ValueError(
                        f"{path} ({dataset_name}): row {sid!r} dimensions ({w_val}x{h_val}) != canonical ({cw}x{ch})"
                    )
                expected_route = route_image(cw, ch, force_mode=cfg_force_mode)
                if row_route != expected_route:
                    raise ValueError(
                        f"{path} ({dataset_name}): row {sid!r} route={row_route!r} mismatches canonical "
                        f"geometry {cw}x{ch} (expected {expected_route!r})"
                    )
            elif row_route not in ("page", "line-split", "line-nosplit"):
                raise ValueError(f"{path} ({dataset_name}): row {sid!r} invalid route={row_route!r}")

        if base_hyp.startswith("<<ERROR"):
            n_errors += 1
            if is_refusal_reason:
                n_refusals += 1
            rows.append(
                {
                    "id": sid,
                    "ref": ref,
                    "hyp": "",
                    "is_error": True,
                    "is_refusal": is_refusal_reason,
                    "partial_with_error": False,
                }
            )
            continue
        if is_refusal_reason and not base_hyp.strip():
            n_errors += 1
            n_refusals += 1
            rows.append(
                {
                    "id": sid,
                    "ref": ref,
                    "hyp": "",
                    "is_error": True,
                    "is_refusal": True,
                    "partial_with_error": False,
                }
            )
            continue

        # Explicit error row with missing/null/blank requested hyp_field -> clean error (not KeyError).
        if has_err_flag and (hyp_field not in rec or rec[hyp_field] is None or not str(rec[hyp_field]).strip()):
            n_errors += 1
            if is_refusal_reason:
                n_refusals += 1
            rows.append(
                {
                    "id": sid,
                    "ref": ref,
                    "hyp": "",
                    "is_error": True,
                    "is_refusal": is_refusal_reason,
                    "partial_with_error": False,
                }
            )
            continue

        # Require requested hyp_field explicitly on non-error rows — NEVER silently fall back to 'hyp'!
        if hyp_field not in rec or rec[hyp_field] is None:
            raise KeyError(
                f"{path}: requested --hyp-field {hyp_field!r} missing on non-error row {sid!r} "
                f"(available keys: {sorted(rec.keys())})"
            )

        # Validate route vs run_config & canonical geometry on non-error rows under strict scoring.
        if strict and not is_fresh_waraqa and cfg_force_mode is not None:
            row_route = rec.get("route")
            if sid in canonical_sizes and cfg_force_mode == "router":
                cw, ch = canonical_sizes[sid]
                expected_route = route_image(cw, ch, force_mode="router")
                if row_route != expected_route:
                    raise ValueError(
                        f"{path} ({dataset_name}): row {sid!r} route={row_route!r} mismatches canonical "
                        f"geometry {cw}x{ch} (expected {expected_route!r})"
                    )
            if cfg_force_mode != "router" and row_route is not None and row_route != cfg_force_mode:
                raise ValueError(
                    f"{path} ({dataset_name}): row {sid!r} route={row_route!r} != force_mode={cfg_force_mode!r}"
                )

        hyp_val = str(rec[hyp_field])
        # Preserve usable partial outputs intact while retaining failure metadata!
        rows.append(
            {
                "id": sid,
                "ref": ref,
                "hyp": hyp_val,
                "is_error": False,
                "is_refusal": False,
                "partial_with_error": has_err_flag,
                "hit_max_tokens": bool(rec.get("hit_max_tokens")) or finish_reason == "MAX_TOKENS",
            }
        )

    return rows, n_errors, n_refusals


# --------------------------------------------------------------------------- per-dataset scoring & chrF stats
_CHRF_METRIC = CHRF(char_order=6, word_order=0, beta=2, eps_smoothing=False)


def _chrf_per_page_stats(refs: list[str], hyps: list[str]) -> np.ndarray:
    """Return exact per-page sacrebleu CHRF 18-int stats array of shape ``(n, 18)``."""
    raw = _CHRF_METRIC._extract_corpus_statistics(hyps, [refs])
    return np.asarray(raw, dtype=np.int64)


def _chrf_from_summed_stats(stats_arr: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """Exact vectorized equivalent of ``sacrebleu.metrics.chrf.CHRF._compute_f_score`` (eps_smoothing=False)."""
    # stats_arr shape: (..., 18) -> reshape to (..., 6, 3) = [n_hyp, n_ref, n_match]
    s = stats_arr.reshape(*stats_arr.shape[:-1], 6, 3)
    n_hyp = s[..., 0].astype(np.float64)
    n_ref = s[..., 1].astype(np.float64)
    n_match = s[..., 2].astype(np.float64)
    active = (n_hyp > 0) & (n_ref > 0)
    eff_order = active.sum(axis=-1)
    prec = np.where(active, n_match / np.maximum(1.0, n_hyp), 0.0).sum(axis=-1)
    rec = np.where(active, n_match / np.maximum(1.0, n_ref), 0.0).sum(axis=-1)
    avg_p = np.where(eff_order > 0, prec / np.maximum(1, eff_order), 0.0)
    avg_r = np.where(eff_order > 0, rec / np.maximum(1, eff_order), 0.0)
    b2 = beta * beta
    denom = b2 * avg_p + avg_r
    return np.where(denom > 0, 100.0 * (1.0 + b2) * avg_p * avg_r / np.maximum(1e-18, denom), 0.0)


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
    dataset_name: str | None = None,
    teds_jobs: int = 1,
    with_teds: bool = True,
    n_errors: int = 0,
    n_refusals: int = 0,
    include_tashkeel: bool = False,
    with_tails: bool = False,
) -> dict[str, Any]:
    """Score one dataset using vendored official KITAB/Misraj recipes plus NFC & symmetric diagnostics.

    ``with_tails`` adds the ``tails`` block (diagnostic only, never used for row winners): output-cap and
    blank-output counts, the upstream ``nuqta_score`` clip sensitivity (``hyp[: 2*len(ref)+20]``), and
    answered-only metrics that drop error/refusal rows.
    """
    if dataset_name == "al_ghayah_50" and include_tashkeel:
        raise ValueError("tashkeel/exact-letter metrics are forbidden on al_ghayah_50 (digital Shamela ref)")

    official_rows = [{"id": r["id"], "ref": r["ref"], "hyp": r["hyp"]} for r in rows]
    if recipe == "kitab":
        official = nuqta_score.score_kitab(official_rows)
    elif recipe == "misraj":
        official = nuqta_score.score_misraj(official_rows, teds_jobs=teds_jobs, with_teds=with_teds)
    else:
        raise ValueError(f"unsupported recipe {recipe!r}")

    refs_raw = [r["ref"] for r in rows]
    hyps_raw = [r["hyp"] for r in rows]
    n_partial_errors = sum(1 for r in rows if r.get("partial_with_error"))

    out: dict[str, Any] = {
        "recipe": recipe,
        "samples": len(rows),
        "errors": n_errors,
        "refusals": n_refusals,
        "partial_errors": n_partial_errors,
        "error_rate": n_errors / max(1, len(rows)),
        "refusal_rate": n_refusals / max(1, len(rows)),
        "runaways": official["runaways"],
        "runaway_rate": official["runaways"] / max(1, len(rows)),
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
        "_ids": official["_ids"],
        "_is_error": [bool(r.get("is_error")) for r in rows],
        "_refs_norm_cluster": [" ".join(r.split()) for r in refs_raw],
        "_eds": official["_eds"],
        "_ref_lens": official["_ref_lens"],
    }

    if recipe == "kitab":
        base_stats = _cer_stats([(base_text(r), base_text(h)) for r, h in zip(refs_raw, hyps_raw)])
        out["legacy_base_cer"] = base_stats["cer"]
        out["_base_eds"] = base_stats["_eds"]
        out["_base_ref_lens"] = base_stats["_ref_lens"]
        # Al-Ghayah-50 uses a digital Shamela reference (~9.5 harakat/100 letters): emit Base & KITAB CER ONLY!
        if dataset_name != "al_ghayah_50":
            strict_stats = _cer_stats(
                [(normalize_strict_nfc(r), normalize_strict_nfc(h)) for r, h in zip(refs_raw, hyps_raw)]
            )
            exact_stats = _cer_stats(
                [(normalize_exact_letter(r), normalize_exact_letter(h)) for r, h in zip(refs_raw, hyps_raw)]
            )
            out["strict_nfc_cer"] = strict_stats["cer"]
            out["exact_letter_cer"] = exact_stats["cer"]
            out["_exact_eds"] = exact_stats["_eds"]
            out["_exact_ref_lens"] = exact_stats["_ref_lens"]
    else:
        # Track 2 (misraj): compute Baseer standardized chrF per-page stats for exact MARS bootstrap!
        std_refs, std_hyps = [], []
        for r, h in zip(refs_raw, hyps_raw):
            rt, _ = nuqta_score.baseer_standardize(r)
            ht, _ = nuqta_score.baseer_standardize(h)
            std_refs.append(kitab_official.preprocess_arabic_text(rt).strip())
            std_hyps.append(kitab_official.preprocess_arabic_text(ht).strip())
        out["_chrf_stats"] = _chrf_per_page_stats(std_refs, std_hyps)
        out["gt_tables"] = official["gt_tables"]
        out["pred_tables"] = official["pred_tables"]
        if with_teds:
            out["teds"] = official["teds"]
            out["teds_pages"] = official["teds_pages"]
            out["mars"] = official["mars"]
            out["mars_chrf3"] = official["mars_chrf3"]
            out["_teds"] = official["_teds"]

        # Symmetric plain-text common metrics (headline = exact_letter_cer; kitab_cer kept as diagnostic)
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
            "token_multiset_f1": token_multiset_f1(plain_refs_exact, plain_hyps_exact),
            "token_multiset_f1_kitab": token_multiset_f1(plain_refs_kitab, plain_hyps_kitab),
        }
        out["_plain_exact_eds"] = plain_exact["_eds"]
        out["_plain_exact_ref_lens"] = plain_exact["_ref_lens"]
        out["_plain_kitab_eds"] = plain_kitab["_eds"]
        out["_plain_kitab_ref_lens"] = plain_kitab["_ref_lens"]

    if include_tashkeel:
        out["tashkeel_and_confusions"] = tashkeel_and_confusion_metrics(refs_raw, hyps_raw)

    if with_tails:
        out["tails"] = _tail_diagnostics(
            rows, official, recipe=recipe, teds_jobs=teds_jobs, with_teds=with_teds, n_errors=n_errors
        )

    return out


def _official_summary(res: dict[str, Any], recipe: str) -> dict[str, Any]:
    keep = ["samples", "cer", "cer_page_median", "chrf", "runaways"]
    if recipe == "misraj":
        keep += ["teds", "mars"]
    return {k: res[k] for k in keep if k in res}


def _tail_diagnostics(
    rows: list[dict[str, Any]],
    official: dict[str, Any],
    *,
    recipe: str,
    teds_jobs: int,
    with_teds: bool,
    n_errors: int,
) -> dict[str, Any]:
    """Diagnostics for long-tail behaviour: caps, blanks, clipped runaways, answered-only scores."""
    scorer = nuqta_score.score_kitab if recipe == "kitab" else nuqta_score.score_misraj
    kw: dict[str, Any] = {} if recipe == "kitab" else {"teds_jobs": teds_jobs, "with_teds": with_teds}
    official_rows = [{"id": r["id"], "ref": r["ref"], "hyp": r["hyp"]} for r in rows]
    tails: dict[str, Any] = {
        "hit_max_tokens": sum(1 for r in rows if r.get("hit_max_tokens")),
        "empty_non_error": sum(1 for r in rows if not r.get("is_error") and not str(r.get("hyp") or "").strip()),
    }
    # Upstream clip rule only changes rows that meet the runaway rule; reuse the official result otherwise.
    if official["runaways"]:
        tails["clipped_2x"] = _official_summary(scorer(official_rows, clip=True, **kw), recipe)
    else:
        tails["clipped_2x"] = _official_summary(official, recipe)
    if n_errors:
        ok_rows = [o for o, r in zip(official_rows, rows) if not r.get("is_error")]
        tails["answered_only"] = _official_summary(scorer(ok_rows, **kw), recipe) if ok_rows else {"samples": 0}
    return tails


# --------------------------------------------------------------------------- KITAB macro summaries
def summarize_kitab_groups(per_dataset: dict[str, dict[str, Any]], lock: dict[str, Any]) -> dict[str, Any]:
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
            expected_items = sum(lock["datasets"][m]["row_count"] for m in present)
            actual_items = sum(per_dataset[m]["samples"] for m in present)
            summary[group_name] = {
                "subsets": len(present),
                "items": actual_items,
                "expected_items": expected_items,
                "complete": actual_items == expected_items,
                "cer_official_2dp": statistics.fmean(round(c, 2) for c in cers),
                "cer_unrounded": statistics.fmean(cers),
                "wer_official_2dp": statistics.fmean(round(w, 2) for w in wers),
                "wer_unrounded": statistics.fmean(wers),
                "chrf_official_2dp": statistics.fmean(round(ch, 2) for ch in chrfs),
                "chrf_unrounded": statistics.fmean(chrfs),
            }
    return summary


# --------------------------------------------------------------------------- Paired cluster & stratified bootstrap CIs
def _percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    xs = np.sort(np.asarray(samples, dtype=np.float64))
    n = len(xs)
    lo = float(xs[int(0.025 * n)])
    hi = float(xs[min(n - 1, int(0.975 * n) - 1)])
    return lo, hi


def _two_sided_boot_p(diffs: np.ndarray) -> float:
    n = len(diffs)
    le0 = int(np.sum(diffs <= 0.0))
    ge0 = int(np.sum(diffs >= 0.0))
    return float(min(1.0, (1.0 + 2.0 * min(le0, ge0)) / (n + 1.0)))


def _build_clusters(
    ids: list[str],
    default_cluster_keys: list[str],
    cluster_map: dict[str, str] | None = None,
) -> list[list[int]]:
    """Group item indices into independent resampling clusters via union-find.

    Merges items that share EITHER a mapped book/work cluster key OR an identical normalized
    reference text, so partial book maps never split duplicate-reference clusters.
    """
    n = len(ids)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_ref: dict[str, int] = {}
    seen_map: dict[str, int] = {}
    for idx, (sid, fallback_key) in enumerate(zip(ids, default_cluster_keys)):
        if fallback_key in seen_ref:
            union(idx, seen_ref[fallback_key])
        else:
            seen_ref[fallback_key] = idx
        if cluster_map and sid in cluster_map:
            mkey = cluster_map[sid]
            if mkey in seen_map:
                union(idx, seen_map[mkey])
            else:
                seen_map[mkey] = idx

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    ordered_roots = sorted(groups.keys(), key=lambda r: min(ids[i] for i in groups[r]))
    return [groups[r] for r in ordered_roots]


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


def _finalize_diff_result(
    *,
    metric: str,
    pt_a: float,
    pt_b: float,
    diffs: np.ndarray,
    higher_is_better: bool,
    n_items: int,
    n_clusters: int,
    n_replicates: int,
    seed: int,
    min_clusters: int = MIN_CLUSTERS_FOR_CI,
) -> dict[str, Any]:
    lo, hi = _percentile_ci(diffs)
    p_val = _two_sided_boot_p(diffs)
    reliable = n_clusters >= min_clusters
    if not reliable:
        sig = False
        winner = "underpowered"
    else:
        sig = lo > 0.0 or hi < 0.0
        if not sig:
            winner = "tie"
        elif higher_is_better:
            winner = "A" if lo > 0.0 else "B"
        else:
            winner = "A" if hi < 0.0 else "B"
    return {
        "metric": metric,
        "higher_is_better": higher_is_better,
        "point_a": pt_a,
        "point_b": pt_b,
        "diff_a_minus_b": pt_a - pt_b,
        "ci95": [lo, hi],
        "p_value": p_val,
        "ci_reliable": reliable,
        "significant": sig,
        "winner": winner,
        "n_items": n_items,
        "n_clusters": n_clusters,
        "min_clusters_required": min_clusters,
        "n_replicates": n_replicates,
        "seed": seed,
    }


def paired_bootstrap_cer_diff(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    eds_key: str = "_eds",
    ref_len_key: str = "_ref_lens",
    metric_name: str = "cer",
    cluster_map: dict[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
    min_clusters: int = MIN_CLUSTERS_FOR_CI,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for ``Δ CER = CER(A) - CER(B)`` (negative favors A)."""
    ids_a, ids_b = score_a["_ids"], score_b["_ids"]
    if set(ids_a) != set(ids_b):
        raise ValueError("paired bootstrap requires identical ID sets for model A and model B")
    idx_a = {sid: i for i, sid in enumerate(ids_a)}
    idx_b = {sid: i for i, sid in enumerate(ids_b)}
    ids = sorted(ids_a)
    eds_a = [score_a[eds_key][idx_a[sid]] for sid in ids]
    eds_b = [score_b[eds_key][idx_b[sid]] for sid in ids]
    ref_lens = [score_a[ref_len_key][idx_a[sid]] for sid in ids]
    if ref_lens != [score_b[ref_len_key][idx_b[sid]] for sid in ids]:
        raise ValueError("paired bootstrap reference lengths differ between model A and model B")
    c_keys = [score_a["_refs_norm_cluster"][idx_a[sid]] for sid in ids]

    clusters = _build_clusters(ids, c_keys, cluster_map)
    c_ea = [sum(eds_a[i] for i in cl) for cl in clusters]
    c_eb = [sum(eds_b[i] for i in cl) for cl in clusters]
    c_rl = [sum(ref_lens[i] for i in cl) for cl in clusters]
    tot_rl = max(1, sum(c_rl))
    pt_a, pt_b = sum(c_ea) / tot_rl, sum(c_eb) / tot_rl

    rng = np.random.default_rng(seed)
    diffs = _bootstrap_ratio_diffs(c_ea, c_eb, c_rl, n_replicates=n_replicates, rng=rng)
    return _finalize_diff_result(
        metric=metric_name,
        pt_a=pt_a,
        pt_b=pt_b,
        diffs=diffs,
        higher_is_better=False,
        n_items=len(ids),
        n_clusters=len(clusters),
        n_replicates=n_replicates,
        seed=seed,
        min_clusters=min_clusters,
    )


def paired_bootstrap_teds_diff(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    cluster_map: dict[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
    min_clusters: int = MIN_CLUSTERS_FOR_CI,
) -> dict[str, Any]:
    """Paired cluster bootstrap CI for ``Δ TEDS = TEDS(A) - TEDS(B)`` on table pages (positive favors A)."""
    idx_a = {sid: i for i, sid in enumerate(score_a["_ids"])}
    idx_b = {sid: i for i, sid in enumerate(score_b["_ids"])}
    if set(idx_a) != set(idx_b):
        raise ValueError("paired TEDS bootstrap requires identical ID sets")
    ids = sorted(idx_a)
    table_ids, ta, tb, c_keys = [], [], [], []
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
        return {
            "metric": "teds",
            "n_items": 0,
            "n_clusters": 0,
            "ci_reliable": False,
            "significant": False,
            "winner": "underpowered",
        }

    clusters = _build_clusters(table_ids, c_keys, cluster_map)
    diff_arr = np.asarray([sum(ta[i] - tb[i] for i in cl) for cl in clusters], dtype=np.float64)
    n_arr = np.asarray([len(cl) for cl in clusters], dtype=np.int64)
    k = len(clusters)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_replicates, dtype=np.float64)
    pos = 0
    while pos < n_replicates:
        bs = min(2000, n_replicates - pos)
        idx = rng.integers(0, k, size=(bs, k))
        diffs[pos : pos + bs] = diff_arr[idx].sum(axis=1) / np.maximum(1, n_arr[idx].sum(axis=1))
        pos += bs

    return _finalize_diff_result(
        metric="teds",
        pt_a=sum(ta) / len(ta),
        pt_b=sum(tb) / len(tb),
        diffs=diffs,
        higher_is_better=True,
        n_items=len(table_ids),
        n_clusters=k,
        n_replicates=n_replicates,
        seed=seed,
        min_clusters=min_clusters,
    )


def paired_bootstrap_chrf_and_mars_diff(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    cluster_map: dict[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
    min_clusters: int = MIN_CLUSTERS_FOR_CI,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Exact paired cluster bootstrap CIs for Track 2 ``chrF2`` and ``MARS = (chrF2 + TEDS) / 2``."""
    idx_a = {sid: i for i, sid in enumerate(score_a["_ids"])}
    idx_b = {sid: i for i, sid in enumerate(score_b["_ids"])}
    if set(idx_a) != set(idx_b):
        raise ValueError("paired chrF/MARS bootstrap requires identical ID sets")
    ids = sorted(idx_a)
    c_keys = [score_a["_refs_norm_cluster"][idx_a[sid]] for sid in ids]
    clusters = _build_clusters(ids, c_keys, cluster_map)
    k = len(clusters)

    sa_pages = score_a["_chrf_stats"]
    sb_pages = score_b["_chrf_stats"]
    c_sa = np.asarray([sa_pages[[idx_a[ids[i]] for i in cl]].sum(axis=0) for cl in clusters], dtype=np.int64)
    c_sb = np.asarray([sb_pages[[idx_b[ids[i]] for i in cl]].sum(axis=0) for cl in clusters], dtype=np.int64)

    pt_chrf_a = float(_chrf_from_summed_stats(c_sa.sum(axis=0)))
    pt_chrf_b = float(_chrf_from_summed_stats(c_sb.sum(axis=0)))

    has_teds = "_teds" in score_a and "_teds" in score_b and any(v is not None for v in score_a["_teds"])
    c_ta_sum = np.zeros(k, dtype=np.float64)
    c_tb_sum = np.zeros(k, dtype=np.float64)
    c_tn = np.zeros(k, dtype=np.int64)
    if has_teds:
        for ci, cl in enumerate(clusters):
            for i in cl:
                sid = ids[i]
                va = score_a["_teds"][idx_a[sid]]
                vb = score_b["_teds"][idx_b[sid]]
                if (va is None) != (vb is None):
                    raise ValueError(f"table-page presence mismatch on id {sid!r}")
                if va is not None:
                    c_ta_sum[ci] += 100.0 * va
                    c_tb_sum[ci] += 100.0 * vb
                    c_tn[ci] += 1

    rng = np.random.default_rng(seed)
    chrf_diffs = np.empty(n_replicates, dtype=np.float64)
    mars_diffs = np.empty(n_replicates, dtype=np.float64) if has_teds else None
    pos = 0
    while pos < n_replicates:
        bs = min(2000, n_replicates - pos)
        idx = rng.integers(0, k, size=(bs, k))
        ca = _chrf_from_summed_stats(c_sa[idx].sum(axis=1))
        cb = _chrf_from_summed_stats(c_sb[idx].sum(axis=1))
        chrf_diffs[pos : pos + bs] = ca - cb
        if mars_diffs is not None:
            tn = c_tn[idx].sum(axis=1)
            teds_a = np.where(tn > 0, c_ta_sum[idx].sum(axis=1) / np.maximum(1, tn), 0.0)
            teds_b = np.where(tn > 0, c_tb_sum[idx].sum(axis=1) / np.maximum(1, tn), 0.0)
            mars_diffs[pos : pos + bs] = 0.5 * ((ca + teds_a) - (cb + teds_b))
        pos += bs

    chrf_res = _finalize_diff_result(
        metric="chrf",
        pt_a=pt_chrf_a,
        pt_b=pt_chrf_b,
        diffs=chrf_diffs,
        higher_is_better=True,
        n_items=len(ids),
        n_clusters=k,
        n_replicates=n_replicates,
        seed=seed,
        min_clusters=min_clusters,
    )
    mars_res = None
    if mars_diffs is not None:
        tot_tn = int(c_tn.sum())
        pt_teds_a = float(c_ta_sum.sum() / max(1, tot_tn))
        pt_teds_b = float(c_tb_sum.sum() / max(1, tot_tn))
        mars_res = _finalize_diff_result(
            metric="mars",
            pt_a=0.5 * (pt_chrf_a + pt_teds_a),
            pt_b=0.5 * (pt_chrf_b + pt_teds_b),
            diffs=mars_diffs,
            higher_is_better=True,
            n_items=len(ids),
            n_clusters=min(k, int(np.sum(c_tn > 0))),
            n_replicates=n_replicates,
            seed=seed,
            min_clusters=min_clusters,
        )
    return chrf_res, mars_res


def paired_bootstrap_kitab_macro_diff(
    scores_a: dict[str, dict[str, Any]],
    scores_b: dict[str, dict[str, Any]],
    subset_names: list[str],
    *,
    cluster_maps: dict[str, dict[str, str]] | None = None,
    n_replicates: int = 10_000,
    seed: int = 0,
    min_clusters: int = MIN_CLUSTERS_FOR_CI,
) -> dict[str, Any]:
    """Stratified paired cluster bootstrap CI for ``Δ macro CER = macro_CER(A) - macro_CER(B)``."""
    sub_data = []
    tot_items = 0
    tot_clusters = 0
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
        cmap = cluster_maps.get(name) if cluster_maps else None
        clusters = _build_clusters(ids, c_keys, cmap)
        c_ea = [sum(eds_a[i] for i in cl) for cl in clusters]
        c_eb = [sum(eds_b[i] for i in cl) for cl in clusters]
        c_rl = [sum(rls[i] for i in cl) for cl in clusters]
        sub_data.append((c_ea, c_eb, c_rl))
        tot_items += len(ids)
        tot_clusters += len(clusters)

    pt_a = statistics.fmean(sum(ea) / max(1, sum(rl)) for ea, _, rl in sub_data)
    pt_b = statistics.fmean(sum(eb) / max(1, sum(rl)) for _, eb, rl in sub_data)

    rng = np.random.default_rng(seed)
    acc = np.zeros(n_replicates, dtype=np.float64)
    for c_ea, c_eb, c_rl in sub_data:
        acc += _bootstrap_ratio_diffs(c_ea, c_eb, c_rl, n_replicates=n_replicates, rng=rng)
    diffs = acc / len(sub_data)

    res = _finalize_diff_result(
        metric="kitab_macro_cer_unrounded",
        pt_a=pt_a,
        pt_b=pt_b,
        diffs=diffs,
        higher_is_better=False,
        n_items=tot_items,
        n_clusters=tot_clusters,
        n_replicates=n_replicates,
        seed=seed,
        min_clusters=min_clusters,
    )
    res["subsets"] = sorted(subset_names)
    return res


def apply_holm_bonferroni(candidates: list[dict[str, Any]], alpha: float = 0.05) -> None:
    """In-place Holm-Bonferroni step-down correction across the full pre-specified powered hypothesis family.

    ``m`` counts EVERY adequately powered (``ci_reliable == True``) row decision BEFORE examining
    p-values or unadjusted significance, preventing data-dependent under-counting.
    """
    powered = [c for c in candidates if c.get("ci_reliable")]
    m = len(powered)
    for c in candidates:
        c["p_holm"] = None
        c["bold_winner"] = None
        c["holm_family_size"] = m
    if m == 0:
        return

    def _eff_p(c: dict[str, Any]) -> float:
        return float(c["max_p_value"]) if c.get("all_beat_unadjusted") else 1.0

    powered.sort(key=_eff_p)
    running_max = 0.0
    rejected = True
    for rank, c in enumerate(powered):
        eff_p = _eff_p(c)
        adj = min(1.0, eff_p * (m - rank))
        running_max = max(running_max, adj)
        c["p_holm"] = running_max
        if rejected and running_max < alpha and c.get("all_beat_unadjusted"):
            c["bold_winner"] = c["best"]
        else:
            rejected = False
            c["bold_winner"] = None


# --------------------------------------------------------------------------- directory scoring & sensitivity slices
def _pinned_archival_sha256_by_name(
    competitors_lock_path: Path = DEFAULT_COMPETITORS_LOCK_PATH,
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Return ``(by_upstream_filename, by_competitor_key)`` pinned archival SHA-256s from ``competitors.lock.json``."""
    if not competitors_lock_path.is_file():
        return {}, {}
    data = json.loads(competitors_lock_path.read_text(encoding="utf-8"))
    by_name: dict[str, str] = {}
    by_comp: dict[str, set[str]] = {}
    for ckey, comp in data.get("competitors", {}).items():
        arch = comp.get("misraj_archival_reuse") or {}
        digs = arch.get("file_sha256") or {}
        if digs:
            by_comp[ckey] = {str(d).lower() for d in digs.values()}
            for fname, digest in digs.items():
                by_name[fname] = str(digest).lower()
    return by_name, by_comp


def _verify_archival_file_digest(
    jsonl_path: Path,
    raw_cfg: dict[str, Any],
    *,
    pinned_by_name: dict[str, str],
    pinned_by_comp: dict[str, set[str]],
) -> None:
    """Verify an archival JSONL matches BOTH ``run_config.json`` AND a pinned digest in ``competitors.lock.json``."""
    cfg_ctx = f"{jsonl_path.parent}/run_config.json"
    src_map = raw_cfg.get("source_files_sha256")
    if not isinstance(src_map, dict) or not src_map:
        raise ValueError(f"{cfg_ctx}: verified_archival run must provide non-empty 'source_files_sha256'")
    entry = src_map.get(jsonl_path.name)
    if entry is None:
        raise ValueError(f"{cfg_ctx}: 'source_files_sha256' missing entry for {jsonl_path.name!r}")

    upstream_candidates: list[str] = []
    if isinstance(entry, dict):
        declared_sha = _norm_sha256(
            entry.get("sha256"), field=f"source_files_sha256[{jsonl_path.name}]", context=cfg_ctx
        )
        if entry.get("upstream_file"):
            upstream_candidates.append(str(entry["upstream_file"]))
    else:
        declared_sha = _norm_sha256(entry, field=f"source_files_sha256[{jsonl_path.name}]", context=cfg_ctx)
    if (raw_cfg.get("upstream_source_files") or {}).get(jsonl_path.name):
        upstream_candidates.append(str(raw_cfg["upstream_source_files"][jsonl_path.name]))
    if raw_cfg.get("upstream_file"):
        upstream_candidates.append(str(raw_cfg["upstream_file"]))

    actual_sha = sha256_file(jsonl_path).lower()
    if actual_sha != declared_sha:
        raise ValueError(f"{jsonl_path}: archival SHA-256 mismatch (actual {actual_sha} != run_config {declared_sha})")

    # Require competitor_key to be a recognized archival competitor in competitors.lock.json!
    comp_key = raw_cfg.get("competitor_key")
    if not comp_key or comp_key not in pinned_by_comp:
        raise ValueError(
            f"{cfg_ctx}: verified_archival run requires a pinned 'competitor_key' from competitors.lock.json "
            f"(got {comp_key!r}; pinned archival competitors: {sorted(pinned_by_comp)})"
        )
    if actual_sha not in pinned_by_comp[comp_key]:
        raise ValueError(
            f"{jsonl_path}: archival SHA-256 {actual_sha} does not match any pinned archival digest "
            f"for competitor {comp_key!r} in competitors.lock.json"
        )

    # Require at least one explicit upstream_file declaration so variants (as-given vs recommended) cannot swap!
    if not upstream_candidates:
        raise ValueError(
            f"{cfg_ctx}: verified_archival run must declare 'upstream_file' (per-file, in 'upstream_source_files', "
            f"or top-level) for {jsonl_path.name!r} to bind its exact pinned archival variant"
        )
    # Enforce EVERY declared upstream_file binding (per-file, upstream_source_files, or top-level)!
    for upstream_name in upstream_candidates:
        if upstream_name not in pinned_by_name:
            raise ValueError(
                f"{jsonl_path}: archival upstream_file {upstream_name!r} is not pinned in competitors.lock.json"
            )
        if actual_sha != pinned_by_name[upstream_name]:
            raise ValueError(
                f"{jsonl_path}: archival SHA-256 {actual_sha} mismatches pinned competitors.lock.json "
                f"digest {pinned_by_name[upstream_name]} for {upstream_name!r}"
            )
        if pinned_by_name[upstream_name] not in pinned_by_comp[comp_key]:
            raise ValueError(
                f"{jsonl_path}: upstream_file {upstream_name!r} does not belong to competitor {comp_key!r}"
            )


def _read_model_provenance(pred_dir: Path, lock_sha: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    prov, cfg = _read_run_config_provenance(pred_dir, lock_sha)
    # Diagnostic runs made through tools/diag_wrap.py keep the runner's own run_config.json, which does not know
    # the wrapper changed a setting; the wrapper's diag_meta.json sidecar records that instead.
    diag_meta_path = pred_dir / "diag_meta.json"
    if diag_meta_path.is_file():
        meta = json.loads(diag_meta_path.read_text(encoding="utf-8"))
        prov["diagnostic_override"] = True
        prov["diag_meta_kind"] = meta.get("kind") if isinstance(meta, dict) else None
    return prov, cfg


def _read_run_config_provenance(pred_dir: Path, lock_sha: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    cfg_path = pred_dir / "run_config.json"
    if not cfg_path.is_file():
        return (
            {
                "has_run_config": False,
                "provenance_kind": "untracked",
                "status": "external_or_untracked",
                "diagnostic_override": False,
            },
            None,
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    prov = {
        "has_run_config": True,
        "provenance_kind": cfg.get("provenance_kind", "missing"),
        "status": cfg.get("status", "unknown"),
        "diagnostic_override": bool(cfg.get("diagnostic_override", False)),
        "force_mode": cfg.get("force_mode"),
        "variant": cfg.get("variant"),
        "custom_reader": bool(cfg.get("custom_reader", False)),
        "router": cfg.get("router"),
        "reader_sha256": cfg.get("reader_sha256"),
        "waraqa_version": cfg.get("waraqa_version"),
        "git_sha": cfg.get("git_sha"),
        "git_dirty": cfg.get("git_dirty"),
        "onnxruntime_version": cfg.get("onnxruntime_version"),
        "python_version": cfg.get("python_version"),
        "total_model_bytes": cfg.get("total_model_bytes"),
        "model_load_rss_mb": cfg.get("model_load_rss_mb"),
        "lock_sha256": cfg.get("lock_sha256"),
        "lock_matches": (
            str(cfg.get("lock_sha256")).strip().lower() == str(lock_sha).strip().lower()
            if (cfg.get("lock_sha256") and lock_sha)
            else None
        ),
        "cpu_model": cfg.get("cpu_model"),
        "threads": cfg.get("threads"),
        "source_files_sha256": cfg.get("source_files_sha256"),
        "archival_hashes_verified": None,
    }
    return prov, cfg


def check_declared_inventory(pred_dir: Path, run_config: dict[str, Any] | None, lock: dict[str, Any]) -> None:
    """Require the locked ``<dataset>.jsonl`` files in ``pred_dir`` to be exactly the datasets the run declared.

    Runs declare their datasets as ``requested_datasets`` (competitor runners) or as the keys of
    ``per_dataset_stats`` (Waraqa). Runs that declare neither are not checked.
    """
    if not run_config:
        return
    declared = run_config.get("requested_datasets") or sorted(run_config.get("per_dataset_stats") or {})
    if not declared:
        return
    declared_set = {name for name in declared if name in lock["datasets"]}
    present = {p.stem for p in pred_dir.glob("*.jsonl") if p.stem in lock["datasets"]}
    missing, extra = sorted(declared_set - present), sorted(present - declared_set)
    if missing or extra:
        raise ValueError(
            f"{pred_dir}: prediction files do not match the datasets run_config.json declares "
            f"(missing={missing}, undeclared={extra})"
        )


def score_model_dir(
    pred_dir: Path,
    *,
    lock: dict[str, Any],
    lock_sha: str | None = None,
    dev_ids_map: dict[str, set[str]] | None = None,
    contamination_map: dict[str, dict[str, set[str]]] | None = None,
    data_dir: Path | None = None,
    hyp_field: str = "hyp",
    teds_jobs: int = 1,
    with_teds: bool = True,
    strict: bool = True,
    tashkeel_sets: set[str] | None = None,
) -> dict[str, Any]:
    """Score every locked ``<dataset>.jsonl`` inside ``pred_dir`` plus explicit sensitivity slices."""
    if hyp_field in FORBIDDEN_HYP_FIELDS:
        raise ValueError(
            f"forbidden --hyp-field {hyp_field!r}: cannot score reference or metadata fields as predictions"
        )
    tash_set = tashkeel_sets or set()
    if "al_ghayah_50" in tash_set:
        raise ValueError("tashkeel/exact-letter metrics are forbidden on al_ghayah_50 (digital Shamela ref)")

    provenance, raw_cfg = _read_model_provenance(pred_dir, lock_sha)
    if strict:
        check_declared_inventory(pred_dir, raw_cfg, lock)
    is_archival = bool(raw_cfg and raw_cfg.get("provenance_kind") == "verified_archival")
    pinned_by_name, pinned_by_comp = _pinned_archival_sha256_by_name() if is_archival else ({}, {})
    archival_verified_count = 0
    observed_reader_shas: set[str] = set()
    per_dataset: dict[str, dict[str, Any]] = {}
    sensitivity: dict[str, dict[str, Any]] = {}

    for jsonl_path in sorted(pred_dir.glob("*.jsonl")):
        ds_name = jsonl_path.stem
        if ds_name not in lock["datasets"]:
            continue
        if is_archival and raw_cfg is not None:
            _verify_archival_file_digest(
                jsonl_path,
                raw_cfg,
                pinned_by_name=pinned_by_name,
                pinned_by_comp=pinned_by_comp,
            )
            archival_verified_count += 1
        for raw_rec in iter_jsonl_strict(jsonl_path):
            r_val = str(raw_rec.get("model_reader_sha256") or "").strip().lower()
            if r_val:
                observed_reader_shas.add(r_val)
        spec = lock["datasets"][ds_name]
        rows, n_errors, n_refusals = load_prediction_rows(
            jsonl_path,
            dataset_name=ds_name,
            lock=lock,
            data_dir=data_dir,
            hyp_field=hyp_field,
            strict=strict,
            run_config=raw_cfg,
        )
        per_dataset[ds_name] = score_dataset_rows(
            rows,
            recipe=spec["recipe"],
            dataset_name=ds_name,
            teds_jobs=teds_jobs,
            with_teds=with_teds,
            n_errors=n_errors,
            n_refusals=n_refusals,
            include_tashkeel=ds_name in tash_set,
            with_tails=True,
        )
        per_dataset[ds_name]["expected_samples"] = spec["row_count"]
        per_dataset[ds_name]["complete"] = len(rows) == spec["row_count"]

        ds_sens: dict[str, Any] = {}
        if dev_ids_map and ds_name in dev_ids_map:
            dev_set = dev_ids_map[ds_name]
            unseen_rows = [r for r in rows if r["id"] not in dev_set]
            if len(unseen_rows) == 0:
                ds_sens["never_seen"] = {
                    "samples": 0,
                    "note": f"0 unseen items (all {len(rows)} items previously evaluated or cluster/book-exposed)",
                }
            elif len(unseen_rows) < len(rows):
                u_err = sum(1 for r in unseen_rows if r["is_error"])
                u_ref = sum(1 for r in unseen_rows if r["is_refusal"])
                ds_sens["never_seen"] = sanitize_json(
                    score_dataset_rows(
                        unseen_rows,
                        recipe=spec["recipe"],
                        dataset_name=ds_name,
                        teds_jobs=teds_jobs,
                        with_teds=with_teds,
                        n_errors=u_err,
                        n_refusals=u_ref,
                    )
                )
        if contamination_map and ds_name in contamination_map:
            for slice_label, flagged_ids in contamination_map[ds_name].items():
                clean_rows = [r for r in rows if r["id"] not in flagged_ids]
                if len(clean_rows) == 0:
                    ds_sens[slice_label] = {
                        "samples": 0,
                        "note": f"0 items remaining after excluding {len(flagged_ids)}",
                    }
                elif len(clean_rows) < len(rows):
                    c_err = sum(1 for r in clean_rows if r["is_error"])
                    c_ref = sum(1 for r in clean_rows if r["is_refusal"])
                    ds_sens[slice_label] = sanitize_json(
                        score_dataset_rows(
                            clean_rows,
                            recipe=spec["recipe"],
                            dataset_name=ds_name,
                            teds_jobs=teds_jobs,
                            with_teds=with_teds,
                            n_errors=c_err,
                            n_refusals=c_ref,
                        )
                    )
        if ds_sens:
            sensitivity[ds_name] = ds_sens

    if observed_reader_shas:
        provenance["observed_reader_sha256s"] = sorted(observed_reader_shas)
    if is_archival:
        provenance["archival_hashes_verified"] = bool(per_dataset) and archival_verified_count == len(per_dataset)
    all_complete = bool(per_dataset) and all(v["complete"] for v in per_dataset.values())
    return {
        "pred_dir": str(pred_dir),
        "hyp_field": hyp_field,
        "diagnostic_hyp_field": hyp_field != "hyp",
        "all_complete": all_complete,
        "provenance": provenance,
        "datasets": per_dataset,
        "kitab_summary": summarize_kitab_groups(per_dataset, lock),
        "sensitivity": sensitivity,
    }


def _matched_ok_comparison(score_a: dict[str, Any], score_b: dict[str, Any]) -> dict[str, Any] | None:
    """Compute matched successful-only CER when either model has errors/refusals."""
    if score_a["errors"] == 0 and score_b["errors"] == 0:
        return None
    idx_a = {sid: i for i, sid in enumerate(score_a["_ids"])}
    idx_b = {sid: i for i, sid in enumerate(score_b["_ids"])}
    shared = sorted(set(idx_a) & set(idx_b))
    ea = eb = rl = matched = 0
    for sid in shared:
        ia, ib = idx_a[sid], idx_b[sid]
        if score_a["_is_error"][ia] or score_b["_is_error"][ib]:
            continue
        matched += 1
        ea += score_a["_eds"][ia]
        eb += score_b["_eds"][ib]
        rl += score_a["_ref_lens"][ia]
    return {
        "matched_ok_items": matched,
        "total_shared_items": len(shared),
        "errors_a": score_a["errors"],
        "errors_b": score_b["errors"],
        "refusals_a": score_a.get("refusals", 0),
        "refusals_b": score_b.get("refusals", 0),
        "partial_errors_a": score_a.get("partial_errors", 0),
        "partial_errors_b": score_b.get("partial_errors", 0),
        "cer_a": ea / max(1, rl) if matched else None,
        "cer_b": eb / max(1, rl) if matched else None,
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
        w_active = set(info.get("waraqa_active_flagged_ids", info.get("waraqa_flagged_ids", [])))
        w_same_book = set(info.get("waraqa_same_book_training_ids", []))
        w_all = set(info.get("waraqa_flagged_ids", [])) | w_same_book
        w_short = set(info.get("waraqa_active_short_substring_ids", [])) | set(
            info.get("waraqa_pool_short_substring_ids", [])
        )
        n_ids = set(info.get("nuqta_flagged_ids", []))
        q_ids = set(info.get("qari_flagged_ids", []))
        slices: dict[str, set[str]] = {}
        if w_active:
            slices["unflagged_waraqa_active"] = w_active
        if w_same_book:
            slices["unflagged_excl_waraqa_same_book"] = w_active | w_same_book
        if n_ids:
            slices["unflagged_nuqta_text"] = n_ids
        if q_ids:
            slices["unflagged_qari_text"] = q_ids
        if w_all or n_ids or q_ids:
            slices["unflagged_by_available_screens"] = w_all | n_ids | q_ids
        if w_short:
            slices["unflagged_incl_short_substrings"] = w_all | n_ids | q_ids | w_short
        if slices:
            out[ds] = slices
    return out


def _parse_dir_spec(spec: str, default_hyp_field: str) -> tuple[Path, str]:
    """Parse ``PATH`` or ``PATH:HYP_FIELD`` (for per-model serialization selection)."""
    p = Path(spec)
    if p.exists():
        return p, default_hyp_field
    if ":" in spec:
        left, field = spec.rsplit(":", 1)
        lp = Path(left)
        if lp.exists():
            return lp, field
    return p, default_hyp_field


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "dirs",
        nargs="+",
        help="one or more model prediction directories (optionally PATH:HYP_FIELD for per-model serialization)",
    )
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    ap.add_argument("--contamination", type=Path, help="optional contamination_audit.json")
    ap.add_argument(
        "--cluster-map",
        type=Path,
        default=DEFAULT_CLUSTER_MAPS_PATH if DEFAULT_CLUSTER_MAPS_PATH.is_file() else None,
        help="JSON mapping {dataset: {id: cluster_key}} (default: eval/cluster_maps.json)",
    )
    ap.add_argument("--data-dir", type=Path, help="optional local parquet mirror")
    ap.add_argument("--hyp-field", default="hyp", help="default JSONL field to score (fails loudly if missing)")
    ap.add_argument(
        "--headline-models",
        nargs="+",
        help=(
            "explicit model labels competing for Holm-corrected row_winners bolding "
            "(default: all primary non-diff, non-INT8, non-diagnostic models)"
        ),
    )
    ap.add_argument("--tashkeel-sets", nargs="*", default=[], help="print-verified vocalized sets for tashkeel F1/DER")
    ap.add_argument("--teds-jobs", type=int, default=4)
    ap.add_argument("--no-teds", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="skip strict locked-ID coverage check (drafts only)")
    ap.add_argument("--bootstrap", type=int, default=10_000, help="paired bootstrap replicates (0 to disable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diff", help="optional baseline prediction dir (excluded from headline row_winners)")
    ap.add_argument("--json", type=Path, help="write strict RFC-8259 scores JSON")
    args = ap.parse_args(argv)

    if "al_ghayah_50" in set(args.tashkeel_sets):
        raise ValueError("tashkeel/exact-letter metrics are forbidden on al_ghayah_50 (digital Shamela ref)")

    verify_vendor_digests()
    lock = load_lock(args.lock)
    lock_sha = sha256_file(args.lock)
    dev_map = load_dev_ids(args.dev_ids)
    dev_ids_sha = sha256_file(args.dev_ids) if args.dev_ids.is_file() else None
    contam_map = load_contamination_slices(args.contamination)
    contam_sha = sha256_file(args.contamination) if args.contamination and args.contamination.is_file() else None
    cluster_maps: dict[str, dict[str, str]] = (
        json.loads(args.cluster_map.read_text(encoding="utf-8"))
        if args.cluster_map and args.cluster_map.is_file()
        else {}
    )
    cluster_map_sha = sha256_file(args.cluster_map) if args.cluster_map and args.cluster_map.is_file() else None
    # Al-Ghayah-50 is one single book -> single-book cluster by default so bootstrap marks it underpowered!
    if "al_ghayah_50" not in cluster_maps and "al_ghayah_50" in lock["datasets"]:
        ag_rows = lock["datasets"]["al_ghayah_50"]["row_indices"] or []
        cluster_maps["al_ghayah_50"] = {f"train-00000-of-00001:{r}": "book:al_ghayah" for r in ag_rows}

    specs = [_parse_dir_spec(s, args.hyp_field) for s in args.dirs]
    diff_label: str | None = None
    if args.diff is not None:
        diff_dir, diff_field = _parse_dir_spec(args.diff, args.hyp_field)
        specs = [(diff_dir, diff_field), *specs]

    scored: dict[str, dict[str, Any]] = {}
    for idx_s, (d, hfield) in enumerate(specs):
        label = d.name if hfield == "hyp" else f"{d.name}:{hfield}"
        if label in scored:
            label = f"{d.parent.name}/{label}"
        if args.diff is not None and idx_s == 0:
            diff_label = label
        scored[label] = score_model_dir(
            d,
            lock=lock,
            lock_sha=lock_sha,
            dev_ids_map=dev_map,
            contamination_map=contam_map,
            data_dir=args.data_dir,
            hyp_field=hfield,
            teds_jobs=args.teds_jobs,
            with_teds=not args.no_teds,
            strict=not args.allow_partial,
            tashkeel_sets=set(args.tashkeel_sets),
        )
        print(f"\n=== {label} ({d}, field={hfield}) ===")
        for ds_name, s in scored[label]["datasets"].items():
            extra = ""
            if s["recipe"] == "misraj" and "mars" in s:
                sp = s["symmetric_plain"]
                extra = (
                    f"  TEDS={s['teds']:.2f}  MARS={s['mars']:.2f}"
                    f"  PlainExact={100 * sp['exact_letter_cer']:.2f}%"
                    f" (med {100 * sp['exact_letter_page_median']:.2f}%)"
                    f"  TokF1={100 * sp['token_multiset_f1']:.2f}%"
                )
            print(
                f"  {ds_name:<22} n={s['samples']:>4}/{s['expected_samples']:<4}  CER={100 * s['cer']:6.2f}%  "
                f"runaways={s['runaways']}  err={s['errors']}(ref={s['refusals']}){extra}"
            )
        for gname, gs in scored[label]["kitab_summary"].items():
            print(
                f"  >> {gname:<18} official_2dp={100 * gs['cer_official_2dp']:.2f}%  "
                f"unrounded={100 * gs['cer_unrounded']:.3f}%  (n={gs['items']}/{gs['expected_items']})"
            )

    comparisons: dict[str, Any] = {}
    labels = list(scored.keys())
    if args.bootstrap > 0 and len(labels) >= 2:
        for i, lbl_a in enumerate(labels):
            for lbl_b in labels[i + 1 :]:
                key = f"{lbl_a}__vs__{lbl_b}"
                comp: dict[str, Any] = {"model_a": lbl_a, "model_b": lbl_b, "datasets": {}, "kitab_macro": {}}
                ds_a = scored[lbl_a]["datasets"]
                ds_b = scored[lbl_b]["datasets"]
                shared = sorted(set(ds_a) & set(ds_b))
                for ds_name in shared:
                    cmap = cluster_maps.get(ds_name)
                    item_comp: dict[str, Any] = {
                        "cer": paired_bootstrap_cer_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                    }
                    matched_ok = _matched_ok_comparison(ds_a[ds_name], ds_b[ds_name])
                    if matched_ok is not None:
                        item_comp["matched_successful_only"] = matched_ok
                    if ds_a[ds_name]["recipe"] == "kitab" and ds_name != "al_ghayah_50":
                        item_comp["exact_letter_cer"] = paired_bootstrap_cer_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            eds_key="_exact_eds",
                            ref_len_key="_exact_ref_lens",
                            metric_name="exact_letter_cer",
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                    elif ds_a[ds_name]["recipe"] == "misraj":
                        item_comp["symmetric_plain_exact_letter_cer"] = paired_bootstrap_cer_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            eds_key="_plain_exact_eds",
                            ref_len_key="_plain_exact_ref_lens",
                            metric_name="symmetric_plain_exact_letter_cer",
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                        chrf_c, mars_c = paired_bootstrap_chrf_and_mars_diff(
                            ds_a[ds_name],
                            ds_b[ds_name],
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                        item_comp["chrf"] = chrf_c
                        if mars_c is not None:
                            item_comp["mars"] = mars_c
                        if not args.no_teds and "_teds" in ds_a[ds_name] and "_teds" in ds_b[ds_name]:
                            item_comp["teds"] = paired_bootstrap_teds_diff(
                                ds_a[ds_name],
                                ds_b[ds_name],
                                cluster_map=cmap,
                                n_replicates=args.bootstrap,
                                seed=args.seed,
                            )
                    comp["datasets"][ds_name] = item_comp

                for gname, members in (
                    ("kitab_all_13", DATASET_GROUPS["kitab"]),
                    ("kitab_printed_5", DATASET_GROUPS["kitab_printed"]),
                    ("kitab_oos_8", DATASET_GROUPS["kitab_oos"]),
                ):
                    if all(m in shared for m in members):
                        comp["kitab_macro"][gname] = paired_bootstrap_kitab_macro_diff(
                            ds_a,
                            ds_b,
                            members,
                            cluster_maps=cluster_maps,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                comparisons[key] = comp

    # Row winners: check #1 against EVERY other headline model, then apply Holm-Bonferroni correction!
    pinned_int8_sha = str(
        lock.get("waraqa_models", {}).get("files", {}).get("models/v1-int8.onnx", {}).get("sha256") or ""
    ).lower()

    def _is_default_headline(lbl: str) -> bool:
        if lbl == diff_label:
            return False
        m = scored[lbl]
        prov = m.get("provenance", {})
        if m.get("diagnostic_hyp_field"):
            return False
        if prov.get("diagnostic_override"):
            return False
        rsha = str(prov.get("reader_sha256") or "").strip().lower()
        if pinned_int8_sha and (
            rsha == pinned_int8_sha or pinned_int8_sha in (prov.get("observed_reader_sha256s") or [])
        ):
            return False
        return not (str(prov.get("variant") or "").lower() == "int8" or "int8" in lbl.lower())

    headline_labels = args.headline_models or [lbl for lbl in labels if _is_default_headline(lbl)]
    unknown_hl = [lbl for lbl in headline_labels if lbl not in scored]
    if unknown_hl:
        raise ValueError(f"--headline-models contains unknown model labels: {unknown_hl} (available: {labels})")
    diagnostic_hl = [
        lbl
        for lbl in headline_labels
        if scored[lbl].get("provenance", {}).get("diagnostic_override") or scored[lbl].get("diagnostic_hyp_field")
    ]
    if diagnostic_hl:
        raise ValueError(
            f"--headline-models contains diagnostic runs, which never rank: {diagnostic_hl} "
            "(diagnostic_override in run_config.json, a diag_meta.json sidecar, or a field other than 'hyp')"
        )
    excluded_from_headline = [lbl for lbl in labels if lbl not in headline_labels]
    row_winners: dict[str, Any] = {
        "headline_models": headline_labels,
        "excluded_appendix_models": excluded_from_headline,
        "correction": "holm_bonferroni_alpha_0.05",
        "min_clusters_required": MIN_CLUSTERS_FOR_CI,
        "datasets": {},
        "track2_mars": {},
        "track2_plain_exact": {},
        "kitab_macro": {},
    }
    holm_pool: list[dict[str, Any]] = []

    if args.bootstrap > 0 and len(headline_labels) >= 2:
        all_ds = sorted({ds for lbl in headline_labels for ds in scored[lbl]["datasets"]})
        for ds_name in all_ds:
            cmap = cluster_maps.get(ds_name)
            cands = [
                (lbl, scored[lbl]["datasets"][ds_name]["cer"])
                for lbl in headline_labels
                if ds_name in scored[lbl]["datasets"]
            ]
            if len(cands) >= 2:
                cands.sort(key=lambda x: x[1])
                best_lbl = cands[0][0]
                others = [lbl for lbl, _ in cands[1:]]
                diffs_vs_all = [
                    paired_bootstrap_cer_diff(
                        scored[best_lbl]["datasets"][ds_name],
                        scored[o]["datasets"][ds_name],
                        cluster_map=cmap,
                        n_replicates=args.bootstrap,
                        seed=args.seed,
                    )
                    for o in others
                ]
                entry = {
                    "best": best_lbl,
                    "runner_up": others[0],
                    "ci_reliable": all(d["ci_reliable"] for d in diffs_vs_all),
                    "all_beat_unadjusted": all(d["winner"] == "A" for d in diffs_vs_all),
                    "max_p_value": max(d["p_value"] for d in diffs_vs_all),
                    "ci95_vs_runner_up": diffs_vs_all[0]["ci95"],
                }
                row_winners["datasets"][ds_name] = entry
                holm_pool.append(entry)

            # For Track 2 sets, ALSO run all-vs-#1 winner checks on MARS and symmetric_plain.exact_letter_cer!
            if lock["datasets"][ds_name]["recipe"] == "misraj":
                mcands = [
                    (lbl, scored[lbl]["datasets"][ds_name]["mars"])
                    for lbl in headline_labels
                    if ds_name in scored[lbl]["datasets"]
                    and scored[lbl]["datasets"][ds_name].get("mars") is not None
                    and not math.isnan(scored[lbl]["datasets"][ds_name]["mars"])
                ]
                if len(mcands) >= 2:
                    mcands.sort(key=lambda x: -x[1])
                    best_lbl = mcands[0][0]
                    others = [lbl for lbl, _ in mcands[1:]]
                    m_diffs = [
                        paired_bootstrap_chrf_and_mars_diff(
                            scored[best_lbl]["datasets"][ds_name],
                            scored[o]["datasets"][ds_name],
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )[1]
                        for o in others
                    ]
                    if all(d is not None for d in m_diffs):
                        entry_m = {
                            "best": best_lbl,
                            "runner_up": others[0],
                            "ci_reliable": all(d["ci_reliable"] for d in m_diffs if d),
                            "all_beat_unadjusted": all(d["winner"] == "A" for d in m_diffs if d),
                            "max_p_value": max(d["p_value"] for d in m_diffs if d),
                            "ci95_vs_runner_up": m_diffs[0]["ci95"],
                        }
                        row_winners["track2_mars"][ds_name] = entry_m
                        holm_pool.append(entry_m)

                pcands = [
                    (lbl, scored[lbl]["datasets"][ds_name]["symmetric_plain"]["exact_letter_cer"])
                    for lbl in headline_labels
                    if ds_name in scored[lbl]["datasets"]
                ]
                if len(pcands) >= 2:
                    pcands.sort(key=lambda x: x[1])
                    best_lbl = pcands[0][0]
                    others = [lbl for lbl, _ in pcands[1:]]
                    p_diffs = [
                        paired_bootstrap_cer_diff(
                            scored[best_lbl]["datasets"][ds_name],
                            scored[o]["datasets"][ds_name],
                            eds_key="_plain_exact_eds",
                            ref_len_key="_plain_exact_ref_lens",
                            metric_name="symmetric_plain_exact_letter_cer",
                            cluster_map=cmap,
                            n_replicates=args.bootstrap,
                            seed=args.seed,
                        )
                        for o in others
                    ]
                    entry_p = {
                        "best": best_lbl,
                        "runner_up": others[0],
                        "ci_reliable": all(d["ci_reliable"] for d in p_diffs),
                        "all_beat_unadjusted": all(d["winner"] == "A" for d in p_diffs),
                        "max_p_value": max(d["p_value"] for d in p_diffs),
                        "ci95_vs_runner_up": p_diffs[0]["ci95"],
                    }
                    row_winners["track2_plain_exact"][ds_name] = entry_p
                    holm_pool.append(entry_p)

        for gname, members in (
            ("kitab_all_13", DATASET_GROUPS["kitab"]),
            ("kitab_printed_5", DATASET_GROUPS["kitab_printed"]),
            ("kitab_oos_8", DATASET_GROUPS["kitab_oos"]),
        ):
            cands = [
                (lbl, scored[lbl]["kitab_summary"][gname]["cer_unrounded"])
                for lbl in headline_labels
                if gname in scored[lbl]["kitab_summary"]
            ]
            if len(cands) >= 2:
                cands.sort(key=lambda x: x[1])
                best_lbl = cands[0][0]
                others = [lbl for lbl, _ in cands[1:]]
                diffs_vs_all = [
                    paired_bootstrap_kitab_macro_diff(
                        scored[best_lbl]["datasets"],
                        scored[o]["datasets"],
                        members,
                        cluster_maps=cluster_maps,
                        n_replicates=args.bootstrap,
                        seed=args.seed,
                    )
                    for o in others
                ]
                entry = {
                    "best": best_lbl,
                    "runner_up": others[0],
                    "ci_reliable": all(d["ci_reliable"] for d in diffs_vs_all),
                    "all_beat_unadjusted": all(d["winner"] == "A" for d in diffs_vs_all),
                    "max_p_value": max(d["p_value"] for d in diffs_vs_all),
                    "ci95_vs_runner_up": diffs_vs_all[0]["ci95"],
                }
                row_winners["kitab_macro"][gname] = entry
                holm_pool.append(entry)

        apply_holm_bonferroni(holm_pool, alpha=0.05)

    all_models_complete = bool(scored) and all(v["all_complete"] for v in scored.values())
    payload = sanitize_json(
        {
            "schema_version": 3,
            "strict_validated": not args.allow_partial,
            "all_complete": all_models_complete,
            "with_teds": not args.no_teds,
            "lock_sha256": lock_sha,
            "dev_ids_sha256": dev_ids_sha,
            "contamination_sha256": contam_sha,
            "cluster_map_path": str(args.cluster_map) if args.cluster_map else None,
            "cluster_map_sha256": cluster_map_sha,
            "bootstrap_replicates": args.bootstrap,
            "bootstrap_seed": args.seed,
            "models": scored,
            "comparisons": comparisons,
            "row_winners": row_winners,
        }
    )
    if args.json is not None:
        atomic_write_json(args.json, payload)
        print(
            f"\nSaved {args.json} (strict_validated={payload['strict_validated']}, all_complete={all_models_complete})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
