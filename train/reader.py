"""Train or warm-start the Waraqa Arabic line reader (11.8M CNN + Transformer + CTC).

Key features:
- Warm-starts from ``iw4p/ketab-ocr`` ``pytorch/v9.safetensors`` (or an existing Waraqa checkpoint),
  automatically expanding the CTC head to Waraqa's Arabic + classical turath alphabet and seeding
  visually identical Arabic glyphs (ك←ک, ي/ى←ی, ٠-٣/٧-٩←۰-۳/۷-۹, ٱ←ا) from their v9 weights.
- Supports configurable ``--line-height`` (64 default for dense classical tashkeel; 48 optional) and
  function-preserving Net2WiderNet Transformer widening (``--d 384 --heads 6``).
- Multi-worker ``DataLoader`` prefetching for on-the-fly synthetic Arabic rendering plus hybrid
  synthetic + real-book line mixing, SpecAugment time masking, FP16 AMP, and EMA weights.
- Exports full-precision FP32 ``.onnx`` + ``.safetensors`` checkpoints with embedded metadata
  (use ``train/quantize.py`` to produce compressed FP16-weight or INT8 ONNX checkpoints).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waraqa.alphabet import (  # noqa: E402
    DEFAULT_ALPHABET,
    WARM_START_FALLBACK,
    base_text,
    normalize_label,
    strip_diacritics,
)
from waraqa.bidi import logical_from_visual, paragraph_base, visual_label  # noqa: E402
from waraqa.ocr import (  # noqa: E402
    AUX_HUB_REPO,
    MAX_WIDTH,
    PAD_RIGHT,
    normalize_contrast,
    preprocess,
    scale_to_height,
)


class Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.a(x))


class Reader(nn.Module):
    """CNN over the line image (8x vertical, 4x horizontal) -> Transformer over columns -> CTC log-probs."""

    def __init__(
        self,
        n_classes: int,
        d: int = 256,
        layers: int = 6,
        heads: int = 4,
        dropout: float = 0.1,
        line_height: int = 48,
        time_mask_prob: float = 0.0,
    ):
        super().__init__()
        if line_height % 8 != 0:
            raise ValueError(f"line_height must be a multiple of 8, got {line_height}")
        self.line_height = line_height
        self.time_mask_prob = time_mask_prob
        self.config = dict(
            n_classes=n_classes, d=d, layers=layers, heads=heads, dropout=dropout, line_height=line_height
        )
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            Res(96),
            nn.Conv2d(96, 128, 3, (2, 1), 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            Res(128),
        )
        self.proj = nn.Linear(128 * (line_height // 8), d)
        self.pos = nn.Conv1d(d, d, 9, padding=4, groups=d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor, widths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 1, H, W), ink = 1; widths: (B,). Returns log-probs (B, T, C) and valid lengths (B,)."""
        f = self.stem(x)
        b, c, h, t = f.shape
        z = self.proj(f.permute(0, 3, 1, 2).reshape(b, t, c * h))
        z = z + self.pos(z.transpose(1, 2)).transpose(1, 2)
        lengths = ((widths + 3) // 4).clamp(max=t)
        if self.training and self.time_mask_prob > 0.0 and t > 16:
            z = _apply_time_mask(z, lengths, prob=self.time_mask_prob)
        mask = torch.arange(t, device=x.device)[None] >= lengths.to(x.device)[:, None]
        z = self.enc(z, src_key_padding_mask=mask)
        return self.head(self.norm(z)).log_softmax(-1), lengths


def _apply_time_mask(z: torch.Tensor, lengths: torch.Tensor, prob: float = 0.30) -> torch.Tensor:
    """Mild 1D SpecAugment time-masking (1-2 narrow column spans) applied only during training."""
    b, t, _ = z.shape
    mask = torch.ones((b, t, 1), dtype=z.dtype, device=z.device)
    for i in range(b):
        if random.random() >= prob:
            continue
        valid = int(lengths[i].item())
        if valid <= 12:
            continue
        for _ in range(random.randint(1, 2)):
            span = random.randint(2, min(5, max(2, valid // 12)))
            start = random.randint(0, valid - span)
            mask[i, start : start + span, 0] = 0.0
    return z * mask


def _widen_tensor(src: torch.Tensor, dst: torch.Tensor, name: str) -> torch.Tensor | None:
    """Net2WiderNet width-expansion helper for warm-starting a wider Transformer (e.g. d=256 -> d=384).

    Copies all pretrained source channels/heads into the leading slice of ``dst`` while keeping new
    residual output projections near zero so Step-0 accuracy stays close to the base checkpoint.
    """
    if src.ndim != dst.ndim:
        return None
    out = dst.clone()
    # Multi-head attention fused QKV projection: [3*d, d] or [3*d]
    if (
        "in_proj_weight" in name
        and src.ndim == 2
        and src.shape[0] == 3 * src.shape[1]
        and dst.shape[0] == 3 * dst.shape[1]
    ):
        sd, dd = src.shape[1], dst.shape[1]
        if dd < sd:
            return None
        out.mul_(0.1)
        for k in range(3):
            out[k * dd : k * dd + sd, :sd] = src[k * sd : (k + 1) * sd, :sd]
        return out
    if "in_proj_bias" in name and src.ndim == 1 and src.shape[0] % 3 == 0 and dst.shape[0] % 3 == 0:
        sd, dd = src.shape[0] // 3, dst.shape[0] // 3
        if dd < sd:
            return None
        out.zero_()
        for k in range(3):
            out[k * dd : k * dd + sd] = src[k * sd : (k + 1) * sd]
        return out
    # General 1D/2D/3D expansion where every dst dim >= src dim
    if not all(dd >= sd for sd, dd in zip(src.shape, dst.shape)):
        return None
    is_residual_out = name.endswith(("out_proj.weight", "linear2.weight"))
    is_norm_w = ("norm" in name) and name.endswith(".weight")
    if is_residual_out:
        out.mul_(1e-3)
    elif is_norm_w:
        out.fill_(1.0)
    elif name.endswith(".bias") or name.startswith("pos."):
        out.zero_()
    else:
        out.mul_(0.1)
    slices = tuple(slice(0, sd) for sd in src.shape)
    out[slices] = src
    return out


def load_warm_start(
    base: str | None,
    target_alphabet: list[str],
    line_height: int,
    repo_id: str = AUX_HUB_REPO,
    time_mask_prob: float = 0.0,
    d: int = 256,
    layers: int = 6,
    heads: int = 4,
) -> tuple[Reader, dict[str, int]]:
    """Build a ``Reader`` for ``target_alphabet`` and transfer weights from ``base`` (``v9`` or ``.safetensors``)."""
    model = Reader(
        n_classes=len(target_alphabet) + 1,
        d=d,
        layers=layers,
        heads=heads,
        line_height=line_height,
        time_mask_prob=time_mask_prob,
    )
    stats = {"copied_exact": 0, "seeded_fallback": 0, "fresh_classes": 0, "proj_reused": 0, "widened": 0}
    if not base or base == "scratch":
        stats["fresh_classes"] = len(target_alphabet)
        return model, stats

    path = base if base.endswith(".safetensors") else hf_hub_download(repo_id, f"pytorch/{base}.safetensors")
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    src_alphabet: list[str] = json.loads(meta["alphabet"])
    src_state = load_file(path)

    dst_state = model.state_dict()
    for name, tensor in src_state.items():
        if name.startswith("head."):
            continue
        if name in dst_state and dst_state[name].shape == tensor.shape:
            dst_state[name] = tensor.clone()
            if name == "proj.weight":
                stats["proj_reused"] = 1
        elif name == "proj.weight" and name in dst_state:
            d_src, in_src = tensor.shape
            d_dst, in_dst = dst_state[name].shape
            if in_src % 128 == 0 and in_dst % 128 == 0 and d_dst >= d_src:
                h_src, h_dst = in_src // 128, in_dst // 128
                if h_src != h_dst:
                    w3 = tensor.view(d_src, 128, h_src)
                    w_interp = F.interpolate(w3, size=h_dst, mode="linear", align_corners=True) * (h_src / h_dst)
                    src_proj = w_interp.reshape(d_src, in_dst).contiguous()
                else:
                    src_proj = tensor
                if d_dst == d_src:
                    dst_state[name] = src_proj
                    stats["proj_reused"] = 2
                else:
                    w_out = dst_state[name].clone() * 0.1
                    w_out[:d_src, :] = src_proj
                    dst_state[name] = w_out
                    stats["proj_reused"] = 3
                    stats["widened"] += 1
        elif name in dst_state:
            widened = _widen_tensor(tensor, dst_state[name], name)
            if widened is not None:
                dst_state[name] = widened
                stats["widened"] += 1

    src_w, src_b = src_state["head.weight"], src_state["head.bias"]
    dst_w, dst_b = dst_state["head.weight"].clone(), dst_state["head.bias"].clone()
    src_index = {ch: i + 1 for i, ch in enumerate(src_alphabet)}
    sd = src_w.shape[1]

    nn.init.xavier_uniform_(dst_w[1:])
    dst_w[:, sd:].zero_()
    dst_w[0, :sd] = src_w[0]
    dst_b[0] = src_b[0]
    dst_b[1:].fill_(-2.0)

    rng = torch.Generator().manual_seed(42)
    for dst_i, ch in enumerate(target_alphabet, start=1):
        if ch in src_index:
            si = src_index[ch]
            dst_w[dst_i, :sd] = src_w[si]
            dst_b[dst_i] = src_b[si]
            stats["copied_exact"] += 1
        elif ch in WARM_START_FALLBACK and WARM_START_FALLBACK[ch] in src_index:
            si = src_index[WARM_START_FALLBACK[ch]]
            noise = torch.randn(sd, generator=rng) * 1e-3
            dst_w[dst_i, :sd] = src_w[si] + noise
            dst_b[dst_i] = src_b[si]
            stats["seeded_fallback"] += 1
        else:
            stats["fresh_classes"] += 1

    dst_state["head.weight"] = dst_w
    dst_state["head.bias"] = dst_b
    model.load_state_dict(dst_state)
    return model, stats


# ---- data loading, streaming synthetic DataLoader & collation


def ctc_min_steps(target_ids: list[int] | tuple[int, ...]) -> int:
    """Minimum CTC time steps required to emit ``target_ids`` (including mandatory blanks between repeats)."""
    return len(target_ids) + sum(a == b for a, b in zip(target_ids, target_ids[1:]))


def encode_label(text: str, index: dict[str, int]) -> tuple[list[int], str] | None:
    norm = normalize_label(text)
    if not norm:
        return None
    visual = visual_label(norm, base=paragraph_base(norm))
    if any(ch not in index for ch in visual):
        return None
    return [index[ch] for ch in visual], norm


def load_tsv_lines(
    folder: Path,
    alphabet: list[str],
    line_height: int,
    max_width: int = MAX_WIDTH,
    crop: bool = True,
) -> list[tuple[np.ndarray, list[int], str]]:
    index = {ch: i + 1 for i, ch in enumerate(alphabet)}
    lines: list[tuple[np.ndarray, list[int], str]] = []
    unknown: dict[str, int] = {}
    too_narrow = 0
    for row in (folder / "labels.tsv").read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        name, text = row.split("\t", 1)
        norm = normalize_label(text)
        visual = visual_label(norm, base=paragraph_base(norm))
        missing = {ch for ch in visual if ch not in index}
        if missing:
            for ch in missing:
                unknown[ch] = unknown.get(ch, 0) + 1
            continue
        image = preprocess(folder / name, crop=crop, line_height=line_height, max_width=max_width)
        target_ids = [index[ch] for ch in visual]
        if (image.shape[1] + 3) // 4 < ctc_min_steps(target_ids):
            too_narrow += 1
            continue
        # Store compactly as uint8 ink (0..255) so 80k+ real lines fit easily in RAM
        ink_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
        lines.append((ink_u8, target_ids, norm))
    if unknown:
        top = "".join(sorted(unknown))
        print(f"[data] skipped lines with OOV chars in {folder}: {top}", file=sys.stderr)
    if too_narrow:
        print(f"[data] skipped {too_narrow} overly narrow lines in {folder}", file=sys.stderr)
    return lines


def width_batches(items: list[tuple[np.ndarray, list[int], str]], max_pixels: int, shuffle: bool) -> list[list[int]]:
    order = sorted(range(len(items)), key=lambda i: items[i][0].shape[1])
    groups, current = [], []
    for i in order:
        w = items[i][0].shape[1]
        if current and (len(current) + 1) * w > max_pixels:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    if shuffle:
        random.shuffle(groups)
    return groups


def augment_real_ink(
    ink: np.ndarray,
    min_ctc_steps: int,
    rng: random.Random,
    max_width: int = MAX_WIDTH,
) -> np.ndarray:
    """Label-preserving on-the-fly augmentations for real scanned lines (ink in [0, 1], shape HxW)."""
    out = ink.astype(np.float32) * (1.0 / 255.0) if ink.dtype == np.uint8 else ink
    h, w = out.shape

    # 0. Occasional 72-DPI downscale-upscale (teaches small Hindawi/slide resolution invariance)
    if rng.random() < 0.14 and h >= 48 and w >= 24:
        sh = rng.randint(18, 28)
        sw = max(8, round(w * sh / h))
        tiny = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)

    # 1. Mild horizontal aspect-ratio stretch (0.88-1.12x), keeping CTC length safe
    if rng.random() < 0.50 and w > 16:
        new_w = max(8, min(max_width, round(w * rng.uniform(0.88, 1.12))))
        if (new_w + 3) // 4 >= min_ctc_steps:
            out = cv2.resize(out, (new_w, h), interpolation=cv2.INTER_LINEAR)
            w = new_w

    # 2. Slight vertical baseline shift (±1-2 px)
    if rng.random() < 0.35 and h >= 32:
        dy = rng.choice((-2, -1, 1, 2))
        shifted = np.zeros_like(out)
        if dy > 0:
            shifted[dy:, :] = out[:-dy, :]
        else:
            shifted[:dy, :] = out[-dy:, :]
        out = shifted

    # 3. Subtle morphological stroke thickening/thinning or antique hollow-ink pores
    mp = rng.random()
    if mp < 0.14:
        k = np.ones((2, 2), np.uint8)
        thick = cv2.dilate(out, k, iterations=1)  # ink=1, so dilate thickens ink
        a = rng.uniform(0.20, 0.45)
        out = (1.0 - a) * out + a * thick
    elif mp < 0.24 and h >= 48:
        k = np.ones((2, 2), np.uint8)
        thin = cv2.erode(out, k, iterations=1)
        a = rng.uniform(0.15, 0.35)
        out = (1.0 - a) * out + a * thin
    elif mp < 0.31 and h >= 48:
        # Antique porous / hollow-ink strokes inside thick ink cores
        core = cv2.erode((out > 0.45).astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1).astype(bool)
        if core.any():
            pores = np.random.default_rng(rng.randint(0, 2**31 - 1)).random(out.shape) < rng.uniform(0.08, 0.18)
            out = np.where(core & pores, out * rng.uniform(0.15, 0.45), out)

    # 4. Gamma / contrast / gain jitter (simulates lighter or darker scanner exposure)
    if rng.random() < 0.50:
        gamma = rng.uniform(0.75, 1.35)
        gain = rng.uniform(0.85, 1.08)
        out = np.clip((np.clip(out, 0.0, 1.0) ** gamma) * gain, 0.0, 1.0)

    # 5. Small random left/right paper padding (0-10 px)
    if rng.random() < 0.40:
        pl = rng.randint(0, 10)
        pr = rng.randint(0, 10)
        if w + pl + pr <= max_width:
            out = np.pad(out, ((0, 0), (pl, pr)), mode="constant", constant_values=0.0)

    return out.astype(np.float32, copy=False)


def collate_samples(
    samples: list[tuple[np.ndarray, list[int], str]],
    line_height: int,
    augment_rng: random.Random | None = None,
    max_width: int = MAX_WIDTH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs = [
        augment_real_ink(img, ctc_min_steps(ids), augment_rng, max_width=max_width)
        if augment_rng is not None
        else (img.astype(np.float32) * (1.0 / 255.0) if img.dtype == np.uint8 else img)
        for img, ids, _ in samples
    ]
    width = -(-(max(im.shape[1] for im in imgs) + PAD_RIGHT) // 4) * 4
    x = np.zeros((len(samples), 1, line_height, width), np.float32)
    for row, img in enumerate(imgs):
        x[row, 0, :, : img.shape[1]] = img
    widths = torch.tensor([im.shape[1] for im in imgs], dtype=torch.long)
    targets = torch.tensor([c for s in samples for c in s[1]], dtype=torch.long)
    target_lengths = torch.tensor([len(s[1]) for s in samples], dtype=torch.long)
    return torch.from_numpy(x), widths, targets, target_lengths


class SynthBatchStream(IterableDataset):
    """Multi-worker infinite stream of pre-collated synthetic Arabic microbatches."""

    def __init__(
        self,
        corpus: list[str],
        fonts_dir: Path | None,
        alphabet: list[str],
        line_height: int,
        max_width: int,
        max_pixels: int,
        seed: int = 0,
    ):
        self.corpus = corpus
        self.fonts_dir = fonts_dir
        self.alphabet = alphabet
        self.index = {ch: i + 1 for i, ch in enumerate(alphabet)}
        self.line_height = line_height
        self.max_width = max_width
        self.max_pixels = max_pixels
        self.seed = seed
        self._iter_count = 0
        if not corpus or not any(encode_label(line, self.index) is not None for line in corpus):
            raise ValueError("synthetic corpus contains no lines encodable in the target alphabet")

    def __iter__(self):
        from data.synth_lines import ArabicLineRenderer, augment_arabic_text

        info = get_worker_info()
        wid = info.id if info is not None else 0
        iter_idx = self._iter_count
        self._iter_count += 1
        rng = random.Random(self.seed + 10007 * wid + 1_000_003 * iter_idx)
        renderer = ArabicLineRenderer(fonts_dir=self.fonts_dir, alphabet=self.alphabet)

        # Render a pool of lines and bucket by width to minimize padding waste!
        pool: list[tuple[np.ndarray, list[int], str]] = []
        pool_target = 64
        max_consecutive_failures = max(256, pool_target * 16)
        while True:
            consecutive_failures = 0
            while len(pool) < pool_target:
                if consecutive_failures >= max_consecutive_failures:
                    raise RuntimeError(
                        f"SynthBatchStream failed to produce a valid sample after {consecutive_failures} attempts"
                    )
                raw = rng.choice(self.corpus)
                text = augment_arabic_text(raw, rng)
                enc = encode_label(text, self.index)
                if enc is None:
                    consecutive_failures += 1
                    continue
                target_ids, norm = enc
                gray = renderer.render_line(norm, rng=rng, degrade=True)
                if gray is None:
                    consecutive_failures += 1
                    continue
                gray = normalize_contrast(gray, gentle=True)
                arr = scale_to_height(gray, line_height=self.line_height, max_width=self.max_width)
                if (arr.shape[1] + 3) // 4 < ctc_min_steps(target_ids):
                    consecutive_failures += 1
                    continue
                consecutive_failures = 0
                pool.append((arr, target_ids, norm))
            pool.sort(key=lambda s: s[0].shape[1])
            emitted: list[list[tuple[np.ndarray, list[int], str]]] = []
            cur: list[tuple[np.ndarray, list[int], str]] = []
            for s in pool:
                if cur and (len(cur) + 1) * s[0].shape[1] > self.max_pixels:
                    emitted.append(cur)
                    cur = []
                cur.append(s)
            if cur:
                emitted.append(cur)
            pool.clear()
            rng.shuffle(emitted)
            for batch in emitted:
                yield collate_samples(batch, self.line_height)


# ---- decoding & evaluation


def decode_batch(logprobs: torch.Tensor, lengths: torch.Tensor, alphabet: list[str]) -> list[str]:
    texts = []
    for best, n in zip(logprobs.argmax(-1).cpu().numpy(), lengths.tolist()):
        chars, previous = [], 0
        for k in best[:n]:
            if k != previous and k != 0:
                chars.append(alphabet[k - 1])
            previous = k
        texts.append(logical_from_visual("".join(chars)).strip())
    return texts


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


@torch.no_grad()
def evaluate_lines(
    model: Reader,
    lines: list[tuple[np.ndarray, list[int], str]],
    alphabet: list[str],
    line_height: int,
    device: str,
    max_pixels: int,
) -> dict[str, float]:
    if not lines:
        raise ValueError("evaluate_lines requires at least one validation sample")
    model.eval()
    strict_err = strict_tot = 0
    nodiac_err = nodiac_tot = 0
    base_err = base_tot = 0
    for ids in width_batches(lines, max_pixels, shuffle=False):
        samples = [lines[i] for i in ids]
        x, widths, _, _ = collate_samples(samples, line_height)
        logprobs, lengths = model(x.to(device), widths.to(device))
        for pred, (_, _, truth) in zip(decode_batch(logprobs, lengths, alphabet), samples):
            strict_err += edit_distance(pred, truth)
            strict_tot += len(truth)
            p_nd, t_nd = strip_diacritics(pred), strip_diacritics(truth)
            nodiac_err += edit_distance(p_nd, t_nd)
            nodiac_tot += len(t_nd)
            p_b, t_b = base_text(pred), base_text(truth)
            base_err += edit_distance(p_b, t_b)
            base_tot += len(t_b)
    model.train()
    return {
        "cer_strict": strict_err / max(strict_tot, 1),
        "cer_no_tashkeel": nodiac_err / max(nodiac_tot, 1),
        "cer_base": base_err / max(base_tot, 1),
    }


def save_safetensors(
    model: Reader,
    alphabet: list[str],
    line_height: int,
    max_width: int,
    path: Path,
    name: str,
) -> None:
    """Fast weights-only checkpoint (.safetensors) for mid-training best-model tracking."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "alphabet": json.dumps(alphabet, ensure_ascii=False),
        "version": name,
        "line_height": str(line_height),
        "max_width": str(max_width),
    }
    model_cpu = model.cpu().eval()
    weights = {k: v.contiguous() for k, v in model_cpu.state_dict().items()}
    save_file(
        weights,
        str(path.with_suffix(".safetensors")),
        metadata={**meta, "config": json.dumps(model_cpu.config)},
    )


def save_checkpoint(
    model: Reader,
    alphabet: list[str],
    line_height: int,
    max_width: int,
    path: Path,
    name: str,
) -> None:
    """Export full-precision FP32 ``.onnx`` + ``.safetensors`` with embedded Waraqa metadata."""
    save_safetensors(model, alphabet, line_height, max_width, path, name)
    meta = {
        "alphabet": json.dumps(alphabet, ensure_ascii=False),
        "version": name,
        "line_height": str(line_height),
        "max_width": str(max_width),
    }
    model_cpu = model.cpu().eval()

    x, widths = torch.zeros(2, 1, line_height, 512), torch.tensor([512, 300], dtype=torch.long)
    batch = torch.export.Dim("batch", min=1, max=1024)
    width4 = torch.export.Dim("width4", min=2, max=max_width // 4)
    program = torch.onnx.export(
        model_cpu,
        (x, widths),
        input_names=["image", "widths"],
        output_names=["logprobs", "lengths"],
        dynamic_shapes={"x": {0: batch, 3: 4 * width4}, "widths": {0: batch}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    program.save(str(path))
    proto = onnx.load(str(path))
    for key, value in meta.items():
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(proto, str(path))


def split_real_lines(
    all_real: list[tuple[np.ndarray, list[int], str]],
    val_split: float,
    *,
    has_external_val: bool = False,
) -> tuple[list[tuple[np.ndarray, list[int], str]], list[tuple[np.ndarray, list[int], str]]]:
    """Split ``all_real`` into ``(train_real, val_lines)``, honoring ``val_split == 0`` cleanly."""
    if not 0.0 <= val_split < 1.0:
        raise ValueError(f"--val-split must be in [0.0, 1.0), got {val_split}")
    if has_external_val or val_split == 0.0 or not all_real:
        return list(all_real), []
    if len(all_real) < 2:
        raise ValueError(
            "cannot carve out a validation split from fewer than 2 real lines; pass --val-split 0 or --val-data"
        )
    n_val = min(len(all_real) - 1, max(1, int(len(all_real) * val_split)))
    return all_real[n_val:], all_real[:n_val]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train or warm-start the Waraqa Arabic line reader.")
    parser.add_argument("--base", default="v9", help="'v9' (Ketab OCR warm-start), 'scratch', or .safetensors path")
    parser.add_argument("--repo", default=AUX_HUB_REPO, help="HF repo for warm-start base weights")
    parser.add_argument("--data", type=Path, nargs="+", help="one or more folders with labels.tsv + real line images")
    parser.add_argument("--val-data", type=Path, help="primary validation folder with labels.tsv (selects best ckpt)")
    parser.add_argument("--extra-val", type=Path, help="optional blind real-world eval folder logged each epoch")
    parser.add_argument("--synth-corpus", type=Path, help="UTF-8 text file of Arabic lines for on-the-fly rendering")
    parser.add_argument("--fonts-dir", type=Path, help="directory containing .ttf/.otf Arabic fonts")
    parser.add_argument(
        "--synth-ratio", type=float, default=1.0, help="share of synthetic microbatches when --data set"
    )
    parser.add_argument("--steps-per-epoch", type=int, default=500, help="optimizer steps per epoch")
    parser.add_argument("--workers", type=int, default=4, help="CPU worker processes for synthetic rendering")
    parser.add_argument("--out", type=Path, required=True, help="output .onnx path (also saves .safetensors)")
    parser.add_argument("--name", default="v1", help="version tag embedded in ONNX metadata")
    parser.add_argument("--d", type=int, default=384, help="Transformer hidden width (default: 384)")
    parser.add_argument("--layers", type=int, default=6, help="Transformer encoder layers")
    parser.add_argument("--heads", type=int, default=6, help="Transformer attention heads (default: 6)")
    parser.add_argument("--line-height", type=int, default=64, help="input line height in pixels (default: 64)")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-pixels", type=int, default=24 * 1024, help="lines * width per microbatch")
    parser.add_argument("--grad-accum", type=int, default=4, help="microbatches per optimizer step")
    parser.add_argument("--val-split", type=float, default=0.05, help="held-out share when --val-data is omitted")
    parser.add_argument("--time-mask-prob", type=float, default=0.25, help="SpecAugment 1D time-mask probability")
    parser.add_argument("--ema-decay", type=float, default=0.998, help="EMA weight decay (0 disables EMA)")
    parser.add_argument(
        "--amp", action="store_true", help="enable FP16 mixed-precision forward on CUDA (FP32 CTC+weights)"
    )
    parser.add_argument("--no-real-aug", action="store_true", help="disable on-the-fly augmentation on real lines")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if not args.data and not args.synth_corpus:
        parser.error("provide at least one of --data or --synth-corpus")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    alphabet = list(DEFAULT_ALPHABET)
    model, stats = load_warm_start(
        args.base,
        alphabet,
        line_height=args.line_height,
        repo_id=args.repo,
        time_mask_prob=args.time_mask_prob,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
    )
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"model: {n_params:.2f}M params (d={args.d}, L={args.layers}, heads={args.heads}), "
        f"H={args.line_height}, classes={len(alphabet) + 1}, device={device}, amp={args.amp}",
        flush=True,
    )
    print(f"warm-start ({args.base}): {stats}", flush=True)

    train_real: list[tuple[np.ndarray, list[int], str]] = []
    val_lines: list[tuple[np.ndarray, list[int], str]] = []
    extra_lines: list[tuple[np.ndarray, list[int], str]] = []
    if args.data:
        all_real: list[tuple[np.ndarray, list[int], str]] = []
        for folder in args.data:
            loaded = load_tsv_lines(folder, alphabet, args.line_height, args.max_width)
            print(f"  loaded {len(loaded):6d} real lines from {folder}", flush=True)
            all_real.extend(loaded)
        random.shuffle(all_real)
        train_real, val_lines = split_real_lines(all_real, args.val_split, has_external_val=bool(args.val_data))
    if args.val_data:
        val_lines = load_tsv_lines(args.val_data, alphabet, args.line_height, args.max_width)
        if not val_lines:
            raise ValueError(f"no usable validation lines found in {args.val_data}")
    if args.extra_val:
        extra_lines = load_tsv_lines(args.extra_val, alphabet, args.line_height, args.max_width)

    synth_iter = None
    synth_corpus: list[str] = []
    if args.synth_corpus:
        synth_corpus = [
            normalize_label(ln) for ln in args.synth_corpus.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        stream = SynthBatchStream(
            synth_corpus, args.fonts_dir, alphabet, args.line_height, args.max_width, args.max_pixels, args.seed
        )
        loader = DataLoader(
            stream,
            batch_size=None,
            num_workers=args.workers,
            prefetch_factor=4 if args.workers > 0 else None,
            pin_memory=(device == "cuda"),
        )
        synth_iter = iter(loader)

    if not train_real and synth_iter is None:
        raise ValueError("no usable training samples found in --data or --synth-corpus")

    print(
        f"train_real={len(train_real)}, synth_corpus={len(synth_corpus)}, "
        f"val={len(val_lines)}, extra_val={len(extra_lines)}",
        flush=True,
    )

    def log_eval(tag: str, lines_eval: list[tuple[np.ndarray, list[int], str]]) -> dict[str, float]:
        m = evaluate_lines(model, lines_eval, alphabet, args.line_height, device, args.max_pixels)
        print(
            f"  {tag}: strict={100 * m['cer_strict']:.2f}% | "
            f"no_tashkeel={100 * m['cer_no_tashkeel']:.2f}% | base={100 * m['cer_base']:.2f}%",
            flush=True,
        )
        return m

    if val_lines:
        before = log_eval("val (before)", val_lines)
        best_cer = before["cer_strict"]
    else:
        print(
            "[warn] no validation lines available; keeping latest trained weights each epoch "
            "(pass --val-data to select best checkpoint by CER)",
            file=sys.stderr,
            flush=True,
        )
        best_cer = float("inf")
    if extra_lines:
        log_eval("extra (before)", extra_lines)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_ema = args.ema_decay > 0.0
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()} if use_ema else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    real_batches_per_epoch = max(1, len(width_batches(train_real, args.max_pixels, shuffle=False))) if train_real else 0
    micro_per_epoch = (
        args.steps_per_epoch * args.grad_accum
        if synth_iter is not None and not train_real
        else max(real_batches_per_epoch, args.steps_per_epoch * args.grad_accum)
    )
    total_steps = max(1, (micro_per_epoch // args.grad_accum) * args.epochs)
    global_step = 0

    def set_lr(step: int) -> float:
        if step < args.warmup_steps:
            scale = (step + 1) / max(1, args.warmup_steps)
        else:
            progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        lr = args.lr * scale
        for g in optimizer.param_groups:
            g["lr"] = lr
        return lr

    use_amp = bool(args.amp and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(args.seed)
    aug_rng = None if args.no_real_aug else random.Random(args.seed + 99991)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        real_groups = width_batches(train_real, args.max_pixels, shuffle=True) if train_real else []
        real_iter = iter(real_groups)
        total_loss = 0.0
        n_micro = 0
        n_lines_seen = 0
        optimizer.zero_grad()

        for micro in range(micro_per_epoch):
            use_synth = synth_iter is not None and (not train_real or rng.random() < args.synth_ratio)
            if use_synth:
                x, widths, targets, target_lengths = next(synth_iter)
            else:
                try:
                    ids = next(real_iter)
                except StopIteration:
                    real_groups = width_batches(train_real, args.max_pixels, shuffle=True)
                    real_iter = iter(real_groups)
                    ids = next(real_iter)
                x, widths, targets, target_lengths = collate_samples(
                    [train_real[i] for i in ids],
                    args.line_height,
                    augment_rng=aug_rng,
                    max_width=args.max_width,
                )

            n_lines_seen += x.shape[0]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logprobs, lengths = model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            loss = F.ctc_loss(
                logprobs.transpose(0, 1).float().cpu(),
                targets,
                lengths.cpu(),
                target_lengths,
                blank=0,
                zero_infinity=True,
            )
            if torch.isfinite(loss):
                scaler.scale(loss / args.grad_accum).backward()
                total_loss += float(loss.item())
                n_micro += 1

            if (micro + 1) % args.grad_accum == 0 or micro == micro_per_epoch - 1:
                set_lr(global_step)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                global_step += 1
                if ema_state is not None:
                    d = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                            else:
                                ema_state[k].copy_(v)

        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:02d}/{args.epochs} ({dt:.1f}s, {n_lines_seen} lines, lr={cur_lr:.2e}): "
            f"loss={total_loss / max(n_micro, 1):.3f}",
            flush=True,
        )
        ema_eval: dict[str, torch.Tensor] | None = None
        live_backup: dict[str, torch.Tensor] | None = None
        if ema_state is not None:
            live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            # Copy exact BatchNorm stats from live model into EMA before evaluating
            ema_eval = {
                k: (
                    live_backup[k]
                    if ("running_" in k or "num_batches_tracked" in k)
                    else ema_state[k].to(live_backup[k].dtype)
                )
                for k in live_backup
            }

        improved = False
        cand_state: dict[str, torch.Tensor] | None = None
        if val_lines:
            metrics = log_eval("val", val_lines)
            cand_cer = metrics["cer_strict"]
            if ema_eval is not None and live_backup is not None:
                model.load_state_dict(ema_eval)
                ema_metrics = log_eval("val_ema", val_lines)
                if ema_metrics["cer_strict"] < cand_cer:
                    cand_cer = ema_metrics["cer_strict"]
                    cand_state = {k: v.detach().cpu().clone() for k, v in ema_eval.items()}
                    if extra_lines:
                        log_eval("extra_ema", extra_lines)
                else:
                    model.load_state_dict(live_backup)
                    if extra_lines:
                        log_eval("extra", extra_lines)
                model.load_state_dict(live_backup)
            elif extra_lines:
                log_eval("extra", extra_lines)
            if cand_cer < best_cer:
                best_cer = cand_cer
                improved = True
        else:
            improved = True
            if ema_eval is not None and live_backup is not None:
                cand_state = {k: v.detach().cpu().clone() for k, v in ema_eval.items()}
                if extra_lines:
                    model.load_state_dict(ema_eval)
                    log_eval("extra_ema", extra_lines)
                    model.load_state_dict(live_backup)
            elif extra_lines:
                log_eval("extra", extra_lines)

        if improved:
            best_state = (
                cand_state
                if cand_state is not None
                else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )
            live_tmp = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            save_safetensors(model, alphabet, args.line_height, args.max_width, args.out, args.name)
            model.to(device)
            model.load_state_dict(live_tmp)
            model.train()

    model.load_state_dict(best_state)
    save_checkpoint(model, alphabet, args.line_height, args.max_width, args.out, args.name)
    summary = f"best strict CER: {100 * best_cer:.2f}%" if val_lines else "latest epoch weights (no val set)"
    print(f"saved {args.out} ({summary})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
