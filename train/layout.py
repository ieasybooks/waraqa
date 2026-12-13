"""Fine-tune Docling Heron (RT-DETRv2) for classical Arabic turath page layouts and export FP32 ONNX.

Extends the standard 17 Docling Heron layout classes with 3 classical Arabic turath classes:
``matn`` (base text), ``sharh`` (commentary), and ``marginalia`` (hawashi/margin notes),
giving 20 total classes matching ``waraqa.book.layout_detector.TURATH_LAYOUT_LABELS``.

Designed for a single 6 GB GPU:
- Small microbatch (default ``--batch-size 2``) with gradient accumulation (``--grad-accum 8``)
- Optional backbone warmup freeze (``--freeze-backbone-epochs 2``) so the new class heads adapt first
- Always exports full-precision **FP32** ``layout.onnx`` with ``labels`` and ``input_size`` metadata
  directly consumable by ``waraqa.book.layout_detector.LayoutDetector``.

Example:
    python train/layout.py \
        --train-coco data/synth_turath/train/annotations.json \
        --train-images data/synth_turath/train/images \
        --val-coco data/synth_turath/val/annotations.json \
        --val-images data/synth_turath/val/images \
        --out runs/layout/layout.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForObjectDetection

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from waraqa.book.layout_detector import TURATH_LAYOUT_LABELS  # noqa: E402

DEFAULT_BASE_MODEL = "ds4sd/docling-layout-heron"
INPUT_SIZE = 640


class CocoLayoutDataset(Dataset):
    """Minimal COCO detection dataset returning RGB [3, 640, 640] in 0..1 and normalized cxcywh targets."""

    def __init__(self, coco_json: Path, images_dir: Path, labels: tuple[str, ...], size: int = INPUT_SIZE):
        data = json.loads(coco_json.read_text(encoding="utf-8"))
        self.images_dir = images_dir
        self.size = size
        self.label_to_id = {name: i for i, name in enumerate(labels)}
        cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
        self.images = data["images"]
        self.anns_by_img: dict[int, list[dict]] = {img["id"]: [] for img in self.images}
        for ann in data["annotations"]:
            name = cat_id_to_name.get(ann["category_id"])
            if name in self.label_to_id and ann["image_id"] in self.anns_by_img:
                self.anns_by_img[ann["image_id"]].append({"class_id": self.label_to_id[name], "bbox": ann["bbox"]})

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        info = self.images[idx]
        w, h = float(info["width"]), float(info["height"])
        img = Image.open(self.images_dir / info["file_name"]).convert("RGB")
        resized = img.resize((self.size, self.size), Image.BILINEAR)
        pixel_values = torch.from_numpy(np.asarray(resized, np.float32) / 255.0).permute(2, 0, 1)

        class_labels: list[int] = []
        boxes: list[list[float]] = []
        for ann in self.anns_by_img[info["id"]]:
            bx, by, bw, bh = ann["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
            cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
            nw = max(1e-4, min(1.0, bw / w))
            nh = max(1e-4, min(1.0, bh / h))
            class_labels.append(ann["class_id"])
            boxes.append([cx, cy, nw, nh])

        target = {
            "class_labels": torch.tensor(class_labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        }
        return pixel_values, target


def collate_fn(batch):
    pixel_values = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    return pixel_values, labels


class _ExportWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(pixel_values=image)
        return out.logits, out.pred_boxes


def export_layout_onnx(model: torch.nn.Module, out_path: Path, labels: tuple[str, ...], size: int = INPUT_SIZE) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _ExportWrapper(model.cpu().eval()).eval()
    dummy = torch.zeros(1, 3, size, size, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            input_names=["image"],
            output_names=["logits", "boxes"],
            opset_version=17,
            dynamo=False,
        )
    proto = onnx.load(str(out_path))
    for key, value in (("labels", json.dumps(list(labels))), ("input_size", str(size))):
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(proto, str(out_path))


def load_heron_for_turath(base_model: str, labels: tuple[str, ...]) -> AutoModelForObjectDetection:
    """Load Docling Heron (RT-DETRv2) and expand classification heads cleanly from 17 -> 20 classes."""
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}
    # Load original weights first so we can copy all 17 existing class rows into the expanded 20-class head
    src = AutoModelForObjectDetection.from_pretrained(base_model)
    dst = AutoModelForObjectDetection.from_pretrained(
        base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    for name, src_tensor in src_sd.items():
        if name not in dst_sd:
            continue
        dst_tensor = dst_sd[name]
        if dst_tensor.shape == src_tensor.shape:
            dst_sd[name] = src_tensor.clone()
        elif (
            src_tensor.ndim == dst_tensor.ndim
            and src_tensor.shape[1:] == dst_tensor.shape[1:]
            and src_tensor.shape[0] < dst_tensor.shape[0]
        ):
            merged = dst_tensor.clone()
            if "denoising_class_embed" in name:
                # denoising_class_embed has [num_classes + 1] rows where the last row is the no-object token
                n_src = src_tensor.shape[0] - 1
                merged[:n_src] = src_tensor[:n_src]
                merged[-1] = src_tensor[-1]
            else:
                merged[: src_tensor.shape[0]] = src_tensor
                if name.endswith(".bias"):
                    # Focal-loss prior bias (p=0.01 -> logit -4.595) so new classes start quiet instead of p=0.5
                    merged[src_tensor.shape[0] :] = -4.595
            dst_sd[name] = merged
    dst.load_state_dict(dst_sd)
    return dst


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    total = 0.0
    n = 0
    try:
        for pixel_values, labels in loader:
            pixel_values = pixel_values.to(device)
            moved = [{k: v.to(device) for k, v in t.items()} for t in labels]
            loss = model(pixel_values=pixel_values, labels=moved).loss
            total += float(loss.item())
            n += 1
    finally:
        model.train()
    if n == 0:
        raise ValueError("validation loader produced zero batches")
    return total / n


def set_backbone_frozen(model: torch.nn.Module, frozen: bool) -> None:
    for name, param in model.named_parameters():
        if "backbone" in name:
            param.requires_grad = not frozen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune RT-DETRv2 (Docling Heron) for Arabic turath layout.")
    parser.add_argument("--base", default=DEFAULT_BASE_MODEL, help="HF model id or local directory")
    parser.add_argument("--train-coco", type=Path, required=True)
    parser.add_argument("--train-images", type=Path, required=True)
    parser.add_argument("--val-coco", type=Path, required=True)
    parser.add_argument("--val-images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output FP32 layout.onnx path")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2, help="microbatch size (2 fits comfortably in 6 GB VRAM)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    train_ds = CocoLayoutDataset(args.train_coco, args.train_images, TURATH_LAYOUT_LABELS)
    val_ds = CocoLayoutDataset(args.val_coco, args.val_images, TURATH_LAYOUT_LABELS)
    if len(train_ds) == 0:
        raise ValueError(f"training layout dataset is empty: {args.train_coco}")
    if len(val_ds) == 0:
        raise ValueError(f"validation layout dataset is empty: {args.val_coco}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    model = load_heron_for_turath(args.base, TURATH_LAYOUT_LABELS).to(device)
    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr}, {"params": backbone_params, "lr": args.backbone_lr}],
        weight_decay=1e-4,
    )

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"layout train={len(train_ds)}, val={len(val_ds)}, classes={len(TURATH_LAYOUT_LABELS)}, device={device}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        set_backbone_frozen(model, epoch <= args.freeze_backbone_epochs)
        model.train()
        optimizer.zero_grad()
        total = 0.0
        for step, (pixel_values, labels) in enumerate(train_loader, start=1):
            pixel_values = pixel_values.to(device)
            moved = [{k: v.to(device) for k, v in t.items()} for t in labels]
            loss = model(pixel_values=pixel_values, labels=moved).loss
            (loss / args.grad_accum).backward()
            total += float(loss.item())
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        val_loss = evaluate_loss(model, val_loader, device)
        avg_train = total / max(len(train_loader), 1)
        print(f"epoch {epoch:02d}/{args.epochs} ({time.time() - t0:.1f}s): train={avg_train:.3f}, val={val_loss:.3f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_dir = args.out.parent / "hf_best"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(ckpt_dir)
    export_layout_onnx(model, args.out, TURATH_LAYOUT_LABELS)
    print(f"saved {args.out} (best val loss: {best_val:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
