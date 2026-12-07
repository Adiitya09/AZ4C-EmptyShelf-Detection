"""Approach B: torchvision SSDLite with MobileNetV3-Large backbone."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from functools import partial

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteHead, _mobilenet_extractor
from torchvision.transforms import functional as F

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
LABEL_TO_ID = {c: i + 1 for i, c in enumerate(CLASSES)}  # 0 is background
ID_TO_LABEL = {i + 1: c for i, c in enumerate(CLASSES)}
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "ssdlite_mobilenetv3.pt"

_MODEL_CACHE: dict[Path, torch.nn.Module] = {}


def build_ssdlite_model(pretrained_backbone: bool = False) -> torch.nn.Module:
    """Construct SSDLite320 MobileNetV3-Large (non-reduced tail) for 7 shelf classes + background."""
    weights_bb = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    backbone = mobilenet_v3_large(
        weights=weights_bb, progress=False, norm_layer=norm_layer, reduced_tail=False
    )
    backbone = _mobilenet_extractor(backbone, 6, norm_layer)
    size = (320, 320)
    anchor_generator = DefaultBoxGenerator([[2, 3] for _ in range(6)], min_ratio=0.2, max_ratio=0.95)
    out_channels = det_utils.retrieve_out_channels(backbone, size)
    num_anchors = anchor_generator.num_anchors_per_location()
    num_classes = len(CLASSES) + 1
    return SSD(
        backbone,
        anchor_generator,
        size,
        num_classes,
        head=SSDLiteHead(out_channels, num_anchors, num_classes, norm_layer),
        score_thresh=0.05,
        nms_thresh=0.45,
        detections_per_img=100,
        topk_candidates=300,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )


class ShelfDataset(Dataset):
    """PyTorch Dataset for generated shelf images and labels.json."""

    def __init__(self, data_dir: Path, image_names: list[str], augment: bool = False) -> None:
        self.data_dir = Path(data_dir)
        self.image_names = image_names
        self.augment = augment
        self.labels = json.loads((self.data_dir / "labels.json").read_text())

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        name = self.image_names[idx]
        with Image.open(self.data_dir / "images" / name) as im:
            im = im.convert("RGB")
            w, _ = im.size
            img_t = F.to_tensor(im)

        objs = self.labels[name]
        boxes = torch.tensor([o["box"] for o in objs], dtype=torch.float32)
        labels = torch.tensor([LABEL_TO_ID[o["label"]] for o in objs], dtype=torch.int64)

        if self.augment and random.random() < 0.5:
            img_t = torch.flip(img_t, dims=[2])
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = w - x2
            boxes[:, 2] = w - x1

        return img_t, {"boxes": boxes, "labels": labels}


def _collate_fn(batch):
    return tuple(zip(*batch))


def train_ssdlite(
    data_dir: Path = Path("data/shelves"),
    out_weights: Path = DEFAULT_WEIGHTS,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Path:
    """Fine-tune SSDLite MobileNetV3-Large on train.txt and save state_dict weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_names = [Path(l.strip()).name for l in (data_dir / "train.txt").read_text().splitlines() if l.strip()]
    ds = ShelfDataset(data_dir, train_names, augment=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_fn, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ssdlite_model(pretrained_backbone=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_loss = float("inf")
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        t_ep = time.perf_counter()
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_loss += float(loss.item())
        scheduler.step()
        avg_loss = ep_loss / max(1, len(loader))
        dt = time.perf_counter() - t_ep
        print(f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | {dt:.1f}s", flush=True)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), out_weights)

    print(f"Training finished in {time.perf_counter() - t_start:.1f}s; saved {out_weights}", flush=True)
    _MODEL_CACHE.pop(out_weights, None)
    return out_weights


def _load_model(weights_path: Path) -> torch.nn.Module:
    if weights_path not in _MODEL_CACHE:
        model = build_ssdlite_model(pretrained_backbone=False)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _MODEL_CACHE[weights_path] = model
    return _MODEL_CACHE[weights_path]


def detect_ssdlite(image_path: str | Path, weights_path: Path = DEFAULT_WEIGHTS) -> list[dict]:
    """Run SSDLite MobileNetV3-Large inference on a single shelf image."""
    model = _load_model(weights_path)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        img_t = F.to_tensor(im)

    with torch.no_grad():
        out = model([img_t])[0]

    boxes = out["boxes"].cpu().numpy()
    labels = out["labels"].cpu().numpy()
    scores = out["scores"].cpu().numpy()

    detections: list[dict] = []
    for box, lbl_id, score in zip(boxes, labels, scores):
        if lbl_id not in ID_TO_LABEL:
            continue
        x1 = float(np.clip(box[0], 0, w - 1))
        y1 = float(np.clip(box[1], 0, h - 1))
        x2 = float(np.clip(box[2], 0, w))
        y2 = float(np.clip(box[3], 0, h))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            {
                "label": ID_TO_LABEL[int(lbl_id)],
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "score": float(np.clip(score, 0.0, 1.0)),
            }
        )
    return detections
