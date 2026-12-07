"""Offline evaluation utilities for mAP@0.5, shelf gap-count accuracy, restock F1, and latency."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from .detector import CLASSES
from .restock import restock


def compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) pred_boxes and (M, 4) gt_boxes."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    x1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    y1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    x2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    y2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute continuous interpolated Average Precision (VOC 2010+ standard)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map50(
    preds_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, list[dict]],
    classes: list[str] = CLASSES,
    iou_thresh: float = 0.5,
) -> tuple[float, dict[str, float]]:
    """Compute mAP@0.5 across all classes and per-class AP@0.5."""
    aps: dict[str, float] = {}
    for cls in classes:
        cls_preds: list[tuple[float, str, list[float]]] = []
        gt_for_cls: dict[str, np.ndarray] = {}
        matched_for_cls: dict[str, np.ndarray] = {}
        total_gt = 0

        for img_name, gts in gt_by_image.items():
            boxes = [g["box"] for g in gts if g["label"] == cls]
            gt_for_cls[img_name] = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
            matched_for_cls[img_name] = np.zeros(len(boxes), dtype=bool)
            total_gt += len(boxes)

            for p in preds_by_image.get(img_name, []):
                if p["label"] == cls:
                    cls_preds.append((float(p.get("score", 1.0)), img_name, p["box"]))

        if total_gt == 0:
            aps[cls] = 1.0 if not cls_preds else 0.0
            continue
        if not cls_preds:
            aps[cls] = 0.0
            continue

        cls_preds.sort(key=lambda x: -x[0])
        tp = np.zeros(len(cls_preds), dtype=np.float32)
        fp = np.zeros(len(cls_preds), dtype=np.float32)

        for i, (_, img_name, box) in enumerate(cls_preds):
            gts = gt_for_cls[img_name]
            if len(gts) == 0:
                fp[i] = 1.0
                continue
            ious = compute_iou_matrix(np.array([box], dtype=np.float32), gts)[0]
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thresh and not matched_for_cls[img_name][best_idx]:
                matched_for_cls[img_name][best_idx] = True
                tp[i] = 1.0
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / total_gt
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps[cls] = average_precision(recalls, precisions)

    mean_ap = float(np.mean(list(aps.values())))
    return mean_ap, aps


def evaluate_detector(
    detect_fn: Callable[[Path], list[dict]],
    data_dir: Path,
    image_names: list[str],
) -> dict:
    """Evaluate a detector function on a subset of images in data_dir."""
    labels = json.loads((data_dir / "labels.json").read_text())
    planogram = json.loads((data_dir / "planogram.json").read_text())

    gt_sub = {n: labels[n] for n in image_names}
    plan_sub = {n: planogram[n] for n in image_names}

    preds_sub: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for n in image_names:
        preds_sub[n] = detect_fn(data_dir / "images" / n)
    elapsed = time.perf_counter() - t0

    map50, per_class_ap = compute_map50(preds_sub, gt_sub)

    shelf_matches = 0
    shelf_total = 0
    for n in image_names:
        for s in plan_sub[n]["shelves"]:
            y1, y2 = s["y1"], s["y2"]
            pred_g = sum(
                1
                for d in preds_sub[n]
                if d["label"] == "gap"
                and float(d.get("score", 1.0)) >= 0.5
                and y1 <= (d["box"][1] + d["box"][3]) / 2.0 < y2
            )
            gt_g = sum(
                1
                for d in gt_sub[n]
                if d["label"] == "gap" and y1 <= (d["box"][1] + d["box"][3]) / 2.0 < y2
            )
            shelf_total += 1
            if pred_g == gt_g:
                shelf_matches += 1

    pred_restock = restock(preds_sub, plan_sub)
    gt_restock = restock(gt_sub, plan_sub)
    restock_exact = pred_restock == gt_restock
    pred_set, gt_set = set(pred_restock), set(gt_restock)
    tp_r = len(pred_set & gt_set)
    prec_r = tp_r / len(pred_set) if pred_set else (1.0 if not gt_set else 0.0)
    rec_r = tp_r / len(gt_set) if gt_set else 1.0
    f1_r = (2 * prec_r * rec_r / (prec_r + rec_r)) if (prec_r + rec_r) > 0 else 0.0

    return {
        "n_images": len(image_names),
        "map50": map50,
        "per_class_ap": per_class_ap,
        "shelf_gap_accuracy": shelf_matches / shelf_total if shelf_total else 0.0,
        "shelf_matches": shelf_matches,
        "shelf_total": shelf_total,
        "restock_exact": restock_exact,
        "restock_f1": f1_r,
        "restock_pred_lines": len(pred_restock),
        "restock_gt_lines": len(gt_restock),
        "total_time_s": elapsed,
        "ms_per_image": 1000.0 * elapsed / len(image_names) if image_names else 0.0,
    }


def main() -> None:
    import argparse
    from .detector import detect

    ap = argparse.ArgumentParser(description="Evaluate detect() on val.txt or train.txt")
    ap.add_argument("--data", type=Path, default=Path("data/shelves"))
    ap.add_argument("--split", choices=["val", "train"], default="val")
    args = ap.parse_args()

    split_file = args.data / f"{args.split}.txt"
    names = [Path(line.strip()).name for line in split_file.read_text().splitlines() if line.strip()]
    res = evaluate_detector(detect, args.data, names)
    print(f"Split: {args.split} ({res['n_images']} images)")
    print(f"mAP@0.5: {res['map50']:.4f}")
    for cls, ap_val in res["per_class_ap"].items():
        print(f"  AP@0.5 {cls:10s}: {ap_val:.4f}")
    print(f"Shelf gap-count accuracy: {res['shelf_gap_accuracy'] * 100:.2f}% ({res['shelf_matches']}/{res['shelf_total']})")
    print(f"Restock line F1: {res['restock_f1']:.4f} (exact match: {res['restock_exact']}, pred={res['restock_pred_lines']}, gt={res['restock_gt_lines']})")
    print(f"Inference time: {res['total_time_s']:.2f}s total ({res['ms_per_image']:.1f} ms/img)")


if __name__ == "__main__":
    main()
