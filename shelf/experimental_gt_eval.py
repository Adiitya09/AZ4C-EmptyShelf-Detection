"""Manual ground-truth annotation template, visualization & evaluation workflow.

Completely isolated from ``data/shelves/`` and ``shelf/eval.py``. Reuses
``compute_iou_matrix`` and ``compute_map50`` from ``shelf.eval`` without
modifying official assessment modules or claiming metrics on unlabelled images.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .detector import CLASSES, detect
from .eval import compute_iou_matrix, compute_map50
from .experimental_localizer import (
    detect_experimental,
    draw_experimental_overlay,
    load_upright_image,
    raw_box_to_upright,
    run_experimental_detection,
)
from .external_eval import EXTERNAL_CATEGORIES, discover_external_images
from .visualize import (
    DEFAULT_PRODUCT_COLOR,
    GAP_COLOR,
    GAP_FILL_RGBA,
    PRODUCT_COLORS,
    _draw_dashed_rect,
    _draw_label_badge,
    _load_font,
)

DEFAULT_GT_FILE = Path("data/external_test_gt/annotations.json")
DEFAULT_GT_OUTPUT = Path("output/external_test_gt")
ALLOWED_GT_LABELS = [*CLASSES, "product"]
PRODUCT_VS_GAP_CLASSES = ["product", "gap"]
VALID_LABEL_MODES = ("generic_product", "auto", "synthetic_classes")


def init_annotation_template(
    external_dir: Path,
    out_json: Path,
    per_category: int = 5,
) -> Path:
    """Create a blank manual annotation JSON template across external categories."""
    discovered = discover_external_images(external_dir)
    by_cat: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for img_path, cat, rel in discovered:
        by_cat[cat].append((img_path, rel))

    images_block: dict[str, dict] = {}
    for cat in (*EXTERNAL_CATEGORIES, *(c for c in by_cat if c not in EXTERNAL_CATEGORIES)):
        for img_path, rel in by_cat.get(cat, [])[:per_category]:
            images_block[rel.as_posix()] = {
                "image_path": img_path.as_posix(),
                "category": cat,
                "review_status": "unreviewed",
                "annotations": [],
            }

    payload = {
        "schema_version": "1.0",
        "classes": CLASSES,
        "optional_generic_product_label": "product",
        "instructions": (
            "Populate 'annotations' for each image with dicts of the form "
            "{'label': <class in classes or 'product'>, 'box': [x1, y1, x2, y2]} "
            "in EXIF-upright pixel coordinates, and mark review_status='reviewed'. "
            "See docs/ANNOTATION_GUIDE.md."
        ),
        "images": images_block,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_json


def _load_ground_truth(
    gt_path: Path, external_dir: Path
) -> tuple[dict[str, Path], dict[str, str], dict[str, list[dict]], dict[str, str], list[str]]:
    """Parse manual ground-truth JSON into paths, categories, boxes, review statuses, and warnings."""
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground-truth annotation file not found: {gt_path}")
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    entries = raw.get("images", raw)
    if not isinstance(entries, dict):
        raise ValueError("Ground-truth JSON must map image keys to annotation objects or box lists.")

    image_paths: dict[str, Path] = {}
    categories: dict[str, str] = {}
    gt_boxes: dict[str, list[dict]] = {}
    review_statuses: dict[str, str] = {}
    warnings: list[str] = []

    for key, val in entries.items():
        if isinstance(val, list):
            anns = val
            cat = Path(key).parts[0] if len(Path(key).parts) > 1 else "uncategorized"
            img_p = external_dir / key
            rev_status = "unreviewed"
        elif isinstance(val, dict):
            anns = val.get("annotations", [])
            cat = str(
                val.get("category")
                or (Path(key).parts[0] if len(Path(key).parts) > 1 else "uncategorized")
            )
            img_p = Path(val["image_path"]) if val.get("image_path") else (external_dir / key)
            if not img_p.is_file() and (external_dir / key).is_file():
                img_p = external_dir / key
            rev_status = "reviewed" if val.get("review_status") == "reviewed" else "unreviewed"
        else:
            raise ValueError(f"Invalid annotation entry for '{key}'.")

        clean_anns: list[dict] = []
        for idx, ann in enumerate(anns):
            lbl = ann.get("label")
            box = ann.get("box")
            if lbl not in ALLOWED_GT_LABELS:
                warnings.append(f"{key}[{idx}]: ignored unsupported label '{lbl}'")
                continue
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                warnings.append(f"{key}[{idx}]: invalid box '{box}'")
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            if x1 >= x2 or y1 >= y2:
                warnings.append(f"{key}[{idx}]: non-positive box area {[x1, y1, x2, y2]}")
                continue
            clean_anns.append({"label": lbl, "box": [x1, y1, x2, y2]})

        image_paths[key] = img_p
        categories[key] = cat
        gt_boxes[key] = clean_anns
        review_statuses[key] = rev_status

    return image_paths, categories, gt_boxes, review_statuses, warnings


def _filter_reviewed(
    gt_path: Path,
    image_paths: dict[str, Path],
    categories: dict[str, str],
    gt_boxes: dict[str, list[dict]],
    review_statuses: dict[str, str],
) -> tuple[dict[str, Path], dict[str, str], dict[str, list[dict]], dict]:
    """Filter entries to review_status=='reviewed' and enforce non-empty reviewed set."""
    reviewed_keys = [k for k, st in review_statuses.items() if st == "reviewed"]
    total_images = len(image_paths)
    reviewed_count = len(reviewed_keys)
    unreviewed_count = total_images - reviewed_count
    reviewed_zero_box = sum(1 for k in reviewed_keys if len(gt_boxes[k]) == 0)

    if reviewed_count == 0:
        raise ValueError(
            f"No reviewed images found in '{gt_path}' "
            f"(total_images={total_images}, reviewed_images=0, unreviewed_images={unreviewed_count}). "
            "Annotate and save at least one image via 'python -m shelf.annotate_gt --serve' "
            "so its review_status is 'reviewed' before running evaluation."
        )

    counts = {
        "total_images": total_images,
        "reviewed_images": reviewed_count,
        "unreviewed_images": unreviewed_count,
        "reviewed_zero_box_images": reviewed_zero_box,
    }
    return (
        {k: image_paths[k] for k in reviewed_keys},
        {k: categories[k] for k in reviewed_keys},
        {k: gt_boxes[k] for k in reviewed_keys},
        counts,
    )


def _to_product_vs_gap(boxes_by_image: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Collapse all product classes into 'product' while keeping 'gap' separate."""
    mapped: dict[str, list[dict]] = {}
    for k, items in boxes_by_image.items():
        out_items: list[dict] = []
        for item in items:
            lbl = "gap" if item["label"] == "gap" else "product"
            copied = dict(item)
            copied["label"] = lbl
            out_items.append(copied)
        mapped[k] = out_items
    return mapped


def _align_raw_preds_to_upright(preds: list[dict], img_path: Path) -> list[dict]:
    """Map raw-pixel baseline predictions into EXIF-upright pixel coordinates when needed."""
    _, geom = load_upright_image(img_path)
    orientation = int(geom["exif_orientation"])
    if orientation == 1:
        return preds
    raw_size = geom["raw_size"]
    aligned: list[dict] = []
    for p in preds:
        copied = dict(p)
        copied["box"] = raw_box_to_upright(p["box"], orientation, raw_size)
        aligned.append(copied)
    return aligned


def compute_detection_prf1(
    preds_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, list[dict]],
    classes: list[str] = CLASSES,
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> dict:
    """Compute greedy 1-to-1 matched Precision, Recall, and F1 per class and overall."""
    per_class_counts: dict[str, dict[str, int]] = {
        cls: {"tp": 0, "fp": 0, "fn": 0} for cls in classes
    }

    for img_key, gts in gt_by_image.items():
        preds = [
            p for p in preds_by_image.get(img_key, [])
            if float(p.get("score", 1.0)) >= score_thresh
        ]
        for cls in classes:
            cls_gts = np.array([g["box"] for g in gts if g["label"] == cls], dtype=np.float32)
            cls_preds = sorted(
                (p for p in preds if p["label"] == cls),
                key=lambda d: -float(d.get("score", 1.0)),
            )
            matched = np.zeros(len(cls_gts), dtype=bool)
            tp = 0
            fp = 0
            for p in cls_preds:
                if len(cls_gts) == 0:
                    fp += 1
                    continue
                ious = compute_iou_matrix(np.array([p["box"]], dtype=np.float32), cls_gts)[0]
                best_idx = int(np.argmax(ious))
                if ious[best_idx] >= iou_thresh and not matched[best_idx]:
                    matched[best_idx] = True
                    tp += 1
                else:
                    fp += 1
            fn = int(len(cls_gts) - np.sum(matched))
            per_class_counts[cls]["tp"] += tp
            per_class_counts[cls]["fp"] += fp
            per_class_counts[cls]["fn"] += fn

    def _prf(tp: int, fp: int, fn: int) -> dict:
        prec = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = tp / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    per_class = {cls: _prf(**counts) for cls, counts in per_class_counts.items()}
    tot_tp = sum(c["tp"] for c in per_class_counts.values())
    tot_fp = sum(c["fp"] for c in per_class_counts.values())
    tot_fn = sum(c["fn"] for c in per_class_counts.values())

    prod_tp = sum(per_class_counts[c]["tp"] for c in classes if c != "gap")
    prod_fp = sum(per_class_counts[c]["fp"] for c in classes if c != "gap")
    prod_fn = sum(per_class_counts[c]["fn"] for c in classes if c != "gap")

    return {
        "overall": _prf(tot_tp, tot_fp, tot_fn),
        "products_aggregate": _prf(prod_tp, prod_fp, prod_fn),
        "gap": per_class["gap"] if "gap" in per_class else _prf(0, 0, 0),
        "per_class": per_class,
    }


def _evaluate_predictions_dict(
    preds_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, list[dict]],
    categories: dict[str, str],
    score_thresh: float,
    iou_thresh: float,
    label_mode: str = "auto",
) -> dict:
    """Compute strict and product-vs-gap metrics for already-computed predictions."""
    if label_mode not in VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode '{label_mode}'. Choose one of {VALID_LABEL_MODES}.")

    if label_mode == "generic_product":
        eval_gt = _to_product_vs_gap(gt_by_image)
        eval_preds = _to_product_vs_gap(preds_by_image)
        eval_classes = PRODUCT_VS_GAP_CLASSES
    else:
        eval_gt = gt_by_image
        eval_preds = preds_by_image
        has_generic_product = any(
            g["label"] == "product" for gts in eval_gt.values() for g in gts
        ) or any(
            p["label"] == "product" for ps in eval_preds.values() for p in ps
        )
        eval_classes = ALLOWED_GT_LABELS if has_generic_product else CLASSES

    map50, per_class_ap = compute_map50(
        eval_preds, eval_gt, classes=eval_classes, iou_thresh=iou_thresh
    )
    present_classes = [
        cls for cls in eval_classes if any(g["label"] == cls for gts in eval_gt.values() for g in gts)
    ]
    present_map50 = (
        round(float(np.mean([per_class_ap[c] for c in present_classes])), 4) if present_classes else None
    )
    prf1 = compute_detection_prf1(
        eval_preds, eval_gt, classes=eval_classes, score_thresh=score_thresh, iou_thresh=iou_thresh
    )

    # Class-agnostic Product vs. Gap metrics (crucial when real SKUs are labelled 'product')
    gt_pvg = _to_product_vs_gap(gt_by_image)
    pred_pvg = _to_product_vs_gap(preds_by_image)
    pvg_map, pvg_aps = compute_map50(
        pred_pvg, gt_pvg, classes=PRODUCT_VS_GAP_CLASSES, iou_thresh=iou_thresh
    )
    pvg_present = [
        cls for cls in PRODUCT_VS_GAP_CLASSES if any(g["label"] == cls for gts in gt_pvg.values() for g in gts)
    ]
    pvg_present_map = (
        round(float(np.mean([pvg_aps[c] for c in pvg_present])), 4) if pvg_present else None
    )
    pvg_prf1 = compute_detection_prf1(
        pred_pvg, gt_pvg, classes=PRODUCT_VS_GAP_CLASSES, score_thresh=score_thresh, iou_thresh=iou_thresh
    )

    by_category: dict[str, dict] = {}
    for cat in sorted(set(categories.values())):
        keys = [k for k, c in categories.items() if c == cat]
        sub_gt = {k: eval_gt[k] for k in keys}
        sub_pred = {k: eval_preds[k] for k in keys}
        sub_present = [
            cls for cls in eval_classes if any(g["label"] == cls for gts in sub_gt.values() for g in gts)
        ]
        _, sub_aps = compute_map50(sub_pred, sub_gt, classes=eval_classes, iou_thresh=iou_thresh)
        sub_map = round(float(np.mean([sub_aps[c] for c in sub_present])), 4) if sub_present else None
        sub_prf1 = compute_detection_prf1(
            sub_pred, sub_gt, classes=eval_classes, score_thresh=score_thresh, iou_thresh=iou_thresh
        )

        sub_gt_pvg = {k: gt_pvg[k] for k in keys}
        sub_pred_pvg = {k: pred_pvg[k] for k in keys}
        sub_pvg_present = [
            cls for cls in PRODUCT_VS_GAP_CLASSES if any(g["label"] == cls for gts in sub_gt_pvg.values() for g in gts)
        ]
        _, sub_pvg_aps = compute_map50(
            sub_pred_pvg, sub_gt_pvg, classes=PRODUCT_VS_GAP_CLASSES, iou_thresh=iou_thresh
        )
        sub_pvg_map = (
            round(float(np.mean([sub_pvg_aps[c] for c in sub_pvg_present])), 4) if sub_pvg_present else None
        )
        sub_pvg_prf1 = compute_detection_prf1(
            sub_pred_pvg, sub_gt_pvg, classes=PRODUCT_VS_GAP_CLASSES, score_thresh=score_thresh, iou_thresh=iou_thresh
        )

        by_category[cat] = {
            "images": len(keys),
            "reviewed_zero_box_images": sum(1 for k in keys if len(sub_gt[k]) == 0),
            "gt_boxes": sum(len(v) for v in sub_gt.values()),
            "map50_present_classes": sub_map,
            "overall": sub_prf1["overall"],
            "products_aggregate": sub_prf1["products_aggregate"],
            "gap": sub_prf1["gap"],
            "product_vs_gap": {
                "map50_present": sub_pvg_map,
                **sub_pvg_prf1,
            },
        }

    return {
        "map50_all_classes": round(map50, 4),
        "map50_present_classes": present_map50,
        "present_classes": present_classes,
        "per_class_ap50": {k: round(v, 4) for k, v in per_class_ap.items()},
        **prf1,
        "product_vs_gap": {
            "map50_all": round(pvg_map, 4),
            "map50_present": pvg_present_map,
            "per_class_ap50": {k: round(v, 4) for k, v in pvg_aps.items()},
            **pvg_prf1,
        },
        "by_category": by_category,
    }


def evaluate_against_ground_truth(
    gt_path: Path,
    external_dir: Path = Path("data/external_test"),
    detector_name: str = "experimental",
    label_mode: str = "generic_product",
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
    detect_fn_override: Callable[[str | Path], list[dict]] | None = None,
) -> dict:
    """Evaluate a detector on reviewed manually annotated external images."""
    if label_mode not in VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode '{label_mode}'. Choose one of {VALID_LABEL_MODES}.")
    image_paths, categories, gt_by_image, review_statuses, warnings = _load_ground_truth(
        gt_path, external_dir
    )
    rev_paths, rev_cats, rev_gt, counts = _filter_reviewed(
        gt_path, image_paths, categories, gt_by_image, review_statuses
    )
    total_gt_boxes = sum(len(v) for v in rev_gt.values())

    if detect_fn_override is not None:
        detect_fn = detect_fn_override
    elif detector_name == "experimental":
        def detect_fn(p: str | Path) -> list[dict]:
            return detect_experimental(p, label_mode=label_mode)
    elif detector_name == "baseline":
        detect_fn = detect
    else:
        raise ValueError(f"Unsupported detector '{detector_name}'. Choose 'experimental' or 'baseline'.")

    preds_by_image: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for key, img_p in rev_paths.items():
        raw_preds = detect_fn(img_p)
        if detector_name == "baseline" and detect_fn_override is None:
            preds_by_image[key] = _align_raw_preds_to_upright(raw_preds, img_p)
        else:
            preds_by_image[key] = raw_preds
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    eval_label_mode = label_mode if detector_name == "experimental" else "auto"
    metrics = _evaluate_predictions_dict(
        preds_by_image,
        rev_gt,
        rev_cats,
        score_thresh=score_thresh,
        iou_thresh=iou_thresh,
        label_mode=eval_label_mode,
    )

    return {
        "evaluation_mode": "manual_ground_truth",
        "status": "evaluated",
        "detector": detector_name,
        "label_mode": label_mode if detector_name == "experimental" else "synthetic_classes",
        "gt_file": str(gt_path),
        "score_thresh": score_thresh,
        "iou_thresh": iou_thresh,
        **counts,
        "total_gt_boxes": total_gt_boxes,
        "avg_ms_per_image": round(elapsed_ms / max(1, len(rev_gt)), 2),
        "warnings": warnings,
        **metrics,
    }


def _draw_gt_overlay(img_path: Path, anns: list[dict], out_path: Path, title_prefix: str = "GT") -> Path:
    """Render an EXIF-upright image with ground-truth boxes and return saved path."""
    with Image.open(img_path) as im:
        base = ImageOps.exif_transpose(im).convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w_img, h_img = base.size
    font = _load_font(size=max(11, w_img // 140))

    n_prod = 0
    n_gap = 0
    for ann in anns:
        lbl = ann["label"]
        x1, y1, x2, y2 = ann["box"]
        if lbl == "gap":
            n_gap += 1
            draw.rectangle([x1, y1, x2, y2], fill=GAP_FILL_RGBA)
            _draw_dashed_rect(draw, (x1, y1, x2, y2), (*GAP_COLOR, 255), width=max(2, w_img // 350))
            _draw_label_badge(draw, "GT:gap", (x1, y1, x2, y2), GAP_COLOR, font, base.size)
        else:
            n_prod += 1
            color = (16, 185, 129) if lbl == "product" else PRODUCT_COLORS.get(lbl, DEFAULT_PRODUCT_COLOR)
            draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=max(2, w_img // 380))
            _draw_label_badge(draw, f"GT:{lbl}", (x1, y1, x2, y2), color, font, base.size)

    banner = f"{title_prefix} | Products: {n_prod} | Gaps: {n_gap} | Total GT: {len(anns)}"
    banner_font = _load_font(size=max(13, w_img // 95))
    bbox = draw.textbbox((0, 0), banner, font=banner_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([8, 8, min(w_img - 8, 22 + tw), 18 + th], fill=(6, 78, 59, 225))
    draw.text((15, 12), banner, fill=(255, 255, 255, 255), font=banner_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_path)
    return out_path


def visualize_ground_truth(
    gt_path: Path,
    external_dir: Path = Path("data/external_test"),
    output_dir: Path = DEFAULT_GT_OUTPUT,
) -> dict:
    """Render EXIF-upright GT preview overlays and validate bounding-box coordinates."""
    image_paths, categories, gt_by_image, review_statuses, warnings = _load_ground_truth(
        gt_path, external_dir
    )
    preview_root = output_dir / "gt_preview"
    preview_root.mkdir(parents=True, exist_ok=True)

    rendered: list[dict] = []
    for key, img_p in image_paths.items():
        anns = gt_by_image[key]
        _, geom = load_upright_image(img_p)
        uw, uh = geom["upright_size"]
        for idx, ann in enumerate(anns):
            x1, y1, x2, y2 = ann["box"]
            if x1 < 0 or y1 < 0 or x2 > uw or y2 > uh:
                warnings.append(
                    f"{key}[{idx}]: box {[x1, y1, x2, y2]} exceeds upright bounds {(uw, uh)}"
                )
        out_img = preview_root / Path(key).parent / f"{Path(key).stem}_gt.png"
        _draw_gt_overlay(img_p, anns, out_img, title_prefix=f"GT ({review_statuses[key]})")
        rendered.append({
            "key": key,
            "category": categories[key],
            "review_status": review_statuses[key],
            "gt_count": len(anns),
            "preview_path": str(out_img),
        })

    reviewed_count = sum(1 for r in rendered if r["review_status"] == "reviewed")
    reviewed_zero = sum(
        1 for r in rendered if r["review_status"] == "reviewed" and r["gt_count"] == 0
    )
    summary = {
        "gt_file": str(gt_path),
        "total_images": len(rendered),
        "reviewed_images": reviewed_count,
        "unreviewed_images": len(rendered) - reviewed_count,
        "reviewed_zero_box_images": reviewed_zero,
        "labelled_images": sum(1 for r in rendered if r["gt_count"] > 0),
        "total_gt_boxes": sum(r["gt_count"] for r in rendered),
        "warnings": warnings,
        "previews": rendered,
    }
    (output_dir / "gt_preview_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _draw_upright_annotated_panel(
    img_path: Path, preds: list[dict], out_path: Path, title_prefix: str
) -> Path:
    """Draw upright panel for baseline (aligned) detections."""
    with Image.open(img_path) as im:
        base = ImageOps.exif_transpose(im).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w_img, _ = base.size
    font = _load_font(size=max(11, w_img // 140))

    for det in preds:
        if det["label"] == "gap":
            continue
        x1, y1, x2, y2 = det["box"]
        color = PRODUCT_COLORS.get(det["label"], DEFAULT_PRODUCT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=max(2, w_img // 400))
        _draw_label_badge(draw, f"{det['label']} {det['score']:.2f}", (x1, y1, x2, y2), color, font, base.size)

    for det in preds:
        if det["label"] != "gap":
            continue
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], fill=GAP_FILL_RGBA)
        _draw_dashed_rect(draw, (x1, y1, x2, y2), (*GAP_COLOR, 255), width=max(2, w_img // 350))
        _draw_label_badge(draw, f"GAP {det['score']:.2f}", (x1, y1, x2, y2), GAP_COLOR, font, base.size)

    n_prod = sum(1 for d in preds if d["label"] != "gap")
    n_gap = sum(1 for d in preds if d["label"] == "gap")
    banner = f"{title_prefix} | Prod: {n_prod} | Gaps: {n_gap}"
    banner_font = _load_font(size=max(13, w_img // 95))
    bbox = draw.textbbox((0, 0), banner, font=banner_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([8, 8, min(w_img - 8, 22 + tw), 18 + th], fill=(17, 24, 39, 220))
    draw.text((15, 12), banner, fill=(255, 255, 255, 255), font=banner_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_path)
    return out_path


def _make_gt_triplet(gt_p: Path, base_p: Path, exp_p: Path, out_path: Path, max_panel_w: int = 600) -> Path:
    """Assemble GT | Baseline | Experimental comparison image."""
    with Image.open(gt_p) as g_im, Image.open(base_p) as b_im, Image.open(exp_p) as e_im:
        def _fit(im: Image.Image) -> Image.Image:
            if im.width > max_panel_w:
                nh = max(1, int(round(im.height * (max_panel_w / float(im.width)))))
                return im.resize((max_panel_w, nh), Image.Resampling.BILINEAR)
            return im.copy()

        panels = [_fit(g_im.convert("RGB")), _fit(b_im.convert("RGB")), _fit(e_im.convert("RGB"))]

    pad = 10
    header_h = 28
    w = sum(p.width for p in panels) + pad * 4
    h = max(p.height for p in panels) + header_h + pad * 2
    canvas = Image.new("RGB", (w, h), (24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(size=14)
    titles = [
        ("Manual Ground Truth", (52, 211, 153)),
        ("Baseline (EXIF-aligned)", (248, 113, 113)),
        ("Experimental Localizer", (34, 211, 238)),
    ]
    x = pad
    for panel, (title, color) in zip(panels, titles):
        draw.text((x, 6), title, fill=color, font=font)
        canvas.paste(panel, (x, header_h + pad // 2))
        x += panel.width + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def compare_baseline_vs_experimental_gt(
    gt_path: Path,
    external_dir: Path = Path("data/external_test"),
    output_dir: Path = DEFAULT_GT_OUTPUT,
    label_mode: str = "generic_product",
    score_thresh: float = 0.5,
    iou_thresh: float = 0.5,
    save_visuals: bool = True,
) -> dict:
    """Evaluate and compare Baseline vs. Experimental predictions against reviewed manual GT."""
    if label_mode not in VALID_LABEL_MODES:
        raise ValueError(f"Unsupported label_mode '{label_mode}'. Choose one of {VALID_LABEL_MODES}.")
    image_paths, categories, gt_by_image, review_statuses, warnings = _load_ground_truth(
        gt_path, external_dir
    )
    rev_paths, rev_cats, rev_gt, counts = _filter_reviewed(
        gt_path, image_paths, categories, gt_by_image, review_statuses
    )
    total_gt_boxes = sum(len(v) for v in rev_gt.values())
    output_dir.mkdir(parents=True, exist_ok=True)

    base_preds: dict[str, list[dict]] = {}
    exp_preds: dict[str, list[dict]] = {}
    exp_results: dict[str, dict] = {}

    t0 = time.perf_counter()
    for key, img_p in rev_paths.items():
        base_preds[key] = _align_raw_preds_to_upright(detect(img_p), img_p)
    base_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for key, img_p in rev_paths.items():
        er = run_experimental_detection(img_p, label_mode=label_mode)
        exp_results[key] = er
        exp_preds[key] = er["detections"]
    exp_ms = (time.perf_counter() - t1) * 1000.0

    base_eval = _evaluate_predictions_dict(
        base_preds, rev_gt, rev_cats, score_thresh=score_thresh, iou_thresh=iou_thresh, label_mode="auto"
    )
    exp_eval = _evaluate_predictions_dict(
        exp_preds, rev_gt, rev_cats, score_thresh=score_thresh, iou_thresh=iou_thresh, label_mode=label_mode
    )

    visual_paths: list[dict] = []
    if save_visuals:
        tmp_panels = output_dir / "_tmp_panels"
        viz_root = output_dir / "visualizations"
        for key, img_p in rev_paths.items():
            gt_p = tmp_panels / "gt" / f"{Path(key).stem}.png"
            b_p = tmp_panels / "base" / f"{Path(key).stem}.png"
            e_p = tmp_panels / "exp" / f"{Path(key).stem}.png"
            _draw_gt_overlay(img_p, rev_gt[key], gt_p, title_prefix="GT (reviewed)")
            _draw_upright_annotated_panel(img_p, base_preds[key], b_p, "Baseline")
            draw_experimental_overlay(img_p, exp_results[key], e_p)
            trip_p = viz_root / Path(key).parent / f"{Path(key).stem}_gt_compare.png"
            _make_gt_triplet(gt_p, b_p, e_p, trip_p)
            visual_paths.append({
                "key": key,
                "category": rev_cats[key],
                "gt_boxes": len(rev_gt[key]),
                "visual_rel_path": trip_p.relative_to(output_dir).as_posix(),
            })
        if tmp_panels.exists():
            import shutil
            shutil.rmtree(tmp_panels, ignore_errors=True)

    n_imgs = max(1, len(rev_gt))
    comparison = {
        "evaluation_mode": "manual_ground_truth_comparison",
        "status": "evaluated",
        "gt_file": str(gt_path),
        "experimental_label_mode": label_mode,
        "score_thresh": score_thresh,
        "iou_thresh": iou_thresh,
        **counts,
        "labelled_images": sum(1 for v in rev_gt.values() if v),
        "total_gt_boxes": total_gt_boxes,
        "warnings": warnings,
        "baseline": {
            "avg_ms_per_image": round(base_ms / n_imgs, 2),
            **base_eval,
        },
        "experimental": {
            "avg_ms_per_image": round(exp_ms / n_imgs, 2),
            **exp_eval,
        },
        "visualizations": visual_paths,
    }

    # Write CSV comparison table (overall + per-category rows for both detectors)
    csv_path = output_dir / "gt_comparison.csv"
    csv_fields = [
        "scope", "detector", "images", "gt_boxes", "tp", "fp", "fn",
        "precision", "recall", "f1", "map50_present",
        "pvg_tp", "pvg_fp", "pvg_fn", "pvg_precision", "pvg_recall", "pvg_f1", "pvg_map50",
        "avg_ms_per_image",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for det_label, ev in (("baseline", comparison["baseline"]), ("experimental", comparison["experimental"])):
            ov = ev["overall"]
            pvg = ev["product_vs_gap"]["overall"]
            writer.writerow({
                "scope": "overall",
                "detector": det_label,
                "images": comparison["total_images"],
                "gt_boxes": comparison["total_gt_boxes"],
                "tp": ov["tp"], "fp": ov["fp"], "fn": ov["fn"],
                "precision": ov["precision"], "recall": ov["recall"], "f1": ov["f1"],
                "map50_present": ev["map50_present_classes"],
                "pvg_tp": pvg["tp"], "pvg_fp": pvg["fp"], "pvg_fn": pvg["fn"],
                "pvg_precision": pvg["precision"], "pvg_recall": pvg["recall"], "pvg_f1": pvg["f1"],
                "pvg_map50": ev["product_vs_gap"]["map50_present"],
                "avg_ms_per_image": ev["avg_ms_per_image"],
            })
            for cat, cstat in ev["by_category"].items():
                cov = cstat["overall"]
                cpvg = cstat["product_vs_gap"]["overall"]
                writer.writerow({
                    "scope": f"category:{cat}",
                    "detector": det_label,
                    "images": cstat["images"],
                    "gt_boxes": cstat["gt_boxes"],
                    "tp": cov["tp"], "fp": cov["fp"], "fn": cov["fn"],
                    "precision": cov["precision"], "recall": cov["recall"], "f1": cov["f1"],
                    "map50_present": cstat["map50_present_classes"],
                    "pvg_tp": cpvg["tp"], "pvg_fp": cpvg["fp"], "pvg_fn": cpvg["fn"],
                    "pvg_precision": cpvg["precision"], "pvg_recall": cpvg["recall"], "pvg_f1": cpvg["f1"],
                    "pvg_map50": cstat["product_vs_gap"]["map50_present"],
                    "avg_ms_per_image": "",
                })

    (output_dir / "gt_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    (output_dir / "gt_comparison_report.md").write_text(_render_comparison_markdown(comparison), encoding="utf-8")
    return comparison


def _fmt_opt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _render_gt_markdown(res: dict) -> str:
    if res.get("status") != "evaluated":
        return f"# External Ground-Truth Evaluation\n\n**Status:** `{res.get('status')}`\n\n{res.get('message', '')}\n"
    ov = res["overall"]
    pvg = res["product_vs_gap"]
    lines = [
        "# External Manual Ground-Truth Evaluation Report",
        "",
        f"- **Detector:** `{res['detector']}` (label mode: `{res.get('label_mode', 'generic_product')}`)",
        f"- **Ground-Truth File:** `{res['gt_file']}`",
        f"- **Total / Reviewed / Unreviewed / Reviewed (0-box):** "
        f"`{res['total_images']}` / `{res['reviewed_images']}` / `{res['unreviewed_images']}` / `{res['reviewed_zero_box_images']}`",
        f"- **Total GT Boxes:** `{res['total_gt_boxes']}`",
        f"- **Thresholds:** `score >= {res['score_thresh']}`, `IoU >= {res['iou_thresh']}`",
        f"- **Avg Inference Latency:** `{res['avg_ms_per_image']} ms/image`",
        "",
        "## Overall Metrics (Strict Class Match)",
        f"- **Precision:** `{ov['precision']:.4f}` (`TP={ov['tp']}, FP={ov['fp']}`)",
        f"- **Recall:** `{ov['recall']:.4f}` (`FN={ov['fn']}`)",
        f"- **F1-Score:** `{ov['f1']:.4f}`",
        f"- **mAP@0.5 (present GT classes):** `{_fmt_opt(res['map50_present_classes'])}`",
        f"- **mAP@0.5 (all classes):** `{res['map50_all_classes']:.4f}`",
        "",
        "## Class-Agnostic Product vs. Gap Metrics",
        f"- **Overall Precision / Recall / F1:** `{pvg['overall']['precision']:.4f}` / `{pvg['overall']['recall']:.4f}` / `{pvg['overall']['f1']:.4f}`",
        f"- **mAP@0.5 (Product vs. Gap):** `{_fmt_opt(pvg['map50_present'])}`",
        "",
        "## Category-Wise Results",
        "",
        "| Category | Reviewed | 0-Box | GT Boxes | Precision | Recall | F1 | mAP@0.5 (present) | PvG F1 | PvG mAP@0.5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, cstat in res["by_category"].items():
        cov = cstat["overall"]
        cpvg = cstat["product_vs_gap"]
        lines.append(
            f"| {cat} | {cstat['images']} | {cstat['reviewed_zero_box_images']} | {cstat['gt_boxes']} | "
            f"{cov['precision']:.4f} | {cov['recall']:.4f} | {cov['f1']:.4f} | "
            f"{_fmt_opt(cstat['map50_present_classes'])} | "
            f"{cpvg['overall']['f1']:.4f} | {_fmt_opt(cpvg['map50_present'])} |"
        )
    return "\n".join(lines) + "\n"


def _render_comparison_markdown(cmp_res: dict) -> str:
    b = cmp_res["baseline"]
    e = cmp_res["experimental"]
    lines = [
        "# Baseline vs. Experimental Ground-Truth Evaluation Report",
        "",
        f"- **Ground-Truth File:** `{cmp_res['gt_file']}`",
        f"- **Experimental Label Mode:** `{cmp_res['experimental_label_mode']}`",
        f"- **Total / Reviewed / Unreviewed / Reviewed (0-box):** "
        f"`{cmp_res['total_images']}` / `{cmp_res['reviewed_images']}` / `{cmp_res['unreviewed_images']}` / `{cmp_res['reviewed_zero_box_images']}`",
        f"- **GT Boxes Evaluated:** `{cmp_res['total_gt_boxes']}`",
        f"- **Thresholds:** `score >= {cmp_res['score_thresh']}`, `IoU >= {cmp_res['iou_thresh']}`",
        "",
        "## Overall Comparison (Strict Class Match)",
        "",
        "| Detector | TP | FP | FN | Precision | Recall | F1 | mAP@0.5 (present) | Avg ms/img |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, d in (("Baseline (EXIF-aligned)", b), ("Experimental Localizer", e)):
        ov = d["overall"]
        lines.append(
            f"| {name} | {ov['tp']} | {ov['fp']} | {ov['fn']} | "
            f"{ov['precision']:.4f} | {ov['recall']:.4f} | {ov['f1']:.4f} | "
            f"{_fmt_opt(d['map50_present_classes'])} | {d['avg_ms_per_image']} |"
        )

    lines.extend([
        "",
        "## Overall Comparison (Class-Agnostic Product vs. Gap)",
        "",
        "| Detector | TP | FP | FN | Precision | Recall | F1 | Gap F1 | mAP@0.5 (PvG) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, d in (("Baseline (EXIF-aligned)", b), ("Experimental Localizer", e)):
        pvg = d["product_vs_gap"]["overall"]
        gf1 = d["product_vs_gap"]["gap"]["f1"]
        lines.append(
            f"| {name} | {pvg['tp']} | {pvg['fp']} | {pvg['fn']} | "
            f"{pvg['precision']:.4f} | {pvg['recall']:.4f} | {pvg['f1']:.4f} | "
            f"{gf1:.4f} | {_fmt_opt(d['product_vs_gap']['map50_present'])} |"
        )

    lines.extend([
        "",
        "## Category-Wise Comparison",
        "",
        "| Category | Reviewed | 0-Box | GT Boxes | Base F1 | Base mAP@0.5 | Base PvG F1 | Exp F1 | Exp mAP@0.5 | Exp PvG F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat in sorted(b["by_category"].keys()):
        bc = b["by_category"][cat]
        ec = e["by_category"][cat]
        lines.append(
            f"| {cat} | {bc['images']} | {bc['reviewed_zero_box_images']} | {bc['gt_boxes']} | "
            f"{bc['overall']['f1']:.4f} | {_fmt_opt(bc['map50_present_classes'])} | {bc['product_vs_gap']['overall']['f1']:.4f} | "
            f"{ec['overall']['f1']:.4f} | {_fmt_opt(ec['map50_present_classes'])} | {ec['product_vs_gap']['overall']['f1']:.4f} |"
        )

    if cmp_res.get("visualizations"):
        lines.extend(["", "## Visual Comparisons (GT | Baseline | Experimental)", ""])
        for v in cmp_res["visualizations"]:
            lines.append(f"- `{v['key']}` ({v['category']}, GT boxes={v['gt_boxes']}): ![{v['key']}]({v['visual_rel_path']})")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="External ground-truth template generator, visualizer, and Precision/Recall/F1/mAP@0.5 evaluator."
    )
    parser.add_argument("--external-dir", type=Path, default=Path("data/external_test"))
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_GT_OUTPUT)
    parser.add_argument(
        "--init-template",
        action="store_true",
        help="Generate an empty manual annotation template JSON from external_dir and exit.",
    )
    parser.add_argument(
        "--visualize-gt",
        action="store_true",
        help="Render EXIF-upright GT preview images with boxes and validate coordinates.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare baseline vs experimental predictions against identical reviewed ground truth.",
    )
    parser.add_argument("--per-category", type=int, default=5)
    parser.add_argument("--detector", choices=["experimental", "baseline"], default="experimental")
    parser.add_argument(
        "--label-mode",
        choices=["generic_product", "auto", "synthetic_classes"],
        default="generic_product",
        help="Experimental detector label mode (default: generic_product).",
    )
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    args = parser.parse_args(argv)

    if args.init_template:
        out = init_annotation_template(args.external_dir, args.gt, per_category=args.per_category)
        print(f"Manual annotation template created at: {out}")
        return

    if args.visualize_gt:
        vis = visualize_ground_truth(args.gt, external_dir=args.external_dir, output_dir=args.output)
        print(
            f"GT visualization rendered {vis['total_images']} images "
            f"({vis['reviewed_images']} reviewed [{vis['reviewed_zero_box_images']} zero-box], "
            f"{vis['unreviewed_images']} unreviewed, {vis['total_gt_boxes']} boxes) to {args.output / 'gt_preview'}"
        )
        if vis["warnings"]:
            print(f"Warnings: {len(vis['warnings'])}")
        return

    try:
        if args.compare:
            cmp_res = compare_baseline_vs_experimental_gt(
                args.gt,
                external_dir=args.external_dir,
                output_dir=args.output,
                label_mode=args.label_mode,
                score_thresh=args.score_thresh,
                iou_thresh=args.iou_thresh,
            )
            b_ov = cmp_res["baseline"]["overall"]
            e_ov = cmp_res["experimental"]["overall"]
            print(
                f"Counts: total={cmp_res['total_images']}, reviewed={cmp_res['reviewed_images']} "
                f"(0-box={cmp_res['reviewed_zero_box_images']}), unreviewed={cmp_res['unreviewed_images']}"
            )
            print(
                f"Baseline GT:     P={b_ov['precision']:.4f} R={b_ov['recall']:.4f} "
                f"F1={b_ov['f1']:.4f} mAP@0.5={_fmt_opt(cmp_res['baseline']['map50_present_classes'])}"
            )
            print(
                f"Experimental GT ({args.label_mode}): P={e_ov['precision']:.4f} R={e_ov['recall']:.4f} "
                f"F1={e_ov['f1']:.4f} mAP@0.5={_fmt_opt(cmp_res['experimental']['map50_present_classes'])}"
            )
            return

        res = evaluate_against_ground_truth(
            args.gt,
            external_dir=args.external_dir,
            detector_name=args.detector,
            label_mode=args.label_mode,
            score_thresh=args.score_thresh,
            iou_thresh=args.iou_thresh,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gt_evaluation_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (args.output / "gt_evaluation_report.md").write_text(_render_gt_markdown(res), encoding="utf-8")

    ov = res["overall"]
    print(
        f"Counts: total={res['total_images']}, reviewed={res['reviewed_images']} "
        f"(0-box={res['reviewed_zero_box_images']}), unreviewed={res['unreviewed_images']}"
    )
    print(
        f"GT Evaluation ({res['detector']}, {res['label_mode']}): P={ov['precision']:.4f} "
        f"R={ov['recall']:.4f} F1={ov['f1']:.4f} mAP@0.5={_fmt_opt(res['map50_present_classes'])}"
    )


if __name__ == "__main__":
    main()
