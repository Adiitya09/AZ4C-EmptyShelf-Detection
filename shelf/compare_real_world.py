"""Compare baseline classical detector against experimental real-world shelf localizer."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from .detector import detect
from .experimental_localizer import draw_experimental_overlay, run_experimental_detection
from .external_eval import EXTERNAL_CATEGORIES, discover_external_images
from .real_world_test import _confidence_stats, _validate_image
from .visualize import _load_font, annotate_image

DEFAULT_INPUT = Path("data/external_test")
DEFAULT_OUTPUT = Path("output/external_test_comparison")


def _coverage_stats(detections: list[dict], width: int, height: int) -> dict:
    if not detections or width <= 0 or height <= 0:
        return {
            "pct_y2_le_460": None,
            "mean_y2_ratio": None,
            "max_y2_ratio": None,
            "gaps_x2_gt_640": 0,
            "total_gaps": 0,
        }
    y2_vals = [float(d["box"][3]) for d in detections]
    gaps = [d for d in detections if d["label"] == "gap"]
    return {
        "pct_y2_le_460": round(100.0 * sum(1 for y in y2_vals if y <= 460.0) / len(y2_vals), 2),
        "mean_y2_ratio": round(sum(y / float(height) for y in y2_vals) / len(y2_vals), 4),
        "max_y2_ratio": round(max(y / float(height) for y in y2_vals), 4),
        "gaps_x2_gt_640": sum(1 for g in gaps if float(g["box"][2]) > 640.0),
        "total_gaps": len(gaps),
    }


def _make_side_by_side(left_path: Path, right_path: Path, out_path: Path, max_panel_w: int = 800) -> Path:
    with Image.open(left_path) as l_im, Image.open(right_path) as r_im:
        def _fit(im: Image.Image) -> Image.Image:
            if im.width > max_panel_w:
                nh = max(1, int(round(im.height * (max_panel_w / float(im.width)))))
                return im.resize((max_panel_w, nh), Image.Resampling.BILINEAR)
            return im.copy()

        l_fit = _fit(l_im.convert("RGB"))
        r_fit = _fit(r_im.convert("RGB"))

    pad = 12
    header_h = 30
    w = l_fit.width + r_fit.width + pad * 3
    h = max(l_fit.height, r_fit.height) + header_h + pad * 2
    canvas = Image.new("RGB", (w, h), (24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(size=15)

    draw.text((pad, 7), "Baseline (shelf.detector.detect)", fill=(248, 113, 113), font=font)
    draw.text((pad * 2 + l_fit.width, 7), "Experimental (shelf.experimental_localizer)", fill=(34, 211, 238), font=font)

    canvas.paste(l_fit, (pad, header_h + pad // 2))
    canvas.paste(r_fit, (pad * 2 + l_fit.width, header_h + pad // 2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _agg_system(records: list[dict], prefix: str) -> dict:
    ok = [r for r in records if r[f"{prefix}_status"] == "ok"]
    all_dets = [d for r in ok for d in r[f"{prefix}_detections"]]
    scores = [float(d.get("score", 0.0)) for d in all_dets]
    y2_vals = [float(d["box"][3]) for d in all_dets]
    y2_ratios = [
        float(d["box"][3]) / float(r[f"{prefix}_height"])
        for r in ok
        for d in r[f"{prefix}_detections"]
        if r[f"{prefix}_height"] > 0
    ]
    gaps = [d for d in all_dets if d["label"] == "gap"]
    prods = [d for d in all_dets if d["label"] != "gap"]
    timings = [r[f"{prefix}_ms"] for r in ok]

    return {
        "images_ok": len(ok),
        "images_failed": len(records) - len(ok),
        "total_detections": len(all_dets),
        "total_products": len(prods),
        "total_gaps": len(gaps),
        "zero_detection_images": sum(1 for r in ok if len(r[f"{prefix}_detections"]) == 0),
        "pct_boxes_y2_le_460": round(100.0 * sum(1 for y in y2_vals if y <= 460.0) / len(y2_vals), 2) if y2_vals else None,
        "mean_y2_ratio": round(statistics.mean(y2_ratios), 4) if y2_ratios else None,
        "max_y2_ratio": round(max(y2_ratios), 4) if y2_ratios else None,
        "gaps_x2_gt_640": sum(1 for g in gaps if float(g["box"][2]) > 640.0),
        "avg_ms_per_image": round(statistics.mean(timings), 2) if timings else None,
        "total_time_s": round(sum(timings) / 1000.0, 2),
        "confidence_distribution": _confidence_stats(scores),
    }


def run_comparison(
    input_dir: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT,
    save_side_by_side: bool = True,
) -> dict:
    """Run baseline vs experimental detectors on identical images and save comparison artifacts."""
    discovered = discover_external_images(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_base = output_dir / "_panels"
    sbs_dir = output_dir / "side_by_side"

    records: list[dict] = []
    for img_path, category, rel_path in discovered:
        # Baseline run
        t0 = time.perf_counter()
        try:
            raw_w, raw_h = _validate_image(img_path)
            base_dets = detect(img_path)
            base_ms = (time.perf_counter() - t0) * 1000.0
            base_status = "ok"
            base_err = ""
        except Exception as exc:
            base_ms = (time.perf_counter() - t0) * 1000.0
            raw_w, raw_h = 0, 0
            base_dets = []
            base_status = "failed"
            base_err = f"{type(exc).__name__}: {exc}"

        # Experimental run
        t1 = time.perf_counter()
        try:
            exp_res = run_experimental_detection(img_path)
            exp_ms = (time.perf_counter() - t1) * 1000.0
            loc = exp_res["localization"]
            exp_dets = exp_res["detections"]
            uw, uh = loc["upright_size"] or (0, 0)
            exp_status = "ok" if loc["upright_size"] is not None else "failed"
            exp_err = "" if exp_status == "ok" else loc["reason"]
        except Exception as exc:
            exp_ms = (time.perf_counter() - t1) * 1000.0
            loc = {"status": "failed", "localization_confidence": 0.0, "shelf_bays": [], "tilt_deg": 0.0, "exif_orientation": None, "reason": str(exc)}
            exp_dets = []
            uw, uh = 0, 0
            exp_status = "failed"
            exp_err = f"{type(exc).__name__}: {exc}"

        sbs_rel = ""
        if save_side_by_side and base_status == "ok" and exp_status == "ok":
            b_panel = tmp_base / "base" / rel_path.parent / f"{img_path.stem}.png"
            e_panel = tmp_base / "exp" / rel_path.parent / f"{img_path.stem}.png"
            b_prod = sum(1 for d in base_dets if d["label"] != "gap")
            b_gap = sum(1 for d in base_dets if d["label"] == "gap")
            annotate_image(img_path, base_dets, b_panel, banner_text=f"Baseline | Prod: {b_prod} | Gaps: {b_gap}")
            draw_experimental_overlay(img_path, exp_res, e_panel)
            sbs_path = sbs_dir / rel_path.parent / f"{img_path.stem}_compare.png"
            _make_side_by_side(b_panel, e_panel, sbs_path)
            sbs_rel = sbs_path.relative_to(output_dir).as_posix()

        base_cov = _coverage_stats(base_dets, raw_w, raw_h)
        exp_cov = _coverage_stats(exp_dets, uw, uh)

        records.append({
            "relative_path": rel_path.as_posix(),
            "category": category,
            "base_status": base_status,
            "base_error": base_err,
            "base_width": raw_w,
            "base_height": raw_h,
            "base_ms": round(base_ms, 2),
            "base_products": sum(1 for d in base_dets if d["label"] != "gap"),
            "base_gaps": sum(1 for d in base_dets if d["label"] == "gap"),
            "base_mean_y2_ratio": base_cov["mean_y2_ratio"],
            "base_pct_y2_le_460": base_cov["pct_y2_le_460"],
            "base_gaps_x2_gt_640": base_cov["gaps_x2_gt_640"],
            "base_detections": base_dets,
            "exp_status": exp_status,
            "exp_error": exp_err,
            "exp_width": uw,
            "exp_height": uh,
            "exp_ms": round(exp_ms, 2),
            "exp_loc_status": loc["status"],
            "exp_loc_conf": loc["localization_confidence"],
            "exp_bays": len(loc.get("shelf_bays", [])),
            "exp_tilt_deg": loc.get("tilt_deg", 0.0),
            "exp_exif_orientation": loc.get("exif_orientation"),
            "exp_loc_reason": loc.get("reason", ""),
            "exp_products": sum(1 for d in exp_dets if d["label"] != "gap"),
            "exp_gaps": sum(1 for d in exp_dets if d["label"] == "gap"),
            "exp_mean_y2_ratio": exp_cov["mean_y2_ratio"],
            "exp_pct_y2_le_460": exp_cov["pct_y2_le_460"],
            "exp_gaps_x2_gt_640": exp_cov["gaps_x2_gt_640"],
            "exp_detections": exp_dets,
            "side_by_side_path": sbs_rel,
        })

    # Clean intermediate panels to avoid duplicate image clutter
    if tmp_base.exists():
        import shutil
        shutil.rmtree(tmp_base, ignore_errors=True)

    loc_counts = Counter(r["exp_loc_status"] for r in records)
    bays_list = [r["exp_bays"] for r in records if r["exp_status"] == "ok"]
    loc_confs = [r["exp_loc_conf"] for r in records if r["exp_status"] == "ok"]

    categories_present = list(EXTERNAL_CATEGORIES)
    for r in records:
        if r["category"] not in categories_present:
            categories_present.append(r["category"])

    by_category = {}
    for cat in categories_present:
        cat_recs = [r for r in records if r["category"] == cat]
        cat_loc = Counter(r["exp_loc_status"] for r in cat_recs)
        by_category[cat] = {
            "images": len(cat_recs),
            "baseline": _agg_system(cat_recs, "base"),
            "experimental": _agg_system(cat_recs, "exp"),
            "localization_status_counts": dict(cat_loc),
            "avg_bays_detected": round(statistics.mean([r["exp_bays"] for r in cat_recs]), 2) if cat_recs else 0.0,
        }

    summary = {
        "metric_scope": "comparative_prediction_statistics_without_ground_truth",
        "ground_truth_available": False,
        "total_images": len(records),
        "baseline_overall": _agg_system(records, "base"),
        "experimental_overall": _agg_system(records, "exp"),
        "experimental_localization": {
            "status_counts": dict(loc_counts),
            "localized_rate_pct": round(100.0 * loc_counts.get("localized", 0) / len(records), 2) if records else 0.0,
            "localized_or_uncertain_rate_pct": round(100.0 * (loc_counts.get("localized", 0) + loc_counts.get("uncertain", 0)) / len(records), 2) if records else 0.0,
            "avg_bays_per_image": round(statistics.mean(bays_list), 2) if bays_list else 0.0,
            "mean_localization_confidence": round(statistics.mean(loc_confs), 4) if loc_confs else 0.0,
        },
        "by_category": by_category,
    }

    csv_path = output_dir / "comparison_summary.csv"
    csv_fields = [
        "relative_path", "category", "base_ms", "base_products", "base_gaps",
        "base_mean_y2_ratio", "base_pct_y2_le_460", "base_gaps_x2_gt_640",
        "exp_ms", "exp_loc_status", "exp_loc_conf", "exp_bays", "exp_tilt_deg",
        "exp_exif_orientation", "exp_products", "exp_gaps",
        "exp_mean_y2_ratio", "exp_pct_y2_le_460", "exp_gaps_x2_gt_640",
        "side_by_side_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in csv_fields})

    json_payload = {
        **summary,
        "images": [
            {k: v for k, v in r.items() if k not in ("base_detections", "exp_detections")}
            for r in records
        ],
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline classical detector vs experimental shelf localizer on external images."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-images", action="store_true", help="Skip saving side-by-side PNGs.")
    args = parser.parse_args(argv)

    summary = run_comparison(args.input, args.output, save_side_by_side=not args.no_images)
    b = summary["baseline_overall"]
    e = summary["experimental_overall"]
    loc = summary["experimental_localization"]
    print(f"Compared {summary['total_images']} external images:")
    print(
        f"  Baseline:     {b['total_detections']} dets ({b['total_products']} prod, {b['total_gaps']} gaps) | "
        f"y2<=460: {b['pct_boxes_y2_le_460']}% | mean y2/H: {b['mean_y2_ratio']} | "
        f"gaps x2>640: {b['gaps_x2_gt_640']} | {b['avg_ms_per_image']} ms/img"
    )
    print(
        f"  Experimental: {e['total_detections']} dets ({e['total_products']} prod, {e['total_gaps']} gaps) | "
        f"y2<=460: {e['pct_boxes_y2_le_460']}% | mean y2/H: {e['mean_y2_ratio']} | "
        f"gaps x2>640: {e['gaps_x2_gt_640']} | {e['avg_ms_per_image']} ms/img"
    )
    print(
        f"  Localization: {loc['status_counts']} | localized={loc['localized_rate_pct']}% | "
        f"avg_bays={loc['avg_bays_per_image']} | mean_conf={loc['mean_localization_confidence']}"
    )


if __name__ == "__main__":
    main()
