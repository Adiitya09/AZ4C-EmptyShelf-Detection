"""Real-world CCTV perspective testing module for shelf detection and restock reporting.

Supports both the unmodified baseline detector (``--detector baseline``, default)
and the isolated experimental real-world shelf localizer (``--detector experimental``)
without altering ``shelf/detector.py`` or fabricating ground-truth metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .detector import CLASSES, detect
from .experimental_localizer import (
    GENERIC_PRODUCT_LABEL,
    draw_experimental_overlay,
    run_experimental_detection,
)
from .restock import restock
from .visualize import annotate_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi"}
PRODUCT_CLASSES = [c for c in CLASSES if c != "gap"]
ALL_PRODUCT_CLASSES = [*PRODUCT_CLASSES, GENERIC_PRODUCT_LABEL]
DEFAULT_REAL_WORLD_DIR = Path("real_world")


def ensure_real_world_dirs(base_dir: Path = DEFAULT_REAL_WORLD_DIR) -> dict[str, Path]:
    """Create the real_world directory structure if missing."""
    dirs = {
        "images": base_dir / "images",
        "videos": base_dir / "videos",
        "outputs": base_dir / "outputs",
        "reports": base_dir / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def collect_images(input_path: Path) -> list[Path]:
    """Collect JPG, JPEG, and PNG files from a directory or single image path."""
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension '{input_path.suffix}'. Accepted: JPG, JPEG, PNG.")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    return sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _validate_image(image_path: Path) -> tuple[int, int]:
    """Verify an image can be decoded by Pillow and return (width, height)."""
    with Image.open(image_path) as im:
        im.verify()
    with Image.open(image_path) as im:
        width, height = im.size
    if height < 6 or width < 6:
        raise ValueError(f"Image dimensions too small ({width}x{height}); minimum 6x6 required.")
    return width, height


def _confidence_stats(scores: list[float]) -> dict:
    """Compute summary statistics and histogram buckets for confidence scores."""
    buckets = {
        "[0.00, 0.50)": 0,
        "[0.50, 0.70)": 0,
        "[0.70, 0.85)": 0,
        "[0.85, 1.00]": 0,
    }
    for s in scores:
        if s < 0.50:
            buckets["[0.00, 0.50)"] += 1
        elif s < 0.70:
            buckets["[0.50, 0.70)"] += 1
        elif s < 0.85:
            buckets["[0.70, 0.85)"] += 1
        else:
            buckets["[0.85, 1.00]"] += 1

    if not scores:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "buckets": buckets,
        }
    return {
        "count": len(scores),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
        "mean": round(statistics.mean(scores), 4),
        "median": round(statistics.median(scores), 4),
        "buckets": buckets,
    }


def _extract_video_frames(
    video_path: Path,
    frames_dir: Path,
    frame_interval: int = 30,
    max_frames: int | None = None,
) -> list[Path]:
    """Extract frames from an MP4 or AVI recording using OpenCV or ffmpeg if installed."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format '{video_path.suffix}'. Accepted: MP4, AVI.")
    if frame_interval < 1:
        raise ValueError("frame_interval must be >= 1.")

    frames_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {video_path}")
        try:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % frame_interval == 0:
                    out_frame = frames_dir / f"{video_path.stem}_frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(out_frame), frame)
                    saved.append(out_frame)
                    if max_frames is not None and len(saved) >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()
        return saved

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        pattern = frames_dir / f"{video_path.stem}_frame_%06d.jpg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"select='not(mod(n\\,{frame_interval}))'",
            "-vsync",
            "vfr",
        ]
        if max_frames is not None:
            cmd.extend(["-frames:v", str(max_frames)])
        cmd.append(str(pattern))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg frame extraction failed: {proc.stderr.strip()}")
        return sorted(frames_dir.glob(f"{video_path.stem}_frame_*.jpg"))

    raise RuntimeError(
        "Optional video support requires either 'opencv-python' (pip install opencv-python) "
        "or 'ffmpeg' available on PATH."
    )


def _write_csv_summary(csv_path: Path, records: list[dict]) -> None:
    """Write per-image real-world detection summary CSV."""
    fieldnames = [
        "image_name",
        "detector",
        "status",
        "width",
        "height",
        "processing_ms",
        "localization_status",
        "localization_confidence",
        "shelf_bay_count",
        "total_detections",
        "product_count",
        "gap_count",
        "actionable_gap_count",
        *ALL_PRODUCT_CLASSES,
        "mean_score",
        "annotated_path",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            counts = rec.get("class_counts", {})
            loc = rec.get("localization") or {}
            row = {
                "image_name": rec["image_name"],
                "detector": rec.get("detector", "baseline"),
                "status": rec["status"],
                "width": rec.get("width", ""),
                "height": rec.get("height", ""),
                "processing_ms": rec.get("processing_ms", ""),
                "localization_status": loc.get("status", ""),
                "localization_confidence": loc.get("localization_confidence", ""),
                "shelf_bay_count": len(loc.get("shelf_bays", [])) if loc else "",
                "total_detections": rec.get("total_detections", 0),
                "product_count": rec.get("product_count", 0),
                "gap_count": rec.get("gap_count", 0),
                "actionable_gap_count": rec.get("actionable_gap_count", 0),
                "mean_score": rec.get("confidence_stats", {}).get("mean", ""),
                "annotated_path": rec.get("annotated_path", ""),
                "error": rec.get("error", ""),
            }
            for cls in ALL_PRODUCT_CLASSES:
                row[cls] = counts.get(cls, 0)
            writer.writerow(row)


def _build_restock_report(
    records: list[dict],
    detections_by_image: dict[str, list[dict]],
    planogram: dict[str, dict],
) -> tuple[list[str], str]:
    """Generate restock lines using planogram when available, plus honest gap summaries."""
    lines: list[str] = []
    plan_subset = {name: planogram[name] for name in detections_by_image if name in planogram}
    if plan_subset:
        lines.extend(restock(detections_by_image, plan_subset))

    unmapped_notes: list[str] = []
    for rec in records:
        if rec["status"] != "ok":
            continue
        name = rec["image_name"]
        if name in plan_subset:
            continue
        gaps = rec["actionable_gap_count"]
        noun = "gap" if gaps == 1 else "gaps"
        if gaps > 0:
            unmapped_notes.append(
                f"{name}: {gaps} actionable {noun} detected (score >= 0.5); "
                "planogram not provided so aisle/bay/SKU cannot be assigned"
            )
        else:
            unmapped_notes.append(f"{name}: 0 actionable gaps detected (score >= 0.5)")

    report_parts = [
        "# Real-World CCTV Empty Shelf Restock Report",
        "# Note: Ground-truth boxes are not assumed; mAP/accuracy are not computed.",
        "",
    ]
    if lines:
        report_parts.append("## Planogram-mapped restock lines (via shelf.restock.restock)")
        report_parts.extend(lines)
        report_parts.append("")
    if unmapped_notes:
        report_parts.append("## Unmapped real-world image gap observations")
        report_parts.extend(unmapped_notes)
        report_parts.append("")
    if not lines and not unmapped_notes:
        report_parts.append("No images were successfully processed.")

    return lines + unmapped_notes, "\n".join(report_parts)


def run_real_world_batch(
    image_paths: list[Path],
    output_dir: Path,
    report_dirs: list[Path],
    planogram_path: Path | None = None,
    source_type: str = "images",
    source_label: str = "",
    detector_name: str = "baseline",
    label_mode: str | None = None,
) -> dict:
    """Run baseline or experimental detector on real-world images, annotate, and write reports."""
    if detector_name not in ("baseline", "experimental"):
        raise ValueError(f"Unsupported detector '{detector_name}'. Choose 'baseline' or 'experimental'.")

    eff_label_mode = label_mode or ("generic_product" if detector_name == "experimental" else "synthetic_classes")
    output_dir.mkdir(parents=True, exist_ok=True)
    for rdir in report_dirs:
        rdir.mkdir(parents=True, exist_ok=True)

    planogram: dict[str, dict] = {}
    if planogram_path is not None and planogram_path.is_file():
        planogram = json.loads(planogram_path.read_text(encoding="utf-8"))

    records: list[dict] = []
    detections_by_image: dict[str, list[dict]] = {}
    all_scores: list[float] = []
    product_counts_by_class: Counter[str] = Counter()
    total_gaps = 0
    total_actionable_gaps = 0
    total_products = 0
    successful = 0
    failed = 0
    timings_ms: list[float] = []

    for img_path in image_paths:
        name = img_path.name
        t0 = time.perf_counter()
        loc_meta: dict | None = None
        exp_res: dict | None = None
        try:
            width, height = _validate_image(img_path)
            if detector_name == "experimental":
                exp_res = run_experimental_detection(img_path, label_mode=eff_label_mode)
                dets = exp_res["detections"]
                loc_meta = exp_res["localization"]
                if loc_meta.get("upright_size"):
                    width, height = loc_meta["upright_size"]
            else:
                dets = detect(img_path)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            failed += 1
            records.append(
                {
                    "image_name": name,
                    "image_path": str(img_path),
                    "detector": detector_name,
                    "status": "failed",
                    "processing_ms": round(elapsed_ms, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        successful += 1
        timings_ms.append(elapsed_ms)
        detections_by_image[name] = dets

        counts = Counter(d["label"] for d in dets)
        gaps = [d for d in dets if d["label"] == "gap"]
        actionable_gaps = sum(1 for d in gaps if float(d.get("score", 0.0)) >= 0.5)
        n_products = len(dets) - len(gaps)
        scores = [float(d.get("score", 0.0)) for d in dets]

        total_gaps += len(gaps)
        total_actionable_gaps += actionable_gaps
        total_products += n_products
        all_scores.extend(scores)
        for cls in ALL_PRODUCT_CLASSES:
            product_counts_by_class[cls] += counts.get(cls, 0)

        out_img = output_dir / f"{img_path.stem}_annotated.png"
        if detector_name == "experimental" and exp_res is not None:
            draw_experimental_overlay(img_path, exp_res, out_img)
        else:
            banner = f"Products: {n_products} | Gaps: {len(gaps)} | Total: {len(dets)}"
            annotate_image(img_path, dets, out_img, banner_text=banner)

        rec: dict = {
            "image_name": name,
            "image_path": str(img_path),
            "annotated_path": str(out_img),
            "detector": detector_name,
            "status": "ok",
            "width": width,
            "height": height,
            "processing_ms": round(elapsed_ms, 2),
            "total_detections": len(dets),
            "product_count": n_products,
            "gap_count": len(gaps),
            "actionable_gap_count": actionable_gaps,
            "class_counts": {cls: counts.get(cls, 0) for cls in [*CLASSES, GENERIC_PRODUCT_LABEL]},
            "confidence_stats": _confidence_stats(scores),
            "detections": dets,
        }
        if loc_meta is not None:
            rec["localization"] = loc_meta
        records.append(rec)

    restock_recommendations, report_text = _build_restock_report(
        records, detections_by_image, planogram
    )

    total_detections = total_products + total_gaps
    summary = {
        "evaluation_type": "real_world_experimental",
        "detector": detector_name,
        "label_mode": eff_label_mode,
        "ground_truth_available": False,
        "note": (
            "Real-world CCTV images lack ground-truth bounding boxes; "
            "mAP@0.5 and detection accuracy are intentionally not reported."
        ),
        "source_type": source_type,
        "source": source_label,
        "output_dir": str(output_dir),
        "total_images": len(image_paths),
        "successful_images": successful,
        "failed_images": failed,
        "total_detections": total_detections,
        "total_products": total_products,
        "product_detections_by_class": {
            cls: product_counts_by_class.get(cls, 0) for cls in ALL_PRODUCT_CLASSES
        },
        "total_gaps": total_gaps,
        "total_actionable_gaps": total_actionable_gaps,
        "avg_processing_ms_per_image": (
            round(statistics.mean(timings_ms), 2) if timings_ms else None
        ),
        "total_processing_ms": round(sum(timings_ms), 2),
        "confidence_distribution": _confidence_stats(all_scores),
        "restock_recommendations": restock_recommendations,
        "images": records,
    }

    for rdir in report_dirs:
        (rdir / "detection_results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        _write_csv_summary(rdir / "real_world_summary.csv", records)
        (rdir / "restock_report.txt").write_text(report_text, encoding="utf-8")

    return summary


def _default_report_dirs(output_dir: Path) -> list[Path]:
    default_out = (DEFAULT_REAL_WORLD_DIR / "outputs").resolve()
    if output_dir.resolve() == default_out:
        return [DEFAULT_REAL_WORLD_DIR / "reports", output_dir]
    return [output_dir]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run AZ4C baseline or experimental shelf detector on real-world CCTV images or videos."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_REAL_WORLD_DIR / "images",
        help="Input image file or directory of JPG/JPEG/PNG photos (default: real_world/images).",
    )
    source.add_argument(
        "--video",
        type=Path,
        help="Optional recorded MP4/AVI video file to sample frames from.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REAL_WORLD_DIR / "outputs",
        help="Directory to save annotated images/frames (default: real_world/outputs).",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=None,
        help="Directory to save JSON, CSV, and restock reports (default: real_world/reports and output dir).",
    )
    parser.add_argument(
        "--detector",
        choices=["baseline", "experimental"],
        default="baseline",
        help="Detector to run: 'baseline' (default) or 'experimental' (scale-adaptive real-world localizer).",
    )
    parser.add_argument(
        "--label-mode",
        choices=["generic_product", "auto", "synthetic_classes"],
        default=None,
        help="Product label mode for --detector experimental (default: generic_product).",
    )
    parser.add_argument(
        "--planogram",
        type=Path,
        default=None,
        help="Optional planogram JSON file for mapping detected gaps to aisles/SKUs.",
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=30,
        help="Extract every Nth frame when using --video (default: 30).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to extract when using --video.",
    )

    args = parser.parse_args(argv)
    ensure_real_world_dirs(DEFAULT_REAL_WORLD_DIR)
    report_dirs = [args.reports] if args.reports is not None else _default_report_dirs(args.output)

    if args.video is not None:
        frames_dir = args.output / "extracted_frames"
        image_paths = _extract_video_frames(
            args.video,
            frames_dir=frames_dir,
            frame_interval=args.frame_interval,
            max_frames=args.max_frames,
        )
        if not image_paths:
            print(f"No frames extracted from video: {args.video}")
            return
        summary = run_real_world_batch(
            image_paths,
            output_dir=args.output,
            report_dirs=report_dirs,
            planogram_path=args.planogram,
            source_type="video",
            source_label=str(args.video),
            detector_name=args.detector,
            label_mode=args.label_mode,
        )
    else:
        image_paths = collect_images(args.input)
        if not image_paths:
            print(
                f"No JPG/JPEG/PNG images found in '{args.input}'. "
                "Place real CCTV shelf photographs there and re-run."
            )
            return
        summary = run_real_world_batch(
            image_paths,
            output_dir=args.output,
            report_dirs=report_dirs,
            planogram_path=args.planogram,
            source_type="images",
            source_label=str(args.input),
            detector_name=args.detector,
            label_mode=args.label_mode,
        )

    print(
        f"Processed {summary['total_images']} image(s) with detector={summary['detector']}: "
        f"{summary['successful_images']} succeeded, {summary['failed_images']} failed."
    )
    print(
        f"Detections: {summary['total_detections']} total "
        f"({summary['total_products']} products, {summary['total_gaps']} gaps, "
        f"{summary['total_actionable_gaps']} actionable >= 0.5)"
    )
    print(f"Products by class: {summary['product_detections_by_class']}")
    if summary["avg_processing_ms_per_image"] is not None:
        print(f"Average time per image: {summary['avg_processing_ms_per_image']:.2f} ms")
    print(f"Confidence distribution: {summary['confidence_distribution']}")
    print(f"Reports saved to: {', '.join(str(d) for d in report_dirs)}")


if __name__ == "__main__":
    main()
