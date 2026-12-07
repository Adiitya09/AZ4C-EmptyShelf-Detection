"""External real-world image evaluation pipeline for AZ4C Empty Shelf Detection.

Recursively evaluates isolated external shelf images under ``data/external_test/``
using the existing unmodified detector and visualization helpers without retraining
or altering ``data/shelves/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import UnidentifiedImageError

from .detector import CLASSES, detect
from .real_world_test import (
    IMAGE_EXTENSIONS,
    PRODUCT_CLASSES,
    _confidence_stats,
    _validate_image,
)
from .visualize import annotate_image

EXTERNAL_CATEGORIES = ("empty", "partially_empty", "fully_stocked", "difficult")
DEFAULT_EXTERNAL_INPUT = Path("data/external_test")
DEFAULT_EXTERNAL_OUTPUT = Path("output/external_test")


def ensure_external_test_dirs(base_dir: Path = DEFAULT_EXTERNAL_INPUT) -> dict[str, Path]:
    """Create the isolated external_test category folders if missing."""
    dirs: dict[str, Path] = {}
    for cat in EXTERNAL_CATEGORIES:
        p = base_dir / cat
        p.mkdir(parents=True, exist_ok=True)
        dirs[cat] = p
    return dirs


def discover_external_images(input_dir: Path) -> list[tuple[Path, str, Path]]:
    """Recursively discover JPG/JPEG/PNG images and assign category by top-level folder.

    Returns a sorted list of ``(image_path, category, relative_path)`` tuples.
    """
    if not input_dir.is_dir():
        raise FileNotFoundError(f"External test directory not found: {input_dir}")

    discovered: list[tuple[Path, str, Path]] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(input_dir)
        category = rel.parts[0] if len(rel.parts) > 1 else "uncategorized"
        discovered.append((path, category, rel))
    return discovered


def _resolve_detector(detector_name: str) -> tuple[Callable[[str | Path], list[dict]], dict]:
    """Resolve the requested inference callable and metadata without modifying weights."""
    if detector_name == "classical":
        return detect, {
            "detector": "classical",
            "callable": "shelf.detector.detect",
            "weights_path": None,
            "weights_sha256": None,
        }

    if detector_name == "ssdlite":
        try:
            from .ssdlite_detector import DEFAULT_WEIGHTS, detect_ssdlite
        except ImportError as exc:
            raise RuntimeError(
                "The 'ssdlite' detector requires PyTorch and torchvision installed in this environment."
            ) from exc
        if not DEFAULT_WEIGHTS.is_file():
            raise FileNotFoundError(f"SSDLite weights not found: {DEFAULT_WEIGHTS}")
        sha256 = hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest()
        return detect_ssdlite, {
            "detector": "ssdlite",
            "callable": "shelf.ssdlite_detector.detect_ssdlite",
            "weights_path": str(DEFAULT_WEIGHTS),
            "weights_sha256": sha256,
        }

    raise ValueError(f"Unsupported detector '{detector_name}'. Choose 'classical' or 'ssdlite'.")


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_head_short() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except OSError:
        return None
    return None


def _collect_reproducibility_metadata(
    detector_meta: dict,
    input_dir: Path,
    output_dir: Path,
    max_examples_per_category: int,
) -> dict:
    """Capture environment, codebase, and configuration metadata for reproducibility."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_head_short(),
        "packages": {
            "numpy": _pkg_version("numpy"),
            "pillow": _pkg_version("pillow"),
            "pytest": _pkg_version("pytest"),
            "torch": _pkg_version("torch"),
            "torchvision": _pkg_version("torchvision"),
        },
        "detector_info": detector_meta,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "max_examples_per_category": max_examples_per_category,
    }


def _write_predictions_csv(csv_path: Path, records: list[dict]) -> None:
    """Write per-image external test predictions, confidence stats, and status to CSV."""
    fieldnames = [
        "relative_path",
        "category",
        "status",
        "error",
        "detector",
        "width",
        "height",
        "inference_ms",
        "total_detections",
        "product_count",
        "gap_count",
        "actionable_gap_count",
        *PRODUCT_CLASSES,
        "mean_score",
        "min_score",
        "max_score",
        "annotated_path",
        "detections_json",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            counts = rec.get("class_counts", {})
            conf = rec.get("confidence_stats", {})
            row = {
                "relative_path": rec["relative_path"],
                "category": rec["category"],
                "status": rec["status"],
                "error": rec.get("error", ""),
                "detector": rec["detector"],
                "width": rec.get("width", ""),
                "height": rec.get("height", ""),
                "inference_ms": rec.get("inference_ms", ""),
                "total_detections": rec.get("total_detections", 0),
                "product_count": rec.get("product_count", 0),
                "gap_count": rec.get("gap_count", 0),
                "actionable_gap_count": rec.get("actionable_gap_count", 0),
                "mean_score": conf.get("mean", "") if conf.get("mean") is not None else "",
                "min_score": conf.get("min", "") if conf.get("min") is not None else "",
                "max_score": conf.get("max", "") if conf.get("max") is not None else "",
                "annotated_path": rec.get("annotated_path", ""),
                "detections_json": json.dumps(rec.get("detections", [])),
            }
            for cls in PRODUCT_CLASSES:
                row[cls] = counts.get(cls, 0)
            writer.writerow(row)


def _summarize_group(group_records: list[dict]) -> dict:
    """Aggregate detection statistics (non-ground-truth) for a list of image records."""
    ok_recs = [r for r in group_records if r["status"] == "ok"]
    fail_recs = [r for r in group_records if r["status"] != "ok"]
    scores = [
        float(d.get("score", 0.0))
        for r in ok_recs
        for d in r.get("detections", [])
    ]
    timings = [r["inference_ms"] for r in ok_recs]
    class_totals = Counter()
    for r in ok_recs:
        for cls, cnt in r.get("class_counts", {}).items():
            class_totals[cls] += cnt

    total_products = sum(r["product_count"] for r in ok_recs)
    total_gaps = sum(r["gap_count"] for r in ok_recs)
    total_actionable = sum(r["actionable_gap_count"] for r in ok_recs)
    n_ok = len(ok_recs)

    return {
        "total_images": len(group_records),
        "successful_images": n_ok,
        "failed_images": len(fail_recs),
        "total_detections": total_products + total_gaps,
        "total_products": total_products,
        "total_gaps": total_gaps,
        "total_actionable_gaps": total_actionable,
        "avg_products_per_image": round(total_products / n_ok, 2) if n_ok else None,
        "avg_gaps_per_image": round(total_gaps / n_ok, 2) if n_ok else None,
        "avg_inference_ms": round(statistics.mean(timings), 2) if timings else None,
        "product_detections_by_class": {
            cls: class_totals.get(cls, 0) for cls in PRODUCT_CLASSES
        },
        "confidence_distribution": _confidence_stats(scores),
    }


def _select_visual_examples(
    records: list[dict], output_dir: Path, max_per_category: int
) -> dict[str, list[dict]]:
    """Select representative annotated visual examples per category."""
    by_cat: dict[str, list[dict]] = {}
    for rec in records:
        if rec["status"] != "ok":
            continue
        by_cat.setdefault(rec["category"], []).append(rec)

    examples: dict[str, list[dict]] = {}
    for cat, cat_recs in by_cat.items():
        chosen = cat_recs[:max_per_category]
        examples[cat] = [
            {
                "relative_path": r["relative_path"],
                "annotated_rel_path": Path(r["annotated_path"]).relative_to(output_dir).as_posix(),
                "product_count": r["product_count"],
                "gap_count": r["gap_count"],
                "actionable_gap_count": r["actionable_gap_count"],
            }
            for r in chosen
        ]
    return examples


def _build_markdown_report(summary: dict) -> str:
    """Render a human-readable Markdown evaluation report with category stats and visual examples."""
    overall = summary["overall_statistics"]
    repro = summary["reproducibility"]
    lines = [
        "# External Real-World Image Evaluation Report",
        "",
        "> **Metric Scope Notice:** External test images do **not** include ground-truth bounding-box",
        "> annotations. Therefore, this report records **prediction statistics only** (detection counts,",
        "> class distributions, confidence scores, error rates, and latency). Accuracy, precision, recall,",
        "> and mAP@0.5 are intentionally **not** computed.",
        "",
        "## Run Metadata",
        f"- **Timestamp (UTC):** `{repro['timestamp_utc']}`",
        f"- **Detector:** `{repro['detector_info']['detector']}` (`{repro['detector_info']['callable']}`)",
        f"- **Python / Platform:** `{repro['python_version']}` on `{repro['platform']}`",
        f"- **Git Commit:** `{repro['git_commit']}`",
        f"- **Input Directory:** `{repro['input_dir']}`",
        f"- **Output Directory:** `{repro['output_dir']}`",
        "",
        "## Overall Prediction Statistics",
        f"- **Images discovered:** {overall['total_images']}",
        f"- **Succeeded / Failed:** {overall['successful_images']} / {overall['failed_images']}",
        f"- **Total detections:** {overall['total_detections']} "
        f"({overall['total_products']} products, {overall['total_gaps']} gaps, "
        f"{overall['total_actionable_gaps']} actionable gaps >= 0.5)",
        f"- **Average inference time:** {overall['avg_inference_ms']} ms/image",
        f"- **Confidence distribution:** `{overall['confidence_distribution']}`",
        "",
        "## Category-Wise Results",
        "",
        "| Category | Images | OK | Failed | Products | Gaps | Actionable Gaps (>=0.5) | Avg ms/img | Mean Score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cat, stats in summary["category_statistics"].items():
        mean_sc = stats["confidence_distribution"]["mean"]
        avg_ms = stats["avg_inference_ms"]
        lines.append(
            f"| {cat} | {stats['total_images']} | {stats['successful_images']} | "
            f"{stats['failed_images']} | {stats['total_products']} | {stats['total_gaps']} | "
            f"{stats['total_actionable_gaps']} | "
            f"{avg_ms if avg_ms is not None else 'N/A'} | "
            f"{mean_sc if mean_sc is not None else 'N/A'} |"
        )

    lines.extend(["", "## Product Detections by Class (Per Category)", ""])
    lines.append("| Category | " + " | ".join(PRODUCT_CLASSES) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(PRODUCT_CLASSES)) + " |")
    for cat, stats in summary["category_statistics"].items():
        cls_counts = stats["product_detections_by_class"]
        vals = " | ".join(str(cls_counts.get(c, 0)) for c in PRODUCT_CLASSES)
        lines.append(f"| {cat} | {vals} |")

    failed_recs = [r for r in summary["images"] if r["status"] != "ok"]
    if failed_recs:
        lines.extend(["", "## Failed Images", ""])
        for rec in failed_recs:
            lines.append(f"- `{rec['relative_path']}` ({rec['category']}): `{rec['error']}`")

    lines.extend(["", "## Visual Examples", ""])
    examples = summary["visual_examples"]
    if not examples:
        lines.append("_No successfully annotated images were generated._")
    else:
        for cat, ex_list in examples.items():
            lines.append(f"### Category: `{cat}`")
            for ex in ex_list:
                lines.append(
                    f"- `{ex['relative_path']}` — Products: {ex['product_count']}, "
                    f"Gaps: {ex['gap_count']} (Actionable >= 0.5: {ex['actionable_gap_count']})"
                )
                lines.append(f"  ![{ex['relative_path']}]({ex['annotated_rel_path']})")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_external_evaluation(
    input_dir: Path = DEFAULT_EXTERNAL_INPUT,
    output_dir: Path = DEFAULT_EXTERNAL_OUTPUT,
    detector_name: str = "classical",
    max_examples_per_category: int = 3,
) -> dict:
    """Recursively evaluate external shelf images without modifying inputs or training sets."""
    ensure_external_test_dirs(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_root = output_dir / "annotated"
    annotated_root.mkdir(parents=True, exist_ok=True)

    detect_fn, detector_meta = _resolve_detector(detector_name)
    discovered = discover_external_images(input_dir)

    records: list[dict] = []
    for img_path, category, rel_path in discovered:
        t0 = time.perf_counter()
        try:
            width, height = _validate_image(img_path)
            dets = detect_fn(img_path)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except (
            FileNotFoundError,
            UnidentifiedImageError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            records.append(
                {
                    "relative_path": rel_path.as_posix(),
                    "image_path": str(img_path),
                    "category": category,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "detector": detector_name,
                    "inference_ms": round(elapsed_ms, 2),
                }
            )
            continue

        counts = Counter(d["label"] for d in dets)
        gaps = [d for d in dets if d["label"] == "gap"]
        actionable_gaps = sum(1 for d in gaps if float(d.get("score", 0.0)) >= 0.5)
        n_products = len(dets) - len(gaps)
        scores = [float(d.get("score", 0.0)) for d in dets]

        out_img = annotated_root / rel_path.parent / f"{img_path.stem}_annotated.png"
        banner = f"[{category}] Products: {n_products} | Gaps: {len(gaps)} | Total: {len(dets)}"
        annotate_image(img_path, dets, out_img, banner_text=banner)

        records.append(
            {
                "relative_path": rel_path.as_posix(),
                "image_path": str(img_path),
                "annotated_path": str(out_img),
                "category": category,
                "status": "ok",
                "error": "",
                "detector": detector_name,
                "width": width,
                "height": height,
                "inference_ms": round(elapsed_ms, 2),
                "total_detections": len(dets),
                "product_count": n_products,
                "gap_count": len(gaps),
                "actionable_gap_count": actionable_gaps,
                "class_counts": {cls: counts.get(cls, 0) for cls in CLASSES},
                "confidence_stats": _confidence_stats(scores),
                "detections": dets,
            }
        )

    categories_present: list[str] = list(EXTERNAL_CATEGORIES)
    for rec in records:
        if rec["category"] not in categories_present:
            categories_present.append(rec["category"])

    category_stats = {
        cat: _summarize_group([r for r in records if r["category"] == cat])
        for cat in categories_present
    }
    overall_stats = _summarize_group(records)
    visual_examples = _select_visual_examples(records, output_dir, max_examples_per_category)

    summary = {
        "evaluation_type": "external_real_world",
        "metric_scope": "prediction_statistics_only",
        "ground_truth_available": False,
        "ground_truth_metrics_note": (
            "External test images have no ground-truth bounding boxes; "
            "accuracy, precision, recall, and mAP are not computed."
        ),
        "reproducibility": _collect_reproducibility_metadata(
            detector_meta, input_dir, output_dir, max_examples_per_category
        ),
        "overall_statistics": overall_stats,
        "category_statistics": category_stats,
        "visual_examples": visual_examples,
        "images": records,
    }

    csv_path = output_dir / "predictions.csv"
    json_path = output_dir / "evaluation_summary.json"
    md_path = output_dir / "evaluation_report.md"

    _write_predictions_csv(csv_path, records)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown_report(summary), encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate existing detector on isolated external shelf images in data/external_test/."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_EXTERNAL_INPUT,
        help="Root external test directory (default: data/external_test).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EXTERNAL_OUTPUT,
        help="Output directory for CSV, evaluation report, and annotated images (default: output/external_test).",
    )
    parser.add_argument(
        "--detector",
        choices=["classical", "ssdlite"],
        default="classical",
        help="Existing inference pipeline to run without retraining (default: classical).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=3,
        help="Maximum visual examples per category to link in evaluation_report.md (default: 3).",
    )

    args = parser.parse_args(argv)
    summary = run_external_evaluation(
        input_dir=args.input,
        output_dir=args.output,
        detector_name=args.detector,
        max_examples_per_category=max(1, args.max_examples),
    )
    overall = summary["overall_statistics"]
    print(
        f"External evaluation complete ({summary['reproducibility']['detector_info']['detector']}): "
        f"{overall['total_images']} images "
        f"({overall['successful_images']} succeeded, {overall['failed_images']} failed)."
    )
    if overall["total_images"] == 0:
        print(
            f"Place external shelf images in '{args.input}/<empty|partially_empty|fully_stocked|difficult>/' "
            "and re-run."
        )
    else:
        print(
            f"Prediction statistics (no ground truth): {overall['total_detections']} detections "
            f"({overall['total_products']} products, {overall['total_gaps']} gaps, "
            f"{overall['total_actionable_gaps']} actionable >= 0.5)"
        )
    print(f"CSV predictions: {args.output / 'predictions.csv'}")
    print(f"Summary JSON:    {args.output / 'evaluation_summary.json'}")
    print(f"Report Markdown: {args.output / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()
