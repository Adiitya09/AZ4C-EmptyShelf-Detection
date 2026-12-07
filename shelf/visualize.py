"""Visual output CLI for shelf product and empty-gap detections."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .detector import detect
from .restock import restock

PRODUCT_COLORS: dict[str, tuple[int, int, int]] = {
    "Biscuits": (230, 126, 34),
    "Cereal": (202, 138, 4),
    "Juice": (22, 163, 74),
    "Soap": (37, 99, 235),
    "Noodles": (219, 39, 119),
    "Tea": (124, 58, 237),
    "product": (16, 185, 129),
}
DEFAULT_PRODUCT_COLOR = (14, 116, 144)
GAP_COLOR = (220, 38, 38)
GAP_FILL_RGBA = (239, 68, 68, 64)
LOW_CONF_GAP_FILL_RGBA = (239, 68, 68, 32)


def _load_font(size: int = 12) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp readable font, falling back safely across environments."""
    for font_name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int, int],
    width: int = 3,
    dash: int = 6,
    gap: int = 4,
) -> None:
    """Draw a dashed rectangle outline to visually distinguish gap boxes."""
    x1, y1, x2, y2 = box
    step = dash + gap

    x = x1
    while x < x2:
        nx = min(x + dash, x2)
        draw.line([(x, y1), (nx, y1)], fill=color, width=width)
        draw.line([(x, y2), (nx, y2)], fill=color, width=width)
        x += step

    y = y1
    while y < y2:
        ny = min(y + dash, y2)
        draw.line([(x1, y), (x1, ny)], fill=color, width=width)
        draw.line([(x2, y), (x2, ny)], fill=color, width=width)
        y += step


def _draw_label_badge(
    draw: ImageDraw.ImageDraw,
    text: str,
    box: tuple[float, float, float, float],
    bg_color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    img_size: tuple[int, int],
) -> None:
    """Draw a high-contrast label badge clamped inside image bounds."""
    x1, y1, _, _ = box
    img_w, img_h = img_size
    pad_x, pad_y = 3, 1

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    bw = tw + 2 * pad_x
    bh = th + 2 * pad_y + 2

    lx1 = max(0.0, min(x1, img_w - bw))
    ly1 = y1 - bh - 1
    if ly1 < 0:
        ly1 = max(0.0, min(y1 + 2, img_h - bh))

    draw.rectangle([lx1, ly1, lx1 + bw, ly1 + bh], fill=(*bg_color, 235))
    draw.text((lx1 + pad_x, ly1 + pad_y), text, fill=(255, 255, 255, 255), font=font)


def annotate_image(
    image_path: Path,
    detections: list[dict],
    out_path: Path,
    banner_text: str | None = None,
) -> Path:
    """Draw product and gap detections onto an image and save to out_path."""
    font = _load_font(size=11)
    with Image.open(image_path) as im:
        base = im.convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Draw product boxes first so red gap highlights remain clearly visible on top.
    products = [d for d in detections if d.get("label") != "gap"]
    gaps = [d for d in detections if d.get("label") == "gap"]

    for det in products:
        label = str(det["label"])
        score = float(det.get("score", 0.0))
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        color = PRODUCT_COLORS.get(label, DEFAULT_PRODUCT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=2)
        _draw_label_badge(draw, f"{label} {score:.2f}", (x1, y1, x2, y2), color, font, base.size)

    for det in gaps:
        score = float(det.get("score", 0.0))
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        fill = GAP_FILL_RGBA if score >= 0.5 else LOW_CONF_GAP_FILL_RGBA
        draw.rectangle([x1, y1, x2, y2], fill=fill)
        _draw_dashed_rect(draw, (x1, y1, x2, y2), (*GAP_COLOR, 255), width=3)
        tag = f"GAP {score:.2f}" if score >= 0.5 else f"gap? {score:.2f}"
        _draw_label_badge(draw, tag, (x1, y1, x2, y2), GAP_COLOR, font, base.size)

    if banner_text:
        banner_font = _load_font(size=13)
        bbox = draw.textbbox((0, 0), banner_text, font=banner_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx1, by1 = 8, 8
        bx2, by2 = min(base.size[0] - 8, bx1 + tw + 14), by1 + th + 10
        draw.rectangle([bx1, by1, bx2, by2], fill=(17, 24, 39, 210))
        draw.text((bx1 + 7, by1 + 4), banner_text, fill=(255, 255, 255, 255), font=banner_font)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path)
    return out_path


def _load_planogram(data_dir: Path) -> dict[str, dict]:
    plan_path = data_dir / "planogram.json"
    if not plan_path.is_file():
        return {}
    return json.loads(plan_path.read_text(encoding="utf-8"))


def _resolve_val_images(data_dir: Path) -> list[Path]:
    val_file = data_dir / "val.txt"
    if val_file.is_file():
        names = [Path(line.strip()).name for line in val_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [data_dir / "images" / n for n in names]
    images_dir = data_dir / "images"
    return sorted(images_dir.glob("*.jpg"))


def _open_image_file(path: Path) -> None:
    """Open an image using the OS default viewer when running interactively."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path.resolve()))
        else:
            with Image.open(path) as im:
                im.show()
    except OSError as exc:
        print(f"Warning: could not open image automatically ({exc})", file=sys.stderr)


def run_visualization(
    image_paths: list[Path],
    output_dir: Path,
    data_dir: Path,
    mode: str,
    open_first: bool = False,
) -> dict:
    """Run detection, annotation, restock report, and JSON summary generation."""
    if not image_paths:
        raise ValueError("No input images provided for visualization.")

    output_dir.mkdir(parents=True, exist_ok=True)
    planogram = _load_planogram(data_dir)

    detections_by_name: dict[str, list[dict]] = {}
    image_summaries: dict[str, dict] = {}
    annotated_paths: list[Path] = []

    total_detections = 0
    total_products = 0
    total_gaps = 0
    total_actionable_gaps = 0

    for img_path in image_paths:
        dets = detect(img_path)
        name = img_path.name
        detections_by_name[name] = dets

        out_img = output_dir / f"{img_path.stem}_annotated.png"
        annotate_image(img_path, dets, out_img)
        annotated_paths.append(out_img)

        counts = Counter(d["label"] for d in dets)
        gaps = [d for d in dets if d["label"] == "gap"]
        actionable_gaps = sum(1 for d in gaps if float(d.get("score", 0.0)) >= 0.5)

        total_detections += len(dets)
        total_gaps += len(gaps)
        total_products += len(dets) - len(gaps)
        total_actionable_gaps += actionable_gaps

        image_summaries[name] = {
            "image_path": str(img_path),
            "annotated_path": str(out_img),
            "total_detections": len(dets),
            "product_count": len(dets) - len(gaps),
            "gap_count": len(gaps),
            "actionable_gap_count": actionable_gaps,
            "class_counts": dict(counts),
            "detections": dets,
        }

    plan_subset = {name: planogram[name] for name in detections_by_name if name in planogram}
    restock_lines = restock(detections_by_name, plan_subset) if plan_subset else []

    report_path = output_dir / "restock_report.txt"
    if restock_lines:
        report_content = "\n".join(restock_lines) + "\n"
    elif not plan_subset:
        report_content = "# Planogram entries not found for the processed image(s).\n"
    else:
        report_content = "# No actionable gaps (score >= 0.5) detected.\n"
    report_path.write_text(report_content, encoding="utf-8")

    summary = {
        "mode": mode,
        "output_dir": str(output_dir),
        "total_images": len(image_paths),
        "total_detections": total_detections,
        "total_products": total_products,
        "total_gaps": total_gaps,
        "total_actionable_gaps": total_actionable_gaps,
        "restock_report_path": str(report_path),
        "restock_lines": restock_lines,
        "images": image_summaries,
    }
    json_path = output_dir / "detection_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if open_first and annotated_paths:
        _open_image_file(annotated_paths[0])

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Visualize shelf product & gap detections and generate restock reports."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--image",
        type=Path,
        help="Path to a single shelf image to annotate and open.",
    )
    target.add_argument(
        "--all",
        action="store_true",
        help="Process all validation images from data/shelves/val.txt.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/shelves"),
        help="Dataset directory containing images/, planogram.json, and val.txt (default: data/shelves).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory for annotated images and reports (default: output).",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open the annotated image viewer in --image mode.",
    )

    args = parser.parse_args(argv)
    if args.image is not None:
        if not args.image.is_file():
            parser.error(f"Image not found: {args.image}")
        summary = run_visualization(
            [args.image],
            output_dir=args.output,
            data_dir=args.data,
            mode="single",
            open_first=not args.no_open,
        )
        img_info = next(iter(summary["images"].values()))
        print(f"Annotated image saved: {img_info['annotated_path']}")
    else:
        val_images = _resolve_val_images(args.data)
        if not val_images:
            parser.error(f"No validation images found under {args.data}")
        summary = run_visualization(
            val_images,
            output_dir=args.output,
            data_dir=args.data,
            mode="val",
            open_first=False,
        )
        print(f"Annotated {summary['total_images']} validation images in: {args.output}")

    print(
        f"Detections: {summary['total_detections']} total "
        f"({summary['total_products']} products, {summary['total_gaps']} gaps, "
        f"{summary['total_actionable_gaps']} actionable >= 0.5)"
    )
    print(f"Restock report saved: {summary['restock_report_path']} ({len(summary['restock_lines'])} lines)")
    print(f"Detection summary saved: {args.output / 'detection_results.json'}")


if __name__ == "__main__":
    main()
