"""Tests for shelf.visualize CLI, annotation rendering, and output reports."""
import json
from pathlib import Path

import pytest
from PIL import Image

from shelf.visualize import annotate_image, main, run_visualization

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def test_annotate_image_distinguishes_products_and_gaps(tmp_path: Path):
    src = tmp_path / "shelf.jpg"
    Image.new("RGB", (640, 480), (60, 90, 75)).save(src)
    out = tmp_path / "shelf_annotated.png"

    dets = [
        {"label": "Tea", "box": [10.0, 40.0, 56.0, 110.0], "score": 0.92},
        {"label": "gap", "box": [70.0, 40.0, 116.0, 110.0], "score": 0.88},
    ]
    res_path = annotate_image(src, dets, out)
    assert res_path.is_file()
    with Image.open(res_path) as annotated:
        assert annotated.size == (640, 480)
        # Gap region should contain reddish tint differing from uniform background
        gap_px = annotated.getpixel((90, 75))
        assert gap_px[0] > gap_px[1]


def test_visualize_cli_single_image(tmp_path: Path):
    sample_img = DATA / "images" / "shelf_0001.jpg"
    if not sample_img.is_file():
        pytest.skip("generated dataset not present")

    out_dir = tmp_path / "out_single"
    main(["--image", str(sample_img), "--data", str(DATA), "--output", str(out_dir), "--no-open"])

    annotated = out_dir / "shelf_0001_annotated.png"
    report = out_dir / "restock_report.txt"
    summary_json = out_dir / "detection_results.json"

    assert annotated.is_file()
    assert report.is_file()
    assert summary_json.is_file()

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["mode"] == "single"
    assert summary["total_images"] == 1
    assert "shelf_0001.jpg" in summary["images"]
    assert summary["images"]["shelf_0001.jpg"]["total_detections"] > 0
    assert len(summary["restock_lines"]) > 0
    assert report.read_text(encoding="utf-8").splitlines() == summary["restock_lines"]


def test_visualize_cli_val_batch(tmp_path: Path):
    if not (DATA / "val.txt").is_file():
        pytest.skip("generated dataset not present")

    # Test run_visualization directly on a 3-image validation slice to keep unit tests fast
    val_names = [Path(line.strip()).name for line in (DATA / "val.txt").read_text().splitlines() if line.strip()][:3]
    val_paths = [DATA / "images" / name for name in val_names]
    out_dir = tmp_path / "out_batch"

    summary = run_visualization(val_paths, output_dir=out_dir, data_dir=DATA, mode="val", open_first=False)
    assert summary["total_images"] == 3
    for name in val_names:
        stem = Path(name).stem
        assert (out_dir / f"{stem}_annotated.png").is_file()
    assert (out_dir / "restock_report.txt").is_file()
    assert (out_dir / "detection_results.json").is_file()
