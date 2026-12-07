"""Additional unit and integration tests for shelf.detector and end-to-end pipeline."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from shelf import CLASSES, detect, restock
from shelf.eval import evaluate_detector

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def test_detect_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        detect("non_existent_shelf_image.jpg")


def test_detect_handles_empty_uniform_shelf(tmp_path: Path):
    """An empty shelf with boards and back wall but zero packs should return valid schema without crashing."""
    img = Image.new("RGB", (640, 480), (65, 95, 75))
    draw = ImageDraw.Draw(img)
    board = (205, 205, 210)
    draw.rectangle([0, 0, 640, 11], fill=board)
    for y2 in (114, 229, 344, 459):
        draw.rectangle([0, y2, 640, y2 + 13], fill=board)
    p = tmp_path / "empty.jpg"
    img.save(p)

    dets = detect(p)
    assert isinstance(dets, list)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        assert d["label"] in CLASSES and x1 < x2 and y1 < y2 and 0.0 <= d["score"] <= 1.0


def test_detect_splits_adjacent_gaps_and_survives_shadow_blur(tmp_path: Path):
    """Two adjacent empty facings under shadow + blur should produce two separate gap boxes."""
    img = Image.new("RGB", (640, 480), (60, 90, 75))
    draw = ImageDraw.Draw(img)
    board = (210, 210, 215)
    draw.rectangle([0, 0, 640, 11], fill=board)
    draw.rectangle([0, 114, 640, 127], fill=board)
    draw.rectangle([0, 229, 640, 242], fill=board)
    draw.rectangle([0, 344, 640, 357], fill=board)
    draw.rectangle([0, 459, 640, 480], fill=board)

    # Shelf 1: Tea packs on left and right, leaving ~108 px for 2 adjacent Tea gaps (2*46 + 3*7 = 113)
    for x in (10, 63, 232, 285, 338, 391, 444, 497, 550):
        draw.rectangle([x, 48, x + 46, 114], fill=(85, 40, 120), outline=(60, 28, 84))
        draw.rectangle([x, 88, x + 46, 98], fill=(215, 175, 60))

    # Apply directional shadow and mild blur
    arr = np.asarray(img, dtype=np.float32)
    arr[:, 100:260, :] *= 0.65
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    p = tmp_path / "adjacent_gaps.jpg"
    img.save(p, quality=90)

    dets = detect(p)
    gaps_s1 = [
        d for d in dets
        if d["label"] == "gap" and d["score"] >= 0.5 and 12 <= (d["box"][1] + d["box"][3]) / 2 < 114
    ]
    assert len(gaps_s1) == 2
    assert gaps_s1[0]["box"][2] <= gaps_s1[1]["box"][0] + 5


def test_end_to_end_validation_benchmark():
    if not (DATA / "val.txt").exists():
        pytest.skip("generated dataset not present")
    val_names = [Path(l.strip()).name for l in (DATA / "val.txt").read_text().splitlines() if l.strip()]
    res = evaluate_detector(detect, DATA, val_names)

    assert res["map50"] >= 0.90
    assert res["shelf_gap_accuracy"] >= 0.90
    assert res["restock_f1"] >= 0.90
    assert res["total_time_s"] < 60.0
