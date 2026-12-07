"""Unit tests for shelf.experimental_localizer covering variable shelves, EXIF rotation, tilt, large images, and invalid inputs."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from shelf import experimental_localizer as exp


def _build_variable_shelf_image(
    size: tuple[int, int],
    n_shelves: int,
    tilt_deg: float = 0.0,
    with_packs: bool = True,
) -> Image.Image:
    """Create a synthetic shelf image with n_shelves horizontal or tilted bays."""
    w, h = size
    img = Image.new("RGB", (w, h), (55, 80, 68))
    draw = ImageDraw.Draw(img)

    top_margin = int(0.06 * h)
    bot_margin = int(0.06 * h)
    usable_h = h - top_margin - bot_margin
    step = usable_h / float(n_shelves)
    rail_h = max(4, int(0.022 * h))

    for i in range(n_shelves + 1):
        y = int(round(top_margin + i * step))
        draw.rectangle([0, y, w, min(h, y + rail_h)], fill=(215, 215, 220))

    if with_packs:
        pack_w = max(20, int(0.08 * w))
        gap_w = max(6, int(0.02 * w))
        for i in range(n_shelves):
            y1 = int(round(top_margin + i * step)) + rail_h
            y2 = int(round(top_margin + (i + 1) * step))
            pack_h = max(12, int(0.65 * (y2 - y1)))
            x = int(0.05 * w)
            idx = 0
            while x + pack_w < int(0.95 * w):
                # Leave a clear empty gap in the middle of each shelf
                if idx != 3:
                    color = (220, 120, 45) if idx % 2 == 0 else (70, 145, 90)
                    draw.rectangle([x, y2 - pack_h, x + pack_w, y2], fill=color)
                x += pack_w + gap_w
                idx += 1

    if abs(tilt_deg) > 0.1:
        img = img.rotate(-tilt_deg, resample=Image.Resampling.BILINEAR, fillcolor=(55, 80, 68))
    return img


@pytest.mark.parametrize("n_shelves", [2, 3, 5])
def test_localize_variable_shelf_counts(tmp_path: Path, n_shelves: int):
    img = _build_variable_shelf_image((800, 750), n_shelves=n_shelves)
    p = tmp_path / f"shelves_{n_shelves}.jpg"
    img.save(p, quality=95)

    loc = exp.localize_shelves(p)
    loc.pop("_work_context", None)

    assert loc["status"] == "localized"
    assert loc["localization_confidence"] >= 0.55
    assert len(loc["shelf_bays"]) == n_shelves
    assert loc["upright_size"] == (800, 750)


def test_exif_rotation_preserved_and_mapped_to_raw_coords(tmp_path: Path):
    # Upright scene is 640x480 with 3 shelves; store rotated 90 deg CCW + EXIF Orientation=6 (rotate 90 CW to view upright).
    upright = _build_variable_shelf_image((640, 480), n_shelves=3)
    raw_stored = upright.rotate(90, expand=True)  # 480x640 raw pixels
    exif = Image.Exif()
    exif[exp.EXIF_ORIENTATION_TAG] = 6  # Viewer rotates 90 CW -> 640x480 upright

    p = tmp_path / "rotated_exif6.jpg"
    raw_stored.save(p, exif=exif.tobytes(), quality=95)

    res = exp.run_experimental_detection(p)
    loc = res["localization"]
    assert loc["exif_orientation"] == 6
    assert loc["raw_size"] == (480, 640)
    assert loc["upright_size"] == (640, 480)
    assert loc["status"] == "localized"
    assert len(loc["shelf_bays"]) == 3
    assert len(res["detections"]) > 0

    # Verify inverse mapping from EXIF-upright to raw stored bounds [0..480, 0..640]
    for det in res["detections"]:
        rx1, ry1, rx2, ry2 = exp.upright_box_to_raw(
            det["box"], loc["exif_orientation"], loc["upright_size"]
        )
        assert 0.0 <= rx1 < rx2 <= 480.0
        assert 0.0 <= ry1 < ry2 <= 640.0


def test_perspective_tilt_localization(tmp_path: Path):
    tilted = _build_variable_shelf_image((900, 700), n_shelves=3, tilt_deg=4.0)
    p = tmp_path / "tilted_4deg.jpg"
    tilted.save(p, quality=95)

    res = exp.run_experimental_detection(p)
    loc = res["localization"]
    assert loc["status"] in ("localized", "uncertain")
    assert abs(loc["tilt_deg"]) >= 2.0
    assert len(loc["shelf_bays"]) >= 2
    assert len(res["detections"]) > 0


def test_large_image_dimensions_cover_full_width_and_lower_shelves(tmp_path: Path):
    large = _build_variable_shelf_image((2400, 1800), n_shelves=4)
    p = tmp_path / "large_2400x1800.jpg"
    large.save(p, quality=95)

    res = exp.run_experimental_detection(p)
    loc = res["localization"]
    dets = res["detections"]
    assert loc["status"] == "localized"
    assert loc["upright_size"] == (2400, 1800)
    assert any(b["y2"] > 1000 for b in loc["shelf_bays"])
    assert any(d["box"][3] > 1000 for d in dets)
    # Gap boxes must NOT be clamped to 640 px width
    assert any(d["label"] == "gap" and d["box"][2] > 640 for d in dets)


def test_invalid_and_blank_images_never_use_hardcoded_fallback(tmp_path: Path):
    missing = tmp_path / "does_not_exist.jpg"
    res_missing = exp.run_experimental_detection(missing)
    assert res_missing["localization"]["status"] == "failed"
    assert res_missing["detections"] == []

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not an image")
    res_corrupt = exp.run_experimental_detection(corrupt)
    assert res_corrupt["localization"]["status"] == "failed"
    assert res_corrupt["detections"] == []

    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (10, 10), (120, 120, 120)).save(tiny)
    res_tiny = exp.run_experimental_detection(tiny)
    assert res_tiny["localization"]["status"] == "failed"
    assert res_tiny["detections"] == []

    blank = tmp_path / "uniform_wall.png"
    Image.new("RGB", (800, 600), (200, 200, 200)).save(blank)
    res_blank = exp.run_experimental_detection(blank)
    assert res_blank["localization"]["status"] == "failed"
    assert res_blank["localization"]["shelf_bays"] == []
    assert res_blank["detections"] == []


def test_comparative_runner_on_mixed_categories(tmp_path: Path):
    from shelf.compare_real_world import run_comparison

    in_dir = tmp_path / "ext"
    out_dir = tmp_path / "cmp"
    (in_dir / "empty").mkdir(parents=True)
    (in_dir / "partially_empty").mkdir(parents=True)

    _build_variable_shelf_image((1200, 900), n_shelves=3, with_packs=False).save(in_dir / "empty" / "e1.jpg")
    _build_variable_shelf_image((1200, 900), n_shelves=3, with_packs=True).save(in_dir / "partially_empty" / "p1.jpg")

    summary = run_comparison(in_dir, out_dir, save_side_by_side=True)
    assert summary["total_images"] == 2
    assert summary["ground_truth_available"] is False
    assert (out_dir / "comparison_summary.csv").is_file()
    assert (out_dir / "comparison_summary.json").is_file()
    assert (out_dir / "side_by_side" / "empty" / "e1_compare.png").is_file()
    assert (out_dir / "side_by_side" / "partially_empty" / "p1_compare.png").is_file()


def test_closeup_single_bay_localized(tmp_path: Path):
    """A close-up single shelf bay spanning ~68% of frame height must localize cleanly."""
    w, h = 1200, 800
    img = Image.new("RGB", (w, h), (55, 80, 68))
    draw = ImageDraw.Draw(img)
    # Top rail at y=110, bottom rail at y=654 -> bay_h = 544 (68% of height)
    draw.rectangle([0, 96, w, 118], fill=(220, 220, 225))
    draw.rectangle([0, 650, w, 678], fill=(220, 220, 225))
    for idx, x in enumerate((80, 260, 440, 820, 1000)):
        draw.rectangle([x, 260, x + 130, 650], fill=(210, 120, 45) if idx % 2 == 0 else (65, 155, 85))

    p = tmp_path / "closeup_single_bay.jpg"
    img.save(p, quality=95)

    res = exp.run_experimental_detection(p)
    loc = res["localization"]
    assert loc["status"] == "localized"
    assert len(loc["shelf_bays"]) == 1
    assert loc["shelf_bays"][0]["y2"] - loc["shelf_bays"][0]["y1"] >= 0.55 * h
    assert any(d["label"] != "gap" for d in res["detections"])


def test_mixed_perspective_rows_localized(tmp_path: Path):
    """Shelf rows with differing apparent angles (converging perspective) should localize multiple bays."""
    w, h = 1000, 800
    img = Image.new("RGB", (w, h), (55, 80, 68))
    draw = ImageDraw.Draw(img)
    # Top rail tilted -8 deg, middle rail 0 deg, bottom rail +8 deg
    rails = [(120, -8.0), (390, 0.0), (680, 8.0)]
    for y_mid, ang in rails:
        dy = (w * 0.5) * np.tan(np.radians(ang))
        draw.line([(0, y_mid + dy), (w, y_mid - dy)], fill=(220, 220, 225), width=14)
    # Draw packs inside both bays
    for x in range(80, 900, 120):
        draw.rectangle([x, 210, x + 80, 380], fill=(220, 130, 45))
        draw.rectangle([x, 470, x + 80, 650], fill=(70, 150, 90))

    p = tmp_path / "converging_perspective.jpg"
    img.save(p, quality=95)

    res = exp.run_experimental_detection(p)
    loc = res["localization"]
    assert loc["status"] == "localized"
    assert len(loc["shelf_bays"]) >= 2


def test_white_sign_and_pegboard_filtering():
    """Verify white printed signs are rejected as gaps and pegboard-like regions as products."""
    sign = Image.new("RGB", (200, 150), (242, 240, 236))
    draw = ImageDraw.Draw(sign)
    for y in range(20, 130, 22):
        draw.rectangle([20, y, 180, y + 8], fill=(25, 25, 25))
    assert exp._is_white_paper_sign(np.asarray(sign, dtype=np.float32)) is True

    empty_back = np.full((150, 200, 3), 85.0, dtype=np.float32)
    assert exp._is_white_paper_sign(empty_back) is False

    # Low-chroma metallic wire lip / pegboard artifact (< 42% bay height, grey, horizontal bars)
    peg_crop = np.full((40, 120, 3), 140.0, dtype=np.float32)
    peg_crop[::6, :, :] = 70.0
    fg_crop = np.ones((40, 120), dtype=bool)
    assert exp._is_pegboard_or_noise(peg_crop, fg_crop, ph=40, bay_h=120) is True


def test_apply_nms_removes_overlapping_duplicates():
    """Overlapping detections above IoU threshold must be suppressed keeping highest confidence."""
    dets = [
        {"label": "product", "box": [100.0, 100.0, 220.0, 240.0], "score": 0.85},
        {"label": "Cereal", "box": [108.0, 104.0, 224.0, 242.0], "score": 0.62},  # high overlap product
        {"label": "product", "box": [300.0, 100.0, 420.0, 240.0], "score": 0.78},  # distinct
        {"label": "gap", "box": [500.0, 100.0, 580.0, 240.0], "score": 0.81},
        {"label": "gap", "box": [505.0, 102.0, 584.0, 240.0], "score": 0.64},  # overlapping gap
    ]
    kept = exp.apply_nms(dets, iou_thresh=0.45)
    assert len(kept) == 3
    assert [d["score"] for d in kept] == [0.85, 0.81, 0.78]


def test_top_shelf_detection_and_generic_product_label(tmp_path: Path):
    """Top bay above the first horizontal rail must be detected and labeled as generic 'product'."""
    w, h = 1600, 1200
    img = Image.new("RGB", (w, h), (55, 75, 65))
    draw = ImageDraw.Draw(img)
    # 3 shelves with first rail at y=360 (top shelf sits in 0..360!)
    for y in (360, 740, 1120):
        draw.rectangle([0, y, w, y + 22], fill=(230, 230, 235))
    # Draw wide bright-orange/mixed bulk-like tubs on top, middle, and bottom shelves
    for y_base in (360, 740, 1120):
        for x in (80, 440, 800, 1160):
            draw.rectangle([x, y_base - 230, x + 280, y_base], fill=(245, 145, 35))

    p = tmp_path / "top_shelf_bulk.jpg"
    img.save(p, quality=95)

    res = exp.run_experimental_detection(p, label_mode="generic_product")
    loc = res["localization"]
    dets = res["detections"]
    assert loc["status"] == "localized"
    assert any(b["y1"] < 200 for b in loc["shelf_bays"])
    assert any(d["box"][1] < 250 for d in dets)
    assert all(d["label"] in ("product", "gap") for d in dets)
    assert any(d["label"] == "product" for d in dets)


@pytest.mark.parametrize("size", [(800, 600), (1600, 1200), (3200, 2400)])
def test_multiple_resolutions_scale_consistently(tmp_path: Path, size: tuple[int, int]):
    img = _build_variable_shelf_image(size, n_shelves=3, with_packs=True)
    p = tmp_path / f"res_{size[0]}x{size[1]}.jpg"
    img.save(p, quality=95)

    res = exp.run_experimental_detection(p, label_mode="generic_product")
    assert res["localization"]["status"] == "localized"
    assert len(res["localization"]["shelf_bays"]) == 3
    assert len(res["detections"]) > 0
    assert any(d["box"][3] > 0.65 * size[1] for d in res["detections"])


def test_empty_shelf_across_levels_without_false_products(tmp_path: Path):
    """Uniform grey empty shelf bays should not generate false products."""
    img = _build_variable_shelf_image((1200, 900), n_shelves=3, with_packs=False)
    p = tmp_path / "empty_3level.jpg"
    img.save(p, quality=95)

    res = exp.run_experimental_detection(p, label_mode="generic_product")
    assert res["localization"]["status"] in ("localized", "uncertain", "failed")
    # Uniform empty shelf has no colorful packs
    assert all(d["label"] == "gap" for d in res["detections"])
