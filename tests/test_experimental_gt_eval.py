"""Unit tests for the external manual ground-truth evaluation workflow."""
import json
from pathlib import Path

from PIL import Image
import pytest

from shelf import experimental_gt_eval as gte


def test_init_template_and_reject_unreviewed_eval(tmp_path: Path):
    ext_dir = tmp_path / "ext"
    for cat in ("empty", "partially_empty", "fully_stocked", "difficult"):
        (ext_dir / cat).mkdir(parents=True)
        Image.new("RGB", (640, 480), (100, 100, 100)).save(ext_dir / cat / f"{cat}_01.jpg")

    gt_file = tmp_path / "gt" / "annotations.json"
    out_dir = tmp_path / "gt_out"

    gte.main(["--external-dir", str(ext_dir), "--gt", str(gt_file), "--init-template", "--per-category", "1"])
    assert gt_file.is_file()
    data = json.loads(gt_file.read_text(encoding="utf-8"))
    assert len(data["images"]) == 4
    assert all(entry["review_status"] == "unreviewed" for entry in data["images"].values())

    # Must stop evaluation with a clear error when 0 images are reviewed
    with pytest.raises(ValueError, match="No reviewed images"):
        gte.evaluate_against_ground_truth(gt_file, external_dir=ext_dir)

    with pytest.raises(SystemExit) as exc:
        gte.main(["--external-dir", str(ext_dir), "--gt", str(gt_file), "--output", str(out_dir)])
    assert exc.value.code == 1
    assert not (out_dir / "gt_evaluation_results.json").exists()


def test_ground_truth_metrics_precision_recall_f1_map(tmp_path: Path):
    ext_dir = tmp_path / "ext"
    (ext_dir / "partially_empty").mkdir(parents=True)
    (ext_dir / "empty").mkdir(parents=True)
    p1 = ext_dir / "partially_empty" / "img1.jpg"
    p2 = ext_dir / "empty" / "img2.jpg"
    Image.new("RGB", (640, 480), (80, 80, 80)).save(p1)
    Image.new("RGB", (640, 480), (80, 80, 80)).save(p2)

    gt_file = tmp_path / "annotations.json"
    gt_payload = {
        "images": {
            "partially_empty/img1.jpg": {
                "category": "partially_empty",
                "review_status": "reviewed",
                "annotations": [
                    {"label": "Biscuits", "box": [10, 50, 80, 120]},
                    {"label": "gap", "box": [100, 50, 160, 120]},
                ],
            },
            "empty/img2.jpg": {
                "category": "empty",
                "review_status": "reviewed",
                "annotations": [
                    {"label": "gap", "box": [20, 40, 90, 110]},
                ],
            },
        }
    }
    gt_file.write_text(json.dumps(gt_payload), encoding="utf-8")

    # Deterministic stub detector: 2 TP (Biscuits + gap on img1), 1 FP (gap on img1), 1 FN (gap on img2)
    def stub_detect(path: Path):
        if Path(path).name == "img1.jpg":
            return [
                {"label": "Biscuits", "box": [10, 50, 80, 120], "score": 0.90},
                {"label": "gap", "box": [100, 50, 160, 120], "score": 0.85},
                {"label": "gap", "box": [300, 50, 360, 120], "score": 0.70},  # FP
            ]
        return []  # FN on img2

    res = gte.evaluate_against_ground_truth(
        gt_file,
        external_dir=ext_dir,
        label_mode="synthetic_classes",
        detect_fn_override=stub_detect,
    )
    assert res["status"] == "evaluated"
    assert res["total_images"] == 2
    assert res["reviewed_images"] == 2
    assert res["unreviewed_images"] == 0
    assert res["reviewed_zero_box_images"] == 0
    assert res["overall"]["tp"] == 2
    assert res["overall"]["fp"] == 1
    assert res["overall"]["fn"] == 1
    assert res["overall"]["precision"] == round(2 / 3, 4)
    assert res["overall"]["recall"] == round(2 / 3, 4)
    assert res["overall"]["f1"] == round(2 / 3, 4)
    assert res["products_aggregate"]["f1"] == 1.0
    assert res["gap"]["tp"] == 1
    assert res["gap"]["fp"] == 1
    assert res["gap"]["fn"] == 1
    assert res["by_category"]["partially_empty"]["overall"]["recall"] == 1.0
    assert res["by_category"]["empty"]["overall"]["recall"] == 0.0
    assert 0.0 <= res["map50_present_classes"] <= 1.0


def test_raw_box_to_upright_round_trip_all_orientations():
    from shelf.experimental_localizer import raw_box_to_upright, upright_box_to_raw

    upright_size = (640, 480)
    box = [40.0, 55.0, 120.0, 180.0]
    for orient in range(1, 9):
        raw_size = (480, 640) if orient in (5, 6, 7, 8) else (640, 480)
        raw_box = upright_box_to_raw(box, orient, upright_size)
        back = raw_box_to_upright(raw_box, orient, raw_size)
        assert back == box


def test_visualize_gt_and_bounds_warnings(tmp_path: Path):
    ext_dir = tmp_path / "ext"
    (ext_dir / "empty").mkdir(parents=True)
    img_p = ext_dir / "empty" / "e1.jpg"
    Image.new("RGB", (640, 480), (70, 90, 80)).save(img_p)

    gt_file = tmp_path / "annotations.json"
    gt_file.write_text(
        json.dumps({
            "images": {
                "empty/e1.jpg": {
                    "category": "empty",
                    "annotations": [
                        {"label": "gap", "box": [20, 40, 80, 120]},
                        {"label": "product", "box": [100, 40, 700, 120]},  # exceeds width 640 -> warning
                    ],
                }
            }
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "gt_out"
    gte.main(["--external-dir", str(ext_dir), "--gt", str(gt_file), "--output", str(out_dir), "--visualize-gt"])

    assert (out_dir / "gt_preview" / "empty" / "e1_gt.png").is_file()
    summary = json.loads((out_dir / "gt_preview_summary.json").read_text(encoding="utf-8"))
    assert summary["labelled_images"] == 1
    assert summary["total_gt_boxes"] == 2
    assert len(summary["warnings"]) == 1
    assert "exceeds upright bounds" in summary["warnings"][0]


def test_compare_baseline_vs_experimental_gt_and_unreviewed_guard(tmp_path: Path):
    from tests.test_experimental_localizer import _build_variable_shelf_image

    ext_dir = tmp_path / "ext"
    (ext_dir / "partially_empty").mkdir(parents=True)
    p1 = ext_dir / "partially_empty" / "s1.jpg"
    # Store rotated 90 deg CCW with EXIF Orientation=6 so baseline alignment is exercised
    upright = _build_variable_shelf_image((640, 480), n_shelves=3, with_packs=True)
    exif = Image.Exif()
    exif[274] = 6
    upright.rotate(90, expand=True).save(p1, exif=exif.tobytes(), quality=95)

    gt_file = tmp_path / "annotations.json"
    out_dir = tmp_path / "gt_cmp"

    # 1. Legacy unreviewed GT (no review_status) must stop evaluation with SystemExit(1)
    gt_file.write_text(
        json.dumps({"images": {"partially_empty/s1.jpg": {"category": "partially_empty", "annotations": []}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc:
        gte.main(["--external-dir", str(ext_dir), "--gt", str(gt_file), "--output", str(out_dir), "--compare"])
    assert exc.value.code == 1
    assert not (out_dir / "gt_comparison.json").exists()

    # 2. Reviewed GT with generic 'product' and 'gap' boxes produces complete reports & triplets
    gt_file.write_text(
        json.dumps({
            "images": {
                "partially_empty/s1.jpg": {
                    "category": "partially_empty",
                    "review_status": "reviewed",
                    "annotations": [
                        {"label": "product", "box": [30, 80, 85, 160]},
                        {"label": "gap", "box": [220, 80, 280, 160]},
                    ],
                }
            }
        }),
        encoding="utf-8",
    )
    gte.main([
        "--external-dir", str(ext_dir),
        "--gt", str(gt_file),
        "--output", str(out_dir),
        "--label-mode", "generic_product",
        "--compare",
    ])
    cmp_json = json.loads((out_dir / "gt_comparison.json").read_text(encoding="utf-8"))
    assert cmp_json["status"] == "evaluated"
    assert cmp_json["experimental_label_mode"] == "generic_product"
    assert cmp_json["reviewed_images"] == 1
    assert "product_vs_gap" in cmp_json["baseline"]
    assert "product_vs_gap" in cmp_json["experimental"]
    assert (out_dir / "gt_comparison.csv").is_file()
    assert (out_dir / "gt_comparison_report.md").is_file()
    assert (out_dir / "visualizations" / "partially_empty" / "s1_gt_compare.png").is_file()


def test_unreviewed_excluded_and_reviewed_zero_boxes_included(tmp_path: Path):
    ext_dir = tmp_path / "ext"
    (ext_dir / "empty").mkdir(parents=True)
    (ext_dir / "difficult").mkdir(parents=True)
    p_rev_zero = ext_dir / "empty" / "rev_zero.jpg"
    p_unrev = ext_dir / "difficult" / "unrev.jpg"
    Image.new("RGB", (640, 480), (90, 90, 90)).save(p_rev_zero)
    Image.new("RGB", (640, 480), (90, 90, 90)).save(p_unrev)

    gt_file = tmp_path / "annotations.json"
    gt_file.write_text(
        json.dumps({
            "images": {
                "empty/rev_zero.jpg": {
                    "category": "empty",
                    "review_status": "reviewed",
                    "annotations": [],
                },
                "difficult/unrev.jpg": {
                    "category": "difficult",
                    "review_status": "unreviewed",
                    "annotations": [{"label": "product", "box": [10, 10, 80, 80]}],
                },
            }
        }),
        encoding="utf-8",
    )

    seen = []

    def stub_detect(path: Path):
        seen.append(Path(path).name)
        return [{"label": "product", "box": [20, 20, 70, 70], "score": 0.9}]

    res = gte.evaluate_against_ground_truth(
        gt_file, external_dir=ext_dir, label_mode="generic_product", detect_fn_override=stub_detect
    )
    assert seen == ["rev_zero.jpg"]
    assert res["total_images"] == 2
    assert res["reviewed_images"] == 1
    assert res["unreviewed_images"] == 1
    assert res["reviewed_zero_box_images"] == 1
    assert res["overall"]["tp"] == 0
    assert res["overall"]["fp"] == 1
    assert res["overall"]["fn"] == 0
    assert res["map50_present_classes"] is None


def test_generic_product_label_mode_consistency(tmp_path: Path):
    from tests.test_experimental_localizer import _build_variable_shelf_image

    ext_dir = tmp_path / "ext"
    (ext_dir / "fully_stocked").mkdir(parents=True)
    p1 = ext_dir / "fully_stocked" / "stocked.jpg"
    _build_variable_shelf_image((640, 480), n_shelves=3, with_packs=True).save(p1)

    gt_file = tmp_path / "annotations.json"
    gt_file.write_text(
        json.dumps({
            "images": {
                "fully_stocked/stocked.jpg": {
                    "category": "fully_stocked",
                    "review_status": "reviewed",
                    "annotations": [
                        {"label": "Biscuits", "box": [30, 80, 85, 160]},
                    ],
                }
            }
        }),
        encoding="utf-8",
    )

    res = gte.evaluate_against_ground_truth(
        gt_file,
        external_dir=ext_dir,
        detector_name="experimental",
        label_mode="generic_product",
    )
    assert res["label_mode"] == "generic_product"
    # GT Biscuits is mapped to generic "product" in generic_product mode
    assert "product" in res["per_class"]
    assert "Biscuits" not in res["per_class"]
    assert res["present_classes"] == ["product"]
    p_stats = res["per_class"]["product"]
    assert p_stats["tp"] + p_stats["fn"] == 1
    # Experimental predictions must never emit synthetic class names in generic_product mode
    assert not any(
        cls in res["per_class"]
        for cls in ("Biscuits", "Chips", "Juice", "Pasta", "Rice", "Oil")
    )
