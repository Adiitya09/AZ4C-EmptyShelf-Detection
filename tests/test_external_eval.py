"""Comprehensive unit and integration tests for shelf.external_eval."""
import csv
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from shelf import external_eval as ee


def _make_shelf_image(path: Path, with_packs: bool = True) -> None:
    """Create a synthetic test image inside an isolated temporary folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 480), (60, 90, 75))
    draw = ImageDraw.Draw(img)
    board = (205, 205, 210)
    draw.rectangle([0, 0, 640, 11], fill=board)
    for y2 in (114, 229, 344, 459):
        draw.rectangle([0, y2, 640, y2 + 13], fill=board)
    if with_packs:
        for x in (10, 63, 180):
            draw.rectangle([x, 48, x + 46, 114], fill=(85, 40, 120))
    img.save(path)


def test_recursive_discovery_across_categories(tmp_path: Path):
    ext_dir = tmp_path / "external_test"
    ee.ensure_external_test_dirs(ext_dir)

    _make_shelf_image(ext_dir / "empty" / "e1.jpg", with_packs=False)
    _make_shelf_image(ext_dir / "partially_empty" / "nested" / "p1.JPEG", with_packs=True)
    _make_shelf_image(ext_dir / "fully_stocked" / "f1.png", with_packs=True)
    _make_shelf_image(ext_dir / "difficult" / "sub" / "d1.jpg", with_packs=True)
    _make_shelf_image(ext_dir / "root_photo.jpg", with_packs=True)
    (ext_dir / "empty" / "readme.txt").write_text("ignore me", encoding="utf-8")

    discovered = ee.discover_external_images(ext_dir)
    items = [(rel.as_posix(), cat) for _, cat, rel in discovered]
    assert items == [
        ("difficult/sub/d1.jpg", "difficult"),
        ("empty/e1.jpg", "empty"),
        ("fully_stocked/f1.png", "fully_stocked"),
        ("partially_empty/nested/p1.JPEG", "partially_empty"),
        ("root_photo.jpg", "uncategorized"),
    ]


def test_external_evaluation_preserves_originals_and_handles_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ext_dir = tmp_path / "external_test"
    out_dir = tmp_path / "out_ext"
    ee.ensure_external_test_dirs(ext_dir)

    empty_img = ext_dir / "empty" / "shelf_empty.jpg"
    partial_img = ext_dir / "partially_empty" / "cam1" / "shelf_partial.jpg"
    stocked_img = ext_dir / "fully_stocked" / "shelf_full.png"
    difficult_img = ext_dir / "difficult" / "shelf_diff.jpg"
    corrupt_img = ext_dir / "difficult" / "corrupt.jpg"

    _make_shelf_image(empty_img, with_packs=False)
    _make_shelf_image(partial_img, with_packs=True)
    _make_shelf_image(stocked_img, with_packs=True)
    _make_shelf_image(difficult_img, with_packs=True)
    corrupt_img.write_bytes(b"corrupt jpeg data")

    original_bytes = partial_img.read_bytes()

    # Also verify a runtime inference error on one image does not halt batch evaluation
    real_detect = ee.detect

    def flaky_detect(path: Path):
        if Path(path).name == "shelf_diff.jpg":
            raise RuntimeError("simulated inference error")
        return real_detect(path)

    monkeypatch.setattr(ee, "detect", flaky_detect)

    summary = ee.run_external_evaluation(
        input_dir=ext_dir,
        output_dir=out_dir,
        detector_name="classical",
        max_examples_per_category=2,
    )

    # Original external test image remains byte-identical
    assert partial_img.read_bytes() == original_bytes

    # Ground-truth metrics are explicitly absent
    assert summary["metric_scope"] == "prediction_statistics_only"
    assert summary["ground_truth_available"] is False
    overall = summary["overall_statistics"]
    assert "map50" not in overall
    assert "accuracy" not in overall
    assert overall["total_images"] == 5
    assert overall["successful_images"] == 3
    assert overall["failed_images"] == 2

    # Reproducibility metadata recorded
    repro = summary["reproducibility"]
    assert repro["detector_info"]["detector"] == "classical"
    assert repro["python_version"]
    assert "numpy" in repro["packages"]
    assert repro["timestamp_utc"]

    # Annotated images created preserving relative subfolder structure
    assert (out_dir / "annotated" / "empty" / "shelf_empty_annotated.png").is_file()
    assert (out_dir / "annotated" / "partially_empty" / "cam1" / "shelf_partial_annotated.png").is_file()
    assert (out_dir / "annotated" / "fully_stocked" / "shelf_full_annotated.png").is_file()
    assert not (out_dir / "annotated" / "difficult" / "corrupt_annotated.png").exists()

    # CSV predictions check
    csv_path = out_dir / "predictions.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    by_rel = {r["relative_path"]: r for r in rows}
    assert by_rel["partially_empty/cam1/shelf_partial.jpg"]["status"] == "ok"
    assert by_rel["difficult/corrupt.jpg"]["status"] == "failed"
    assert "UnidentifiedImageError" in by_rel["difficult/corrupt.jpg"]["error"]
    assert by_rel["difficult/shelf_diff.jpg"]["status"] == "failed"
    assert "simulated inference error" in by_rel["difficult/shelf_diff.jpg"]["error"]

    # Markdown report & summary JSON check
    json_path = out_dir / "evaluation_summary.json"
    md_path = out_dir / "evaluation_report.md"
    assert json_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "prediction statistics only" in md_text.lower()
    assert "## Category-Wise Results" in md_text
    assert "## Visual Examples" in md_text
    assert "annotated/partially_empty/cam1/shelf_partial_annotated.png" in md_text


def test_ssdlite_detector_missing_torch_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if "ssdlite_detector" in name:
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="PyTorch and torchvision"):
        ee._resolve_detector("ssdlite")


def test_external_eval_cli_handles_empty_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    ext_dir = tmp_path / "ext_empty"
    out_dir = tmp_path / "out_empty"
    ee.main(["--input", str(ext_dir), "--output", str(out_dir)])

    captured = capsys.readouterr().out
    assert "0 images" in captured
    assert (out_dir / "predictions.csv").is_file()
    assert (out_dir / "evaluation_summary.json").is_file()
    assert (out_dir / "evaluation_report.md").is_file()
