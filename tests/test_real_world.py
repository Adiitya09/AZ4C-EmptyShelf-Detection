"""Unit and integration tests for the real-world CCTV testing module."""
import csv
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from shelf import real_world_test as rwt


def _make_shelf_like_image(path: Path, size: tuple[int, int] = (640, 480)) -> None:
    """Create a valid RGB image with horizontal boards and sample packs."""
    img = Image.new("RGB", size, (60, 90, 75))
    draw = ImageDraw.Draw(img)
    board = (205, 205, 210)
    draw.rectangle([0, 0, size[0], 11], fill=board)
    for y2 in (114, 229, 344, 459):
        draw.rectangle([0, y2, size[0], min(size[1], y2 + 13)], fill=board)
    for x in (10, 63, 170):
        draw.rectangle([x, 48, x + 46, 114], fill=(85, 40, 120))
    img.save(path)


def test_ensure_dirs_and_collect_images(tmp_path: Path):
    dirs = rwt.ensure_real_world_dirs(tmp_path / "rw")
    assert set(dirs.keys()) == {"images", "videos", "outputs", "reports"}
    for d in dirs.values():
        assert d.is_dir()

    (dirs["images"] / "cam1.jpg").write_bytes(b"a")
    (dirs["images"] / "cam2.JPEG").write_bytes(b"b")
    (dirs["images"] / "cam3.png").write_bytes(b"c")
    (dirs["images"] / "notes.txt").write_text("ignore", encoding="utf-8")

    found = rwt.collect_images(dirs["images"])
    assert [p.name for p in found] == ["cam1.jpg", "cam2.JPEG", "cam3.png"]

    with pytest.raises(ValueError):
        rwt.collect_images(dirs["images"] / "notes.txt")


def test_batch_handles_valid_and_corrupt_images_and_writes_reports(tmp_path: Path):
    in_dir = tmp_path / "images"
    out_dir = tmp_path / "outputs"
    rep_dir = tmp_path / "reports"
    in_dir.mkdir()

    valid_jpg = in_dir / "cctv_01.jpg"
    valid_png = in_dir / "cctv_02.png"
    corrupt_jpg = in_dir / "corrupt.jpg"
    tiny_jpg = in_dir / "tiny.jpg"

    _make_shelf_like_image(valid_jpg, (640, 480))
    _make_shelf_like_image(valid_png, (800, 600))
    corrupt_jpg.write_bytes(b"not a real jpeg file")
    Image.new("RGB", (4, 4), (0, 0, 0)).save(tiny_jpg)

    rwt.main([
        "--input", str(in_dir),
        "--output", str(out_dir),
        "--reports", str(rep_dir),
    ])

    assert (out_dir / "cctv_01_annotated.png").is_file()
    assert (out_dir / "cctv_02_annotated.png").is_file()
    assert not (out_dir / "corrupt_annotated.png").exists()

    json_path = rep_dir / "detection_results.json"
    csv_path = rep_dir / "real_world_summary.csv"
    txt_path = rep_dir / "restock_report.txt"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert txt_path.is_file()

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["evaluation_type"] == "real_world_experimental"
    assert summary["ground_truth_available"] is False
    assert "map50" not in summary
    assert summary["total_images"] == 4
    assert summary["successful_images"] == 2
    assert summary["failed_images"] == 2
    assert summary["avg_processing_ms_per_image"] is not None

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    statuses = {r["image_name"]: r["status"] for r in rows}
    assert statuses == {
        "cctv_01.jpg": "ok",
        "cctv_02.png": "ok",
        "corrupt.jpg": "failed",
        "tiny.jpg": "failed",
    }

    report_text = txt_path.read_text(encoding="utf-8")
    assert "cctv_01.jpg" in report_text
    assert "cctv_02.png" in report_text


def test_video_missing_backend_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"fake")
    monkeypatch.setattr(rwt.shutil, "which", lambda _: None)
    monkeypatch.setitem(__import__("sys").modules, "cv2", None)

    with pytest.raises(RuntimeError, match="opencv-python|ffmpeg"):
        rwt._extract_video_frames(vid, tmp_path / "frames", frame_interval=15)


def test_video_cli_with_extracted_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"fake")
    out_dir = tmp_path / "outputs"
    rep_dir = tmp_path / "reports"

    def fake_extract(video_path: Path, frames_dir: Path, frame_interval: int = 30, max_frames=None):
        frames_dir.mkdir(parents=True, exist_ok=True)
        f1 = frames_dir / "sample_frame_000000.jpg"
        f2 = frames_dir / "sample_frame_000030.jpg"
        _make_shelf_like_image(f1)
        _make_shelf_like_image(f2)
        return [f1, f2]

    monkeypatch.setattr(rwt, "_extract_video_frames", fake_extract)

    rwt.main([
        "--video", str(vid),
        "--output", str(out_dir),
        "--reports", str(rep_dir),
        "--frame-interval", "30",
    ])

    assert (out_dir / "sample_frame_000000_annotated.png").is_file()
    assert (out_dir / "sample_frame_000030_annotated.png").is_file()
    summary = json.loads((rep_dir / "detection_results.json").read_text(encoding="utf-8"))
    assert summary["source_type"] == "video"
    assert summary["total_images"] == 2
    assert summary["successful_images"] == 2


def test_real_world_experimental_detector_mode(tmp_path: Path):
    """Explicit --detector experimental saves shelf regions, generic product labels, and non-overlapping boxes."""
    in_dir = tmp_path / "images"
    out_dir = tmp_path / "outputs_exp"
    rep_dir = tmp_path / "reports_exp"
    in_dir.mkdir()

    img_p = in_dir / "real_sample.jpg"
    _make_shelf_like_image(img_p, (1280, 960))

    rwt.main([
        "--input", str(img_p),
        "--output", str(out_dir),
        "--reports", str(rep_dir),
        "--detector", "experimental",
    ])

    assert (out_dir / "real_sample_annotated.png").is_file()
    summary = json.loads((rep_dir / "detection_results.json").read_text(encoding="utf-8"))
    assert summary["detector"] == "experimental"
    assert summary["label_mode"] == "generic_product"
    assert summary["ground_truth_available"] is False
    img_rec = summary["images"][0]
    assert "localization" in img_rec
    assert img_rec["localization"]["status"] in ("localized", "uncertain", "failed")
    assert all(d["label"] in ("product", "gap") for d in img_rec["detections"])
