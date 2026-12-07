"""Unit and integration tests for shelf.annotate_gt gallery and interactive UI."""
import http.client
import json
import threading
import urllib.parse
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from shelf import annotate_gt as agt


def _setup_sample_gt(tmp_path: Path) -> tuple[Path, Path]:
    ext_dir = tmp_path / "ext"
    (ext_dir / "empty").mkdir(parents=True)
    (ext_dir / "partially_empty").mkdir(parents=True)

    # Normal 640x480 image
    Image.new("RGB", (640, 480), (60, 80, 70)).save(ext_dir / "partially_empty" / "p1.jpg")

    # Rotated EXIF=6 image: stored 480x640 -> upright 640x480
    raw = Image.new("RGB", (480, 640), (70, 90, 80))
    exif = Image.Exif()
    exif[274] = 6
    raw.save(ext_dir / "empty" / "e1_rot.jpg", exif=exif.tobytes())

    gt_path = tmp_path / "annotations.json"
    gt_payload = {
        "schema_version": "1.0",
        "classes": ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"],
        "optional_generic_product_label": "product",
        "instructions": "test",
        "images": {
            "empty/e1_rot.jpg": {
                "image_path": (ext_dir / "empty" / "e1_rot.jpg").as_posix(),
                "category": "empty",
                "annotations": [],
            },
            "partially_empty/p1.jpg": {
                "image_path": (ext_dir / "partially_empty" / "p1.jpg").as_posix(),
                "category": "partially_empty",
                "annotations": [],
            },
        },
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return ext_dir, gt_path


def test_gallery_generation_displays_metadata_and_status(tmp_path: Path):
    ext_dir, gt_path = _setup_sample_gt(tmp_path)
    out_dir = tmp_path / "out"

    res = agt.generate_annotation_gallery(gt_path=gt_path, external_dir=ext_dir, output_dir=out_dir)
    assert res["total_images"] == 2
    assert res["labelled_images"] == 0
    assert res["unlabelled_images"] == 2
    assert (out_dir / "annotation_gallery.html").is_file()
    assert (out_dir / "gallery" / "sheet_empty.png").is_file()
    assert (out_dir / "gallery" / "sheet_partially_empty.png").is_file()

    html_text = (out_dir / "annotation_gallery.html").read_text(encoding="utf-8")
    assert "empty/e1_rot.jpg" in html_text
    assert "640 &times; 480" in html_text  # EXIF-upright dimensions
    assert "Unlabelled (0 boxes)" in html_text


def test_validation_and_explicit_confirmation_preserve_empty_entries(tmp_path: Path):
    ext_dir, gt_path = _setup_sample_gt(tmp_path)

    # Unconfirmed save must fail
    with pytest.raises(ValueError, match="explicitly confirmed"):
        agt.save_confirmed_annotations(
            gt_path,
            "empty/e1_rot.jpg",
            [{"label": "gap", "box": [10, 20, 100, 120]}],
            confirmed=False,
            external_dir=ext_dir,
        )

    # Box valid in EXIF-upright 640x480 space (x2=600 > raw width 480!) must succeed
    saved = agt.save_confirmed_annotations(
        gt_path,
        "empty/e1_rot.jpg",
        [
            {"label": "gap", "box": [500, 40, 600, 200]},
            {"label": "product", "box": [20, 40, 120, 200]},
        ],
        confirmed=True,
        external_dir=ext_dir,
    )
    assert saved["annotation_count"] == 2
    assert saved["upright_size"] == [640, 480]

    # Out-of-bounds against upright 640x480 must fail
    with pytest.raises(ValueError, match="exceeds EXIF-upright bounds"):
        agt.save_confirmed_annotations(
            gt_path,
            "empty/e1_rot.jpg",
            [{"label": "gap", "box": [10, 20, 650, 100]}],
            confirmed=True,
            external_dir=ext_dir,
        )

    # Unsupported label must fail
    with pytest.raises(ValueError, match="invalid label"):
        agt.save_confirmed_annotations(
            gt_path,
            "empty/e1_rot.jpg",
            [{"label": "not_a_class", "box": [10, 20, 100, 100]}],
            confirmed=True,
            external_dir=ext_dir,
        )

    # Verify JSON integrity and untouched image still has empty annotations=[]
    reloaded = json.loads(gt_path.read_text(encoding="utf-8"))
    assert len(reloaded["images"]["empty/e1_rot.jpg"]["annotations"]) == 2
    assert reloaded["images"]["partially_empty/p1.jpg"]["annotations"] == []


def test_interactive_http_server_endpoints(tmp_path: Path):
    ext_dir, gt_path = _setup_sample_gt(tmp_path)
    server = agt.start_annotation_server(
        gt_path=gt_path, external_dir=ext_dir, port=0, open_browser=False
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200
        assert b"Confirm &amp; Save Annotations" in body

        conn.request("GET", "/api/images")
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert len(payload["images"]) == 2

        # Served image must be EXIF-upright (640x480), not raw 480x640
        q = urllib.parse.urlencode({"key": "empty/e1_rot.jpg"})
        conn.request("GET", f"/api/image?{q}")
        resp = conn.getresponse()
        img_bytes = resp.read()
        assert resp.status == 200
        with Image.open(BytesIO(img_bytes)) as im:
            assert im.size == (640, 480)

        # Unconfirmed POST /api/save must return 400
        conn.request(
            "POST",
            "/api/save",
            body=json.dumps({
                "key": "partially_empty/p1.jpg",
                "annotations": [{"label": "Juice", "box": [10, 20, 60, 120]}],
                "confirmed": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400

        # Confirmed POST /api/save persists and returns 200
        conn.request(
            "POST",
            "/api/save",
            body=json.dumps({
                "key": "partially_empty/p1.jpg",
                "annotations": [{"label": "Juice", "box": [10, 20, 60, 120]}],
                "confirmed": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw_ok = resp.read()
        assert resp.status == 200
        saved = json.loads(raw_ok.decode("utf-8"))
        assert saved["annotation_count"] == 1
        assert saved["status"] == "labelled"
        conn.close()

        final_json = json.loads(gt_path.read_text(encoding="utf-8"))
        assert final_json["images"]["partially_empty/p1.jpg"]["annotations"] == [
            {"label": "Juice", "box": [10.0, 20.0, 60.0, 120.0]}
        ]
        assert final_json["images"]["empty/e1_rot.jpg"]["annotations"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
