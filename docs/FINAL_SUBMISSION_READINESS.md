# AZ4C Empty Shelf Detection — Final Submission Readiness Report

> **Audit Date:** 2026-12-07 | **Python:** `3.13.5` (`.venv`) | **Git Base:** `892074c` (`main`)

---

## 1. Project Architecture

### Core AZ4C Submission Modules (Protected & Unmodified)
- **`shelf/__init__.py`**: Exports `CLASSES`, `detect`, `restock` (preserving starter signatures).
- **`shelf/detector.py` (`detect`)**: Entry point for Part A; delegates to `detect_classical()` in `shelf/classical.py` and validates `[label, box, score]` outputs against `CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]`.
- **`shelf/classical.py` (`detect_classical`)**: NumPy + Pillow classical computer vision pipeline (column-wise board illumination normalization, horizontal bay segmentation, per-column back-wall subtraction, `(w, h)` + RGB pack classification, and nominal-width gap splitting).
- **`shelf/restock.py` (`restock`)**: Part B restock list generator; filters `"gap"` detections with `score >= 0.5` (defaulting missing `"score"` keys to `1.0`), maps centers `(cx, cy)` to planogram shelves and sections, and emits ordered `"Aisle X, bay Y, shelf Z: N gap(s), restock <Product>"` lines.
- **`shelf/eval.py`**: Offline benchmark harness (`compute_iou_matrix`, `average_precision`, `compute_map50`, `evaluate_detector`).
- **`shelf/ssdlite_detector.py` & `shelf/weights/ssdlite_mobilenetv3.pt` (`14.85 MB`)**: Approach B comparison detector documented in `RESEARCH.md` (requires optional `torch` + `torchvision`; not required by `detect()`).

### Isolated Experimental & Tooling Extensions
- **`shelf/visualize.py`**: Pillow-based bounding-box & gap visualizer (`output/`).
- **`shelf/real_world_test.py`**: Real-world CCTV photo & optional recorded MP4/AVI testing CLI (`real_world/`).
- **`shelf/external_eval.py`**: Recursive evaluation runner over 100 categorized external photos (`data/external_test/` -> `output/external_test/`).
- **`shelf/experimental_localizer.py`**: EXIF-upright, multi-zone local shelf-line localizer (`[-18°, +18°]`), trapezoidal bay rectifier, close-up single-bay handler, and pegboard/sign-filtered detector (`localize_shelves`, `run_experimental_detection`, `detect_experimental`).
- **`shelf/compare_real_world.py`**: Baseline vs. Experimental comparison across 100 external images (`output/external_test_comparison/`).
- **`shelf/experimental_gt_eval.py`**: Manual ground-truth template generator, GT visualizer, and `TP/FP/FN/Precision/Recall/F1/mAP@0.5` comparator (`data/external_test_gt/`, `output/external_test_gt/`).
- **`shelf/annotate_gt.py`**: Grouped visual annotation gallery (`--gallery`) and local HTTP + HTML5 `<canvas>` interactive bounding-box annotator (`--serve`) with EXIF-upright coordinate enforcement.
- **`docs/ANNOTATION_GUIDE.md`**: Manual labeling instructions for external shelf imagery.

---

## 2. Implemented Functionality & Privacy / Ignore Hygiene
- **Core requirements (`requirements.txt`):** `numpy`, `Pillow`, `pytest` (verified on Python `3.13.5`: `numpy==2.5.5`, `pillow==13.0.0`, `pytest==9.2.0`).
- **Git exclusions (`.gitignore`):** Excludes `data/shelves/`, `data/external_test/`, `data/external_test_gt/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `runs/`, `output/`, and `real_world/`.
- **Secret / local-path audit:** Zero exposed invitation emails, API keys, credentials, or local machine paths across tracked source/test/doc files.

---

## 3. Verified Test & Benchmark Results

### Automated Test Suite (`python -m pytest -v`)
- **40 / 40 passed (`0` failed, `0` skipped):**
  - `tests/test_detector.py` (4 passed) — missing file, empty shelf, adjacent gaps under shadow/blur, end-to-end validation benchmark (`>= 0.90` mAP, gap accuracy, restock F1).
  - `tests/test_restock.py` (3 passed) — boundary/threshold rules, planogram ordering, exact parity with `data/shelves/restock.txt`.
  - `tests/test_sample.py` (3 passed) — official starter sample tests.
  - `tests/test_visualize.py` (3 passed) — annotation rendering, single-image CLI, batch CLI.
  - `tests/test_real_world.py` (4 passed) — directory setup, corrupt/valid handling, optional video error & mocked frame extraction.
  - `tests/test_external_eval.py` (4 passed) — recursive category discovery, failure isolation, reproducibility metadata, empty-dir CLI.
  - `tests/test_experimental_localizer.py` (11 passed) — `2`/`3`/`5` shelf rows, EXIF `6` rotation + `upright_box_to_raw()`, `4°` tilt, `2400×1800` large images, invalid/blank fallback rejection, close-up bays, converging perspective rows, white sign & pegboard filtering, comparative runner.
  - `tests/test_experimental_gt_eval.py` (5 passed) — template init, unlabelled guard, `TP/FP/FN/Precision/Recall/F1/mAP@0.5`, EXIF `raw_box_to_upright()` round-trips (`1..8`), `--visualize-gt` & bounds warnings, `--compare`.
  - `tests/test_annotate_gt.py` (3 passed) — visual gallery generation, strict bounds & explicit confirmation enforcement, live HTTP server `GET`/`POST` APIs.

### Synthetic Validation Benchmark (`python -m shelf.eval --split val`, 50 images)
- **mAP@0.5:** `0.9927` (`Biscuits: 1.0000`, `Cereal: 1.0000`, `Juice: 1.0000`, `Soap: 0.9855`, `Noodles: 1.0000`, `Tea: 1.0000`, `gap: 0.9632`)
- **Shelf gap-count accuracy:** `99.44%` (`176 / 177`)
- **Restock line F1:** `0.9941` (`pred=170`, `gt=170`)
- **CPU latency:** `2.53s` total (`50.6 ms/img`)

### Unlabelled External Benchmark (`100` Wikimedia Commons photos, no ground truth)
- **Baseline (`detect`):** `924.78 ms/img`, `96.78%` boxes confined to `y2 <= 460 px` (`mean y2/H = 0.1228`), `0 / 9,079` gaps `x2 > 640 px`, peak traced memory `494–723 MB` on `3000–4500 px` photos.
- **Experimental (`experimental_localizer`):** `478.99 ms/img` (`1.93×` faster), **`79 localized, 21 uncertain, 0 failed`**, `avg_bays = 2.92`, `10.31%` boxes `y2 <= 460 px` (`mean y2/H = 0.5476`), `490 / 621` (`78.9%`) gaps extending `x2 > 640 px`, peak traced memory `14.4–28.7 MB` (`19×–50×` lower).

---

## 4. Ground-Truth Evaluation Status
- **Status:** **`unlabelled_no_ground_truth`** (`0` manual boxes in `data/external_test_gt/annotations.json` across the `20`-image template).
- Visual gallery (`output/external_test_gt/annotation_gallery.html`) and category contact sheets are generated and ready.
- Real-world `Precision`, `Recall`, `F1-score`, and `mAP@0.5` remain intentionally unreported until manual bounding boxes are added and confirmed via `python -m shelf.annotate_gt --serve`.

---

## 5. Known Limitations
1. **Real-world SKU classification:** `PACK_SPECS` and classical RGB/aspect-ratio priors only model the 6 synthetic AZ4C brand products (`Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea`); arbitrary supermarket SKUs require a deep object detector trained on labelled retail photos.
2. **Peripheral clutter & dividers:** End-cap side boxes outside the main rack (`partial_001`), plastic lane dividers (`empty_021`), and dark glass cooler reflections (`difficult_003`) can still cause false product/gap boundaries without a fixture ROI detector.
3. **Optional dependencies not installed in `.venv`:** `--detector ssdlite` requires `torch` + `torchvision`; `real_world_test --video` MP4/AVI extraction requires `opencv-python` (`cv2`) or `ffmpeg` on `PATH` (tested with mocked frame extraction only).

---

## 6. Setup & Execution Commands (PowerShell)

```powershell
# 1. Create & activate Python 3.13 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Generate personal synthetic dataset (if not already present)
python data/generate.py --me YOUR_INVITATION_EMAIL

# 3. Run full test suite (40 tests)
python -m pytest -v

# 4. Run official validation benchmark
python -m shelf.eval --split val

# 5. Visualize synthetic detections
python -m shelf.visualize --image data/shelves/images/shelf_0001.jpg

# 6. Run external comparison & GT annotation/evaluation workflow
python -m shelf.compare_real_world --input data/external_test --output output/external_test_comparison
python -m shelf.annotate_gt --gallery
python -m shelf.annotate_gt --serve
python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --visualize-gt
python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --compare
```

---

## 7. Remaining Submission Checklist (User Actions)
1. **Review & commit local changes:** Decide whether to commit and push the experimental/visualization extensions (currently `2` modified tracked files: `.gitignore`, `README.md`, plus new `shelf/`, `tests/`, and `docs/` files) to `origin/main`, or keep `main` strictly to core deliverables. *(Never commit `data/shelves/`, `data/external_test/`, `data/external_test_gt/`, `output/`, `real_world/`, or `.venv/` — all excluded in `.gitignore`.)*
2. **Optional manual labeling:** Use `python -m shelf.annotate_gt --serve` to label the `20` images in `data/external_test_gt/annotations.json`, then run `python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --compare` to obtain real-world `Precision`, `Recall`, `F1`, and `mAP@0.5`.
3. **Record deliverables video (`<= 5 minutes`):** Screen + voice walkthrough running `detect()`, showing the restock list (`shelf.eval` / `shelf.visualize`), and explaining one design choice (as required in `README.md`).
4. **Submit:** Upload public GitHub repository URL and unlisted video link via the AZ4C invitation submission form before the deadline.
