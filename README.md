# AZ4C Campus Assignment, Level 3: Empty Shelf Detection

Welcome. This is the Level 3 problem of AZ4C's campus drive (computer vision). It should take **about 10 to 12
hours**, and you have **3 days** to submit it. You only need free tools: Python 3.10 or newer, Git, a GitHub account,
and (if you want to train a model) a free Google Colab GPU.

> **Keep the `shelf` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

Nimbus Mart is a (fictional) supermarket chain. When a shelf goes empty, customers walk away and the sale is lost.
Today a person walks the aisles twice a day to spot gaps. Nimbus Mart has put a fixed camera in front of each shelf
bay and wants a restock list from the photos, like this:

```
Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits
```

## The problem

Each photo shows one bay with 3 or 4 shelves. There are 6 products (all fictional brands): **Biscuits, Cereal,
Juice, Soap, Noodles, Tea**. Each has its own pack size and colours. A **gap** is one empty facing: the space where
one pack should stand. The photos are not perfect: the light changes, one side can be darker, there can be a shadow,
price tags hide the bottom of some packs, and there is blur, noise and JPEG compression.

The **planogram** says which product belongs on which part of each shelf. You use it to turn gaps into the list.

## Research first (15 points)

Before you build, compare **two** ways to detect the packs and the gaps, and write it up in `RESEARCH.md` (one page).
Some options:

- a small pretrained **YOLO** model (for example YOLOv8n or YOLO11n from Ultralytics), fine-tuned on your images in
  free Google Colab;
- a **torchvision** detector (for example Faster R-CNN with a MobileNet backbone), fine-tuned the same way;
- **classical computer vision** with numpy and Pillow: colours, edges, the empty back of the shelf, the pack sizes.

Say what you compared, what you chose and why, how many images you labelled or used, and one number that shows it
works: the **mAP@0.5** on images you kept aside. Explain mAP in your own words (what IoU 0.5 means, and what
precision and recall are).

These photos are synthetic, so they are simpler than real store photos. A careful classical method can do well here.
Whatever you choose, tell us what would change on real photos.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** photos in `data/shelves/` (about 30 seconds, about 30 MB):

| File | What it is |
| --- | --- |
| `images/shelf_0001.jpg` ... | 300 photos, 640x480 |
| `labels/shelf_0001.txt` ... | YOLO labels: `class_id cx cy w h` (0 to 1) |
| `labels.json` | the same boxes in pixels: `{"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}` |
| `planogram.json` | for each photo: the location and, per shelf, its rows (`y1`, `y2`) and sections (`x1`, `x2`, product) |
| `restock.txt` | the right restock list for these 300 photos (made from the true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | ready for Ultralytics: first 250 photos to train, last 50 to check |

Every student gets different photos, so please use your invitation email: we make new photos from it to check your
work. Don't commit `data/shelves/` (it is in `.gitignore`). In Colab, clone your repo and run `generate.py` there.

## Part A: detect (required)

Write `detect(image_path)` in `shelf/detector.py`. It returns every pack and every gap in one photo:

```python
[{"label": "Biscuits", "box": [x1, y1, x2, y2], "score": 0.93}, {"label": "gap", "box": [...], "score": 0.81}, ...]
```

The docstring is the exact contract. If you train a model, keep the weights in your repo (under 50 MB) and load them
in `detect()`, so it runs offline on our machine. It must handle 50 photos in under 30 minutes on a CPU.

## Part B: the restock list (required)

Write `restock(detections_by_image, planogram)` in `shelf/restock.py`. It places each gap on its shelf and section
and returns lines like `"Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits"`. The docstring gives the exact rules.

Write **your own tests** in `tests/` for the cases you found tricky. We read them.

## Licences (all free for this assignment)

- Ultralytics YOLO: **AGPL-3.0**. Fine for a student assignment; a company would need a commercial licence or would
  have to publish its code.
- torchvision: **BSD-3-Clause**. Free to use, including in products.
- numpy, Pillow, pytest: permissive open-source licences.

Say in `RESEARCH.md` which licence your choice has and what it would mean for Nimbus Mart.

## Deliverables

1. A **public GitHub repository** with your code, your tests, `RESEARCH.md`, and this README with the "Your notes"
   section filled in.
2. A **video of at most 5 minutes** (screen and voice): run your code on a few photos, show the restock list, and
   explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

Use the submit link in your invitation email to send us both links before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 50 new photos made for you: detect runs (5), mAP@0.5 (20), gap count per shelf (10), restock list from true boxes (5), restock list from your own detections (10). Scored in steps, so partial work earns partial points | 50 |
| `RESEARCH.md` | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |
| Level 3 bonus | +10 |

AI tools (ChatGPT, Copilot and others) are allowed. Be honest about how you used them: it counts. Working code you
understand beats clever code you can't explain. Good luck.

## Your notes

### Setup and how to run
1. Install runtime and test dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate your dataset (300 images: 250 train, 50 validation):
   ```bash
   python data/generate.py --me YOUR_INVITATION_EMAIL
   ```
3. Run the full test suite (starter tests + custom unit and integration tests):
   ```bash
   python -m pytest -v
   ```
4. Run the offline validation benchmark (`mAP@0.5`, shelf gap-count accuracy, restock F1, CPU latency):
   ```bash
   python -m shelf.eval --split val
   ```
5. Visualize annotated detections on synthetic images (saved to `output/`):
   ```bash
   python -m shelf.visualize --image data/shelves/images/shelf_0001.jpg
   python -m shelf.visualize --all
   ```
6. Run experimental real-world CCTV perspective testing (kept separate from synthetic benchmarks; place `.jpg`/`.jpeg`/`.png` photos in `real_world/images/` or `.mp4`/`.avi` recordings in `real_world/videos/`):
   ```bash
   python -m shelf.real_world_test --input real_world/images --output real_world/outputs
   python -m shelf.real_world_test --video real_world/videos/sample.mp4 --frame-interval 30
   ```
   - Outputs annotated images to `real_world/outputs/` and reports (`detection_results.json`, `real_world_summary.csv`, `restock_report.txt`) to `real_world/reports/` and `real_world/outputs/` (both `output/` and `real_world/` are ignored in `.gitignore`).
   - Recorded video frame extraction is optional and uses `opencv-python` (`cv2`) or `ffmpeg` if installed.
   - Real-world runs report image counts, failure counts, per-class counts, timings, and confidence distributions without fabricating `mAP` (since real CCTV photos have no ground-truth boxes). Note: the classical detector is tuned for fronto-parallel `640x480` synthetic bays and is **not** production-ready for tilted/multi-scale CCTV footage without perspective rectification and real-photo neural training.
7. Run the external categorized image evaluation pipeline (isolated under `data/external_test/`):
   - Place external shelf photos under `data/external_test/{empty,partially_empty,fully_stocked,difficult}/` (nested subfolders are supported recursively; original images are never modified and `data/external_test/` is excluded in `.gitignore`).
   ```bash
   python -m shelf.external_eval --input data/external_test --output output/external_test
   # Optional (requires torch & torchvision installed):
   python -m shelf.external_eval --detector ssdlite
   ```
   - Writes `predictions.csv`, `evaluation_summary.json` (with reproducibility metadata), `evaluation_report.md` (category-wise prediction statistics and visual examples), and annotated PNGs under `output/external_test/annotated/`. Accuracy/precision/recall/`mAP` are intentionally omitted when ground-truth annotations are absent.
8. Run the isolated experimental real-world shelf localizer comparison and optional manual ground-truth annotation/evaluation (see [ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md)):
   ```bash
   python -m shelf.compare_real_world --input data/external_test --output output/external_test_comparison
   python -m shelf.experimental_gt_eval --init-template --per-category 5
   python -m shelf.annotate_gt --gallery
   python -m shelf.annotate_gt --serve
   python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --visualize-gt
   python -m shelf.experimental_gt_eval --gt data/external_test_gt/annotations.json --compare
   ```

### Architecture summary
- **Part A (`shelf/detector.py` -> `shelf/classical.py`)**: Uses a NumPy + Pillow classical computer vision pipeline:
  1. Estimates column-wise multiplicative lighting and shadow profiles from the top shelf board strip.
  2. Segments horizontal shelf bays `(y1, y2)` by detecting uniform board bands.
  3. Subtracts per-column back-wall RGB estimated from the top strip of each shelf (cancelling directional shadows and gradients) while excluding the bottom price-tag strip during x-segmentation.
  4. Classifies detected foreground packs using `(width, height)` geometry + illumination-normalized RGB features, then splits wide empty spans between packs into individual nominal-width `"gap"` boxes.
- **Approach B benchmark (`shelf/ssdlite_detector.py`)**: Fine-tuned `torchvision` `ssdlite320_mobilenet_v3_large` (weights saved at `shelf/weights/ssdlite_mobilenetv3.pt`, 14.85 MB, BSD-3-Clause) on the 250 training images for comparison (`0.8649` mAP@0.5 vs. `0.9927` for Classical CV). Note: `torch` and `torchvision` are not required in `requirements.txt` because `detect()` uses the Classical CV implementation.
- **Part B (`shelf/restock.py`)**: Filters `"gap"` detections with `score >= 0.5` (defaulting missing `"score"` keys to `1.0` so ground-truth boxes work identically), maps box centers to shelves (`y1 <= cy < y2`) and sections (`x1 <= cx < x2`), and emits formatted restock lines in planogram, top-to-bottom, left-to-right order.

### What was hard & what I would improve
- **Adjacent gaps and section boundaries**: When a gap sits at the boundary between two different products (especially `Soap` and `Tea`, which share a `46 px` width), width-based gap inference without planogram context can occasionally assign the neighboring product's height (`gap` AP = `0.9632`, `176/177` shelves exact on `val.txt`).
- **Real-world generalization**: The classical pipeline relies on fronto-parallel shelves and clean back walls; for real store imagery, a higher-resolution (`640x640`) neural detector trained on real photos plus perspective rectification would be needed.

### How AI tools were used
- Used an AI coding assistant as a pair-programming/debugging partner to inspect `data/generate.py`, design the evaluation harness (`shelf/eval.py`), debug the `torchvision` `reduced_tail=False` SSDLite loading quirk and non-deterministic `set` ordering in gap candidate tie-breaking, write edge-case `pytest` tests (`tests/test_restock.py`, `tests/test_detector.py`), and review `RESEARCH.md` metrics. All metrics were directly measured via `pytest` and `shelf.eval`.

