# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: Classical CV (NumPy + Pillow) | Option B: torchvision SSDLite (MobileNetV3-Large) |
| --- | --- | --- |
| How it works (2 lines) | Estimates per-column lighting from top shelf board, segments shelf bays, subtracts per-column back-wall RGB, classifies packs by `(w, h)` + color, and splits empty spans into nominal-width gaps. | Single-stage `ssdlite320_mobilenet_v3_large` detector (`320x320` input) with ImageNet-pretrained MobileNetV3-Large backbone fine-tuned for 7 classes + background. |
| Where it ran (CPU, Colab GPU) | Local CPU (16-core AMD64) | Local CPU (16-core AMD64) |
| Images used to train or tune | 50 images from `train.txt` for tuning thresholds (0 gradient training) | 250 images from `train.txt` (12 epochs, AdamW, horizontal flip) |
| Images kept aside to check | 50 images from `val.txt` (`shelf_0251.jpg`–`shelf_0300.jpg`) | 50 images from `val.txt` (`shelf_0251.jpg`–`shelf_0300.jpg`) |
| Time to train or tune | ~0 minutes (analytical geometry + color priors) | 479.6 seconds (~8.0 min) on CPU |
| mAP@0.5 on the kept-aside images | **0.9927** (`gap` AP = 0.9632; packs 0.9855–1.0000) | 0.8649 (`gap` AP = 0.7900; `Soap` AP = 0.4974) |
| Gap count right, per shelf (%) | **99.44%** (`176 / 177` shelves) | 37.29% (`66 / 177` shelves at `score >= 0.5`) |
| Time per photo | **71.6 ms/photo** (`3.58 s` for 50 photos) | 94.9 ms/photo (`4.74 s` for 50 photos) |
| Licence | NumPy (BSD-3-Clause), Pillow (HPND) — permissive | PyTorch & torchvision (BSD-3-Clause) — permissive |

## 3. What I chose and why

I chose **Option A (Classical CV with NumPy and Pillow)** for `shelf/detector.py`. On the 50 held-out validation images, it achieved **0.9927 mAP@0.5**, **99.44%** exact shelf gap-count accuracy (`176/177`), and **0.9941** restock line F1 in **71.6 ms/image**, while requiring **0 MB** of model weights and zero heavy runtime dependencies. SSDLite (`320x320`) struggled with small `Soap` packs (`46x32` px downsampled to ~`23x21` px) and had under-calibrated confidence scores on gaps (`37.29%` at `score >= 0.5`). Both options use permissive BSD/HPND licences, meaning Nimbus Mart can deploy either commercially without AGPL open-source obligations.

## 4. mAP in my own words

**IoU (Intersection over Union)** measures box overlap as `area(pred ∩ gt) / area(pred ∪ gt)`; **IoU >= 0.5** marks a predicted box as a true positive if it overlaps a matching ground-truth box of the same class by at least 50%. Sorting predictions by confidence gives a **Precision** (`TP / (TP + FP)`, how many predictions are right) vs. **Recall** (`TP / (TP + FN)`, how many ground-truth objects were found) curve. **AP@0.5** is the area under that interpolated precision–recall curve for one class, and **mAP@0.5** is the average AP across all 7 classes (`Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea`, and `gap`).

## 5. One number that shows it works

**mAP@0.5 of 0.9927** on the 50 kept-aside validation photos (`val.txt`), with **99.44% (`176/177`)** exact shelf gap-count accuracy and **0.9941** restock line F1 in `3.58 s` total CPU time.

## 6. What would change on real store photos

These synthetic photos have flat front-facing cameras, clean horizontal boards, a guaranteed `>= 14 px` unobstructed top strip per shelf, and a uniform back-wall colour distant from all packs. Real store photos introduce perspective tilt, uneven 2D lighting/glare, crumpled or rotated packs pushed back on deep shelves, overlapping price rails, and dark shelf shadows inside empty slots. To handle real photos, I would replace the analytical background subtraction with a high-resolution fine-tuned detector (e.g., `640x640` Faster R-CNN or RT-DETR with permissive licence, or commercial YOLO licence) combined with perspective rectification and planogram-guided slot priors.

## 7. Sources

- PyTorch / torchvision detection docs (`ssdlite320_mobilenet_v3_large`, BSD-3-Clause): https://pytorch.org/vision/stable/models/ssdlite.html
- NumPy documentation (BSD-3-Clause): https://numpy.org/doc/
- Pillow documentation (HPND): https://pillow.readthedocs.io/
- Project dataset generator & specification: `data/generate.py`, `README.md`
