"""Part A: find the packs and the gaps in one shelf photo.

Use any method you like: a model you fine-tuned (YOLO, torchvision...) or classical computer vision with numpy and
Pillow. If you trained a model, keep its weights in this repository (for example shelf/weights/best.pt, under 50 MB)
and load them from this file, so detect() works offline on our machine. List any extra packages in requirements.txt.
"""
from __future__ import annotations

from pathlib import Path

from .classical import detect_classical

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    raw = detect_classical(path)
    validated: list[dict] = []
    for det in raw:
        label = det.get("label")
        box = det.get("box")
        score = float(det.get("score", 0.0))
        if label not in CLASSES or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        if x1 >= x2 or y1 >= y2:
            continue
        validated.append(
            {
                "label": label,
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "score": max(0.0, min(1.0, score)),
            }
        )
    return validated
