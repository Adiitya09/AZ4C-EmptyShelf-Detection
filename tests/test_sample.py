"""Sample tests: they fail until you write Parts A and B. Add your own tests next to these: we read them."""
import json
from pathlib import Path

import pytest

from shelf import CLASSES, detect, restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"
PLAN = {"a.jpg": {"location": "Aisle 4, bay 1", "shelves": [
    {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 300, "product": "Tea"},
                                                  {"x1": 300, "x2": 640, "product": "Soap"}]},
    {"shelf": 2, "y1": 120, "y2": 220, "sections": [{"x1": 0, "x2": 640, "product": "Biscuits"}]}]}}


def gap(x1, y1, x2, y2, score=0.9):
    return {"label": "gap", "box": [x1, y1, x2, y2], "score": score}


def test_restock_counts_gaps_per_section():
    dets = {"a.jpg": [gap(10, 40, 56, 110), gap(310, 70, 356, 110), gap(400, 70, 446, 110),
                      gap(100, 170, 172, 220), gap(500, 170, 572, 220, score=0.2),          # too unsure: ignored
                      {"label": "Tea", "box": [60, 40, 106, 110], "score": 0.95}]}
    assert restock(dets, PLAN) == ["Aisle 4, bay 1, shelf 1: 1 gap, restock Tea",
                                   "Aisle 4, bay 1, shelf 1: 2 gaps, restock Soap",
                                   "Aisle 4, bay 1, shelf 2: 1 gap, restock Biscuits"]
    assert restock({"a.jpg": []}, PLAN) == []


@pytest.fixture(scope="module")
def first_photos():
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    names = list(labels)[:10]
    return names, labels, plan, {n: detect(DATA / "images" / n) for n in names}


def test_detect_returns_the_agreed_format(first_photos):
    names, _, _, dets = first_photos
    for d in dets[names[0]]:
        x1, y1, x2, y2 = d["box"]
        assert d["label"] in CLASSES and x1 < x2 and y1 < y2 and 0 <= d["score"] <= 1


def test_detect_counts_the_gaps_on_most_shelves(first_photos):
    names, labels, plan, dets = first_photos

    def per_shelf(boxes, name):
        return [sum(1 for d in boxes if d["label"] == "gap" and d.get("score", 1) >= 0.5
                    and s["y1"] <= (d["box"][1] + d["box"][3]) / 2 < s["y2"]) for s in plan[name]["shelves"]]

    pairs = [(a, b) for n in names for a, b in zip(per_shelf(dets[n], n), per_shelf(labels[n], n))]
    assert sum(a == b for a, b in pairs) >= 0.8 * len(pairs)
