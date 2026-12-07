"""Edge-case and ground-truth parity tests for shelf.restock."""
import json
from pathlib import Path

import pytest

from shelf import restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def _gap(x1, y1, x2, y2, score=0.9):
    return {"label": "gap", "box": [x1, y1, x2, y2], "score": score}


def test_restock_boundary_and_threshold_rules():
    plan = {
        "img.jpg": {
            "location": "Aisle 2, bay 5",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 100,
                    "sections": [
                        {"x1": 0, "x2": 100, "product": "Tea"},
                        {"x1": 100, "x2": 200, "product": "Soap"},
                    ],
                },
                {
                    "shelf": 2,
                    "y1": 100,
                    "y2": 200,
                    "sections": [{"x1": 0, "x2": 200, "product": "Cereal"}],
                },
            ],
        }
    }
    dets = {
        "img.jpg": [
            # Exactly on score=0.5 threshold -> included, cx=100 belongs to Soap [100, 200)
            _gap(80, 20, 120, 60, score=0.5),
            # Just below threshold -> ignored
            _gap(10, 20, 50, 60, score=0.499),
            # cy=100 belongs to shelf 2 [100, 200), not shelf 1 [10, 100)
            _gap(10, 80, 50, 120, score=0.8),
            # Invalid box (x1 >= x2) -> ignored safely
            {"label": "gap", "box": [50, 20, 50, 60], "score": 0.99},
            # True box without score key -> defaults to >= 0.5
            {"label": "gap", "box": [10, 110, 40, 150]},
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 2, bay 5, shelf 1: 1 gap, restock Soap",
        "Aisle 2, bay 5, shelf 2: 2 gaps, restock Cereal",
    ]


def test_restock_preserves_planogram_order_across_images_and_missing_keys():
    plan = {
        "b.jpg": {
            "location": "Aisle 1, bay 2",
            "shelves": [
                {
                    "shelf": 2,
                    "y1": 120,
                    "y2": 220,
                    "sections": [{"x1": 0, "x2": 640, "product": "Noodles"}],
                },
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 110,
                    "sections": [
                        {"x1": 300, "x2": 640, "product": "Juice"},
                        {"x1": 0, "x2": 300, "product": "Biscuits"},
                    ],
                },
            ],
        },
        "missing.jpg": {
            "location": "Aisle 1, bay 3",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 640, "product": "Tea"}]}
            ],
        },
        "a.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 640, "product": "Soap"}]}
            ],
        },
    }
    dets = {
        "a.jpg": [_gap(20, 30, 60, 70)],
        "b.jpg": [_gap(20, 30, 60, 70), _gap(320, 30, 360, 70), _gap(100, 140, 140, 180)],
    }
    assert restock(dets, plan) == [
        "Aisle 1, bay 2, shelf 1: 1 gap, restock Biscuits",
        "Aisle 1, bay 2, shelf 1: 1 gap, restock Juice",
        "Aisle 1, bay 2, shelf 2: 1 gap, restock Noodles",
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Soap",
    ]


def test_restock_matches_generated_ground_truth():
    if not (DATA / "labels.json").exists():
        pytest.skip("generated dataset not present")
    labels = json.loads((DATA / "labels.json").read_text())
    planogram = json.loads((DATA / "planogram.json").read_text())
    expected = [line for line in (DATA / "restock.txt").read_text().splitlines() if line.strip()]
    assert restock(labels, planogram) == expected
