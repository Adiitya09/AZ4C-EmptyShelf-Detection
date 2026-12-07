"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations


def _valid_gap(det: dict, min_score: float = 0.5) -> tuple[float, float] | None:
    """Return the (cx, cy) center of a qualifying gap detection, or None."""
    if det.get("label") != "gap":
        return None
    if float(det.get("score", 1.0)) < min_score:
        return None
    box = det.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []
    for image_name, bay in planogram.items():
        location = bay["location"]
        centers = [
            c
            for det in detections_by_image.get(image_name, [])
            if (c := _valid_gap(det)) is not None
        ]
        shelves = sorted(bay.get("shelves", []), key=lambda s: (s["y1"], s["shelf"]))
        for shelf_info in shelves:
            y1, y2 = shelf_info["y1"], shelf_info["y2"]
            shelf_num = shelf_info["shelf"]
            shelf_centers = [(cx, cy) for cx, cy in centers if y1 <= cy < y2]
            if not shelf_centers:
                continue
            sections = sorted(shelf_info.get("sections", []), key=lambda sec: sec["x1"])
            for sec in sections:
                x1, x2 = sec["x1"], sec["x2"]
                count = sum(1 for cx, _ in shelf_centers if x1 <= cx < x2)
                if count > 0:
                    noun = "gap" if count == 1 else "gaps"
                    lines.append(f"{location}, shelf {shelf_num}: {count} {noun}, restock {sec['product']}")
    return lines
