"""Makes your own shelf photos: data/shelves/ (300 synthetic images with labels and a planogram).

    python data/generate.py --me your.email@example.com

The same email always gives the same images (we regenerate them to check your work), and every student's images
are a little different. Please don't edit the files this makes.

What it writes in data/shelves/:
    images/shelf_0001.jpg ...   640x480 shelf photos
    labels/shelf_0001.txt ...   YOLO labels: "class_id cx cy w h" (0-1), class ids as in CLASSES below
    labels.json                 the same boxes as {"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}
    planogram.json              which product belongs where: {"shelf_0001.jpg": {"location", "shelves": [...]}}
    restock.txt                 the correct restock list for these images (from the true boxes)
    data.yaml, train.txt, val.txt   ready for Ultralytics YOLO (first 250 images train, last 50 val)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
W, H = 640, 480
CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
# fictional brands: name -> (brand text, width, height, body colour, accent colour)
PACKS = {
    "Biscuits": ("KRUMBLO", 72, 46, (235, 130, 40), (110, 60, 30)),
    "Cereal": ("OATORA", 56, 84, (240, 200, 40), (200, 40, 45)),
    "Juice": ("FRUZZ", 34, 78, (60, 160, 80), (240, 240, 235)),
    "Soap": ("MOONDEW", 46, 32, (110, 170, 225), (245, 245, 250)),
    "Noodles": ("ZOOMZ", 60, 58, (200, 40, 45), (245, 205, 50)),
    "Tea": ("TEALUME", 46, 66, (85, 40, 120), (215, 175, 60)),
}
BOARDS = [(200, 200, 205), (228, 225, 215), (210, 180, 135), (120, 125, 135)]
FONT = ImageFont.load_default(size=9)


def seed_of(email: str, salt: str = "") -> int:
    return int(hashlib.sha256((salt + email.strip().lower()).encode()).hexdigest()[:12], 16)


def _far(c, others, d=70) -> bool:
    return all(sum((a - b) ** 2 for a, b in zip(c, o)) ** 0.5 >= d for o in others)


def _shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)


def _pack(cls: str, w: int, h: int, rng: random.Random) -> Image.Image:
    brand, _, _, body, accent = PACKS[cls]
    j = rng.uniform(0.92, 1.06)                       # each facing's print is a little different
    body, accent = _shade(body, j), _shade(accent, j)
    im = Image.new("RGB", (w, h), body)
    d = ImageDraw.Draw(im)
    cx = w // 2
    if cls == "Biscuits":
        d.rectangle([0, int(h * .45), w, int(h * .68)], fill=accent)
        d.text((4, 4), brand, fill=(255, 255, 255), font=FONT)
    elif cls == "Cereal":
        d.rectangle([0, 0, w, int(h * .24)], fill=accent)
        d.ellipse([cx - 14, int(h * .55), cx + 14, int(h * .8)], fill=(250, 245, 230))
        d.text((3, 5), brand, fill=(255, 255, 255), font=FONT)
    elif cls == "Juice":
        d.rectangle([cx - 4, 0, cx + 4, h], fill=accent)
        d.ellipse([cx - 8, 8, cx + 8, 24], fill=(250, 150, 30))
    elif cls == "Soap":
        d.ellipse([6, 5, w - 7, h - 6], fill=accent)
        d.text((8, h // 2 - 6), brand, fill=(60, 90, 160), font=FONT)
    elif cls == "Noodles":
        for k in range(-60, 80, 16):
            d.line([(k, h), (k + 40, 0)], fill=accent, width=5)
        d.text((5, 4), brand, fill=(255, 255, 255), font=FONT)
    elif cls == "Tea":
        d.rectangle([0, int(h * .6), w, int(h * .75)], fill=accent)
        d.text((3, 5), brand, fill=accent, font=FONT)
    d.rectangle([0, 0, w - 1, h - 1], outline=_shade(body, 0.7))
    return im


def _shelf_layout(classes: list[str], rng: random.Random) -> tuple[list[tuple[str, int]], list[int]]:
    """Facings (class, width) left to right, and the spacing before each facing (plus one at the end)."""
    sections = [[(c, PACKS[c][1] + rng.randint(-3, 3))] for c in classes]
    while True:
        used = sum(w for s in sections for _, w in s) + 5 * (sum(map(len, sections)) + 1)
        options = [i for i, s in enumerate(sections) if used + PACKS[s[0][0]][1] + 3 + 5 <= W]
        if not options:
            break
        i = rng.choice(options)
        sections[i].append((sections[i][0][0], PACKS[sections[i][0][0]][1] + rng.randint(-3, 3)))
    facings = [f for s in sections for f in s]
    gaps = len(facings) + 1
    spare = W - sum(w for _, w in facings) - 5 * gaps
    spacing = [5 + spare // gaps + (1 if k < spare % gaps else 0) for k in range(gaps)]
    return facings, spacing


def _image(rng: random.Random, nrng: np.random.Generator, location: str):
    board = rng.choice(BOARDS)
    product_colours = [c for p in PACKS.values() for c in p[3:]]
    while True:                                       # the back of the shelf: any colour that isn't a product's
        base = rng.randint(45, 175)
        back = tuple(max(0, min(255, base + rng.randint(-25, 25))) for _ in range(3))
        if _far(back, product_colours + [board]):
            break
    n = rng.choice([3, 4])
    top, bottom, mid = rng.randint(8, 12), rng.randint(18, 22), rng.randint(11, 14)
    level = (H - top - bottom - (n - 1) * mid) // n
    top = H - bottom - (n - 1) * mid - n * level
    img = Image.new("RGB", (W, H), back)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, top - 1], fill=board)
    boxes, shelves, restock = [], [], []
    p_gap = rng.uniform(0.06, 0.2)
    for s in range(n):
        y1 = top + s * (level + mid)
        y2 = y1 + level                               # the board top: products stand here
        d.rectangle([0, y1, W, y1 + 1], fill=_shade(back, 0.6))   # the shadow under the board above
        fit = [c for c in PACKS if PACKS[c][2] + 3 <= level - 14]
        classes = rng.sample(fit, rng.choice([2, 2, 3]))
        facings, spacing = _shelf_layout(classes, rng)
        x, sections, gaps_here = 0, [], {}
        for k, (cls, w) in enumerate(facings):
            x += spacing[k]
            if not sections or sections[-1]["product"] != cls:
                if sections:
                    sections[-1]["x2"] = x - spacing[k] // 2
                sections.append({"x1": 0 if not sections else x - spacing[k] // 2, "x2": W, "product": cls})
            if rng.random() < p_gap:                  # empty: the box is where one facing would stand
                nw, nh = PACKS[cls][1], PACKS[cls][2]
                boxes.append(("gap", [x + (w - nw) // 2, y2 - nh, x + (w - nw) // 2 + nw, y2]))
                gaps_here[len(sections) - 1] = gaps_here.get(len(sections) - 1, 0) + 1
            else:
                h = PACKS[cls][2] + rng.randint(-3, 3)
                img.paste(_pack(cls, w, h, rng), (x, y2 - h))
                boxes.append((cls, [x, y2 - h, x + w, y2]))
            x += w
        board_h = mid if s < n - 1 else bottom
        d.rectangle([0, y2, W, y2 + board_h], fill=board)
        for sec in sections:                          # one price tag per product, hiding the bottom of the packs
            tx = rng.randint(sec["x1"], max(sec["x1"], min(sec["x2"], W) - 34))
            ty = y2 - rng.randint(0, 6)
            d.rectangle([tx, ty, tx + rng.randint(26, 34), ty + rng.randint(11, 13)],
                        fill=rng.choice([(250, 250, 245), (250, 232, 90)]), outline=(90, 90, 90))
            d.text((tx + 4, ty + 1), f"{rng.randint(19, 199)}.00", fill=(30, 30, 30), font=FONT)
        shelves.append({"shelf": s + 1, "y1": y1, "y2": y2, "sections": sections})
        for i, sec in enumerate(sections):
            if gaps_here.get(i):
                g = gaps_here[i]
                restock.append(f"{location}, shelf {s + 1}: {g} gap{'s' if g != 1 else ''}, restock {sec['product']}")

    # the camera: brightness, light from one side, a shadow, blur, sensor noise, JPEG
    light = rng.uniform(0.65, 1.25) * (1 + rng.uniform(-0.18, 0.18) * np.linspace(-1, 1, W))
    if rng.random() < 0.6:
        x0, sw, dark = rng.randint(-40, W - 40), rng.randint(50, 140), rng.uniform(0.55, 0.8)
        ramp = np.clip(np.minimum(np.arange(W) - x0, x0 + sw - np.arange(W)) / 15, 0, 1)
        light = light * (1 - (1 - dark) * ramp)
    arr = np.asarray(img, dtype=np.float32) * light[None, :, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 1.2)
    if blur > 0.3:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, dtype=np.float32) + nrng.normal(0, rng.uniform(2, 8), (H, W, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img, rng.randint(85, 95), boxes, {"location": location, "shelves": shelves}, restock


def make(email: str, out: Path = HERE / "shelves", n: int = 300, salt: str = "") -> Path:
    seed = seed_of(email, salt)
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    labels, planogram, restock = {}, {}, []
    for i in range(n):
        name = f"shelf_{i + 1:04d}.jpg"
        img, quality, boxes, plan, lines = _image(rng, nrng, f"Aisle {1 + i // 10}, bay {1 + i % 10}")
        img.save(out / "images" / name, quality=quality)
        labels[name] = [{"label": c, "box": b} for c, b in boxes]
        planogram[name] = plan
        restock += lines
        (out / "labels" / name.replace(".jpg", ".txt")).write_text("".join(
            f"{CLASSES.index(c)} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} "
            f"{(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}\n" for c, b in boxes))
    (out / "labels.json").write_text(json.dumps(labels))
    (out / "planogram.json").write_text(json.dumps(planogram, indent=1))
    (out / "restock.txt").write_text("\n".join(restock) + "\n")
    names = list(labels)
    split = max(1, n - n // 6)
    (out / "train.txt").write_text("".join(f"./images/{x}\n" for x in names[:split]))
    (out / "val.txt").write_text("".join(f"./images/{x}\n" for x in names[split:]))
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n"
                                   + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", required=True, help="the email your invitation was sent to")
    args = ap.parse_args()
    out = make(args.me)
    print(f"made 300 shelf images in {out} for {args.me.strip().lower()}")
