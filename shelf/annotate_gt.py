"""Visual gallery generator and interactive EXIF-upright bounding-box annotator.

Completely isolated from the official AZ4C detection pipeline. Serves EXIF-upright
images, enforces coordinate bounds against upright dimensions, and saves ONLY
explicitly confirmed manual annotations while preserving empty entries.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import math
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .detector import CLASSES
from .experimental_gt_eval import ALLOWED_GT_LABELS, DEFAULT_GT_FILE, DEFAULT_GT_OUTPUT
from .experimental_localizer import load_upright_image
from .external_eval import EXTERNAL_CATEGORIES
from .visualize import (
    DEFAULT_PRODUCT_COLOR,
    GAP_COLOR,
    GAP_FILL_RGBA,
    PRODUCT_COLORS,
    _draw_dashed_rect,
    _draw_label_badge,
    _load_font,
)

DEFAULT_GALLERY_OUTPUT = DEFAULT_GT_OUTPUT
VALID_REVIEW_STATUSES = ("unreviewed", "reviewed")


def normalize_review_status(value: object) -> str:
    """Default missing or unrecognized review_status values to 'unreviewed'."""
    return "reviewed" if value == "reviewed" else "unreviewed"


def display_to_image_coords(
    client_dx: float,
    client_dy: float,
    rect_w: float,
    rect_h: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float]:
    """Map zoomed display-space offsets inside canvas rect to original EXIF-upright pixel coords."""
    if rect_w <= 0 or rect_h <= 0:
        raise ValueError("Display rectangle dimensions must be positive.")
    x = max(0.0, min(float(img_w), client_dx * (float(img_w) / float(rect_w))))
    y = max(0.0, min(float(img_h), client_dy * (float(img_h) / float(rect_h))))
    return round(x, 1), round(y, 1)


def load_annotation_store(gt_path: Path) -> dict:
    """Load the ground-truth JSON file preserving schema keys and defaulting review_status."""
    if not gt_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {gt_path}")
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("images"), dict):
        raise ValueError(f"Invalid annotation schema in {gt_path}: expected top-level 'images' dict.")
    for entry in data["images"].values():
        if isinstance(entry, dict):
            entry["review_status"] = normalize_review_status(entry.get("review_status"))
    return data


def get_images_metadata(gt_path: Path, external_dir: Path = Path("data/external_test")) -> list[dict]:
    """Inspect all images in the annotation store in EXIF-upright space."""
    store = load_annotation_store(gt_path)
    items: list[dict] = []
    for key, entry in store["images"].items():
        img_p = Path(entry["image_path"]) if entry.get("image_path") else (external_dir / key)
        if not img_p.is_file() and (external_dir / key).is_file():
            img_p = external_dir / key
        _, geom = load_upright_image(img_p)
        anns = entry.get("annotations", [])
        review_status = normalize_review_status(entry.get("review_status"))
        items.append({
            "key": key,
            "filename": Path(key).name,
            "image_path": img_p.as_posix(),
            "category": entry.get("category", "uncategorized"),
            "raw_size": list(geom["raw_size"]),
            "upright_size": list(geom["upright_size"]),
            "exif_orientation": geom["exif_orientation"],
            "annotation_count": len(anns),
            "review_status": review_status,
            "status": review_status,
            "annotations": anns,
        })
    return items


def validate_annotations_for_image(
    annotations: list[dict],
    upright_size: tuple[int, int] | list[int],
) -> list[dict]:
    """Validate manual annotations against EXIF-upright image dimensions and allowed labels."""
    uw, uh = int(upright_size[0]), int(upright_size[1])
    if not isinstance(annotations, list):
        raise ValueError("'annotations' must be a list.")

    cleaned: list[dict] = []
    for idx, ann in enumerate(annotations):
        if not isinstance(ann, dict):
            raise ValueError(f"Annotation [{idx}] must be an object.")
        label = ann.get("label")
        if label not in ALLOWED_GT_LABELS:
            raise ValueError(
                f"Annotation [{idx}] has invalid label '{label}'. Allowed: {ALLOWED_GT_LABELS}"
            )
        box = ann.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"Annotation [{idx}] must have a 4-element 'box' [x1, y1, x2, y2].")
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Annotation [{idx}] has non-numeric box coordinates: {box}") from exc
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"Annotation [{idx}] contains non-finite coordinates.")
        if x1 < 0.0 or y1 < 0.0 or x2 > float(uw) or y2 > float(uh):
            raise ValueError(
                f"Annotation [{idx}] box {[x1, y1, x2, y2]} exceeds EXIF-upright bounds ({uw}x{uh})."
            )
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            raise ValueError(
                f"Annotation [{idx}] box {[x1, y1, x2, y2]} is too small (minimum 2x2 px)."
            )
        cleaned.append({
            "label": label,
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    return cleaned


def save_confirmed_annotations(
    gt_path: Path,
    image_key: str,
    annotations: list[dict],
    confirmed: bool = False,
    external_dir: Path = Path("data/external_test"),
) -> dict:
    """Validate and atomically save ONLY explicitly confirmed annotations for image_key."""
    if not confirmed:
        raise ValueError("Refusing to save: annotations must be explicitly confirmed (confirmed=True).")

    store = load_annotation_store(gt_path)
    if image_key not in store["images"]:
        raise KeyError(f"Image key '{image_key}' not found in {gt_path}.")

    entry = store["images"][image_key]
    img_p = Path(entry["image_path"]) if entry.get("image_path") else (external_dir / image_key)
    if not img_p.is_file() and (external_dir / image_key).is_file():
        img_p = external_dir / image_key
    _, geom = load_upright_image(img_p)

    validated = validate_annotations_for_image(annotations, geom["upright_size"])
    entry["annotations"] = validated
    entry["review_status"] = "reviewed"

    tmp_path = gt_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(gt_path)

    return {
        "key": image_key,
        "upright_size": list(geom["upright_size"]),
        "annotation_count": len(validated),
        "review_status": "reviewed",
        "status": "reviewed",
        "annotations": validated,
    }


def _render_upright_thumb(
    img_path: Path,
    anns: list[dict],
    out_path: Path,
    max_width: int = 720,
) -> tuple[int, int]:
    """Render an EXIF-upright thumbnail with any existing GT boxes overlaid."""
    with Image.open(img_path) as im:
        upright = ImageOps.exif_transpose(im).convert("RGBA")

    uw, uh = upright.size
    scale = min(1.0, max_width / float(uw))
    tw = max(1, int(round(uw * scale)))
    th = max(1, int(round(uh * scale)))
    thumb = upright.resize((tw, th), Image.Resampling.BILINEAR)

    if anns:
        overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = _load_font(size=11)
        for ann in anns:
            lbl = ann["label"]
            x1, y1, x2, y2 = (float(v) * scale for v in ann["box"])
            if lbl == "gap":
                draw.rectangle([x1, y1, x2, y2], fill=GAP_FILL_RGBA)
                _draw_dashed_rect(draw, (x1, y1, x2, y2), (*GAP_COLOR, 255), width=2)
                _draw_label_badge(draw, "gap", (x1, y1, x2, y2), GAP_COLOR, font, (tw, th))
            else:
                color = (16, 185, 129) if lbl == "product" else PRODUCT_COLORS.get(lbl, DEFAULT_PRODUCT_COLOR)
                draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=2)
                _draw_label_badge(draw, lbl, (x1, y1, x2, y2), color, font, (tw, th))
        thumb = Image.alpha_composite(thumb, overlay)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    thumb.convert("RGB").save(out_path, quality=90)
    return uw, uh


def _render_category_sheet(
    cat: str,
    entries: list[dict],
    thumb_paths: dict[str, Path],
    out_path: Path,
) -> None:
    """Create a category contact-sheet PNG displaying filename, dimensions, and status."""
    if not entries:
        return
    cols = min(3, len(entries))
    rows = math.ceil(len(entries) / cols)
    cell_w, cell_h = 460, 380
    header_h = 44
    pad = 14
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad + header_h), (24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(size=18)
    meta_font = _load_font(size=12)

    draw.text((pad, 12), f"Category: {cat} ({len(entries)} images)", fill=(56, 189, 248), font=title_font)

    for idx, item in enumerate(entries):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(39, 39, 42), outline=(63, 63, 70), width=1)

        with Image.open(thumb_paths[item["key"]]) as tim:
            scale = min((cell_w - 16) / float(tim.width), (cell_h - 62) / float(tim.height))
            nw, nh = max(1, int(round(tim.width * scale))), max(1, int(round(tim.height * scale)))
            fitted = tim.resize((nw, nh), Image.Resampling.BILINEAR)
            ix = x0 + (cell_w - nw) // 2
            iy = y0 + 8 + ((cell_h - 62) - nh) // 2
            canvas.paste(fitted, (ix, iy))

        uw, uh = item["upright_size"]
        is_rev = item["review_status"] == "reviewed"
        status_str = (
            f"REVIEWED ({item['annotation_count']} boxes)"
            if is_rev
            else f"UNREVIEWED ({item['annotation_count']} boxes)"
        )
        status_color = (52, 211, 153) if is_rev else (251, 191, 36)
        exif_note = f" [EXIF {item['exif_orientation']}]" if item["exif_orientation"] != 1 else ""
        draw.text((x0 + 10, y0 + cell_h - 46), f"{item['key']} ({uw}x{uh}{exif_note})", fill=(244, 244, 245), font=meta_font)
        draw.text((x0 + 10, y0 + cell_h - 26), status_str, fill=status_color, font=meta_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def generate_annotation_gallery(
    gt_path: Path = DEFAULT_GT_FILE,
    external_dir: Path = Path("data/external_test"),
    output_dir: Path = DEFAULT_GALLERY_OUTPUT,
) -> dict:
    """Generate grouped category contact sheets and an HTML annotation gallery."""
    items = get_images_metadata(gt_path, external_dir=external_dir)
    gallery_dir = output_dir / "gallery"
    thumbs_dir = gallery_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    thumb_paths: dict[str, Path] = {}
    for item in items:
        t_path = thumbs_dir / f"{Path(item['key']).parent.name}_{Path(item['key']).stem}.jpg"
        _render_upright_thumb(Path(item["image_path"]), item["annotations"], t_path)
        thumb_paths[item["key"]] = t_path

    grouped: dict[str, list[dict]] = {}
    for cat in (*EXTERNAL_CATEGORIES, *(i["category"] for i in items if i["category"] not in EXTERNAL_CATEGORIES)):
        cat_items = [i for i in items if i["category"] == cat]
        if cat_items:
            grouped[cat] = cat_items
            _render_category_sheet(cat, cat_items, thumb_paths, gallery_dir / f"sheet_{cat}.png")

    reviewed_count = sum(1 for i in items if i["review_status"] == "reviewed")
    unreviewed_count = len(items) - reviewed_count
    reviewed_zero = sum(
        1 for i in items if i["review_status"] == "reviewed" and i["annotation_count"] == 0
    )

    html_parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>AZ4C External Ground-Truth Annotation Gallery</title>",
        "<style>",
        "body{font-family:system-ui,Segoe UI,sans-serif;background:#111827;color:#f3f4f6;margin:0;padding:24px;}",
        "h1{margin-top:0;color:#38bdf8;} h2{border-bottom:1px solid #374151;padding-bottom:6px;margin-top:32px;}",
        ".stats{background:#1f2937;padding:12px 16px;border-radius:8px;margin-bottom:20px;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px;}",
        ".card{background:#1f2937;border:1px solid #374151;border-radius:8px;overflow:hidden;padding:10px;}",
        ".card img{width:100%;height:220px;object-fit:contain;background:#090d16;border-radius:4px;}",
        ".meta{font-size:13px;margin-top:8px;line-height:1.45;}",
        ".pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;}",
        ".unlabelled{background:#78350f;color:#fde68a;} .labelled{background:#064e3b;color:#6ee7b7;}",
        "</style></head><body>",
        "<h1>External Ground-Truth Annotation Gallery (EXIF-Upright)</h1>",
        f"<div class='stats'><strong>Total images:</strong> {len(items)} | "
        f"<strong>Reviewed:</strong> {reviewed_count} (0-box reviewed: {reviewed_zero}) | "
        f"<strong>Unreviewed:</strong> {unreviewed_count} | "
        f"<strong>Annotation file:</strong> <code>{html.escape(str(gt_path))}</code></div>",
    ]

    for cat, cat_items in grouped.items():
        html_parts.append(f"<h2>Category: {html.escape(cat)} ({len(cat_items)} images)</h2><div class='grid'>")
        for item in cat_items:
            rel_thumb = thumb_paths[item["key"]].relative_to(output_dir).as_posix()
            uw, uh = item["upright_size"]
            is_rev = item["review_status"] == "reviewed"
            pill_cls = "labelled" if is_rev else "unlabelled"
            pill_txt = (
                f"Reviewed ({item['annotation_count']} boxes)"
                if is_rev
                else f"Unreviewed ({item['annotation_count']} boxes)"
            )
            exif_txt = f" | EXIF {item['exif_orientation']}" if item["exif_orientation"] != 1 else ""
            html_parts.append(
                f"<div class='card'><a href='{html.escape(rel_thumb)}' target='_blank'>"
                f"<img src='{html.escape(rel_thumb)}' alt='{html.escape(item['key'])}'></a>"
                f"<div class='meta'><strong>{html.escape(item['key'])}</strong><br>"
                f"Dimensions (upright): {uw} &times; {uh}{exif_txt}<br>"
                f"Category: {html.escape(cat)}<br>"
                f"<span class='pill {pill_cls}'>{pill_txt}</span></div></div>"
            )
        html_parts.append("</div>")

    html_parts.append("</body></html>")
    html_path = output_dir / "annotation_gallery.html"
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path.write_text("\n".join(html_parts), encoding="utf-8")

    return {
        "gallery_html": str(html_path),
        "gallery_dir": str(gallery_dir),
        "total_images": len(items),
        "categories": {cat: len(v) for cat, v in grouped.items()},
        "reviewed_images": reviewed_count,
        "unreviewed_images": unreviewed_count,
        "reviewed_zero_box_images": reviewed_zero,
        "labelled_images": sum(1 for i in items if i["annotation_count"] > 0),
        "unlabelled_images": sum(1 for i in items if i["annotation_count"] == 0),
    }


_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AZ4C Interactive Ground-Truth Annotator</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;height:100vh;overflow:hidden}
  #sidebar{width:300px;background:#1e293b;border-right:1px solid #334155;display:flex;flex-direction:column}
  #sidebar h2{font-size:15px;margin:12px 14px 8px;color:#38bdf8}
  #img-list{overflow-y:auto;flex:1;padding:0 8px 12px}
  .cat-hdr{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#94a3b8;margin:12px 6px 6px}
  .img-item{padding:8px 10px;border-radius:6px;cursor:pointer;margin-bottom:4px;border:1px solid transparent;font-size:12px}
  .img-item:hover{background:#334155}
  .img-item.active{background:#0f172a;border-color:#38bdf8}
  .badge{display:inline-block;padding:1px 6px;border-radius:999px;font-size:10px;font-weight:600;margin-left:4px}
  .b-un{background:#78350f;color:#fde68a} .b-ok{background:#064e3b;color:#6ee7b7}
  #main{flex:1;display:flex;flex-direction:column;min-width:0}
  #toolbar{background:#1e293b;border-bottom:1px solid #334155;padding:8px 12px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .cls-btn{border:1px solid #475569;background:#0f172a;color:#e2e8f0;padding:4px 9px;border-radius:6px;cursor:pointer;font-size:12px}
  .cls-btn.active{border-width:2px;font-weight:700}
  .act-btn{border:none;padding:6px 11px;border-radius:6px;cursor:pointer;font-size:12px;font-weight:600}
  #btn-save{background:#10b981;color:#052e16} #btn-undo{background:#475569;color:#f8fafc}
  #btn-del{background:#ef4444;color:#fff} #btn-clear{background:#7f1d1d;color:#fecaca}
  #workspace{flex:1;display:flex;min-height:0}
  #canvas-wrap{flex:1;overflow:auto;position:relative;background:#020617;padding:12px}
  #canvas-stage{display:inline-block;position:relative}
  canvas{cursor:crosshair;border:1px solid #334155;display:block}
  canvas.panning{cursor:grab}
  canvas.panning:active{cursor:grabbing}
  .zoom-btn{border:1px solid #475569;background:#0f172a;color:#e2e8f0;padding:4px 8px;border-radius:6px;cursor:pointer;font-size:12px}
  .zoom-btn.active{border-color:#38bdf8;color:#38bdf8;font-weight:700}
  #inspector{width:290px;background:#1e293b;border-left:1px solid #334155;display:flex;flex-direction:column;padding:10px;overflow-y:auto}
  #inspector h3{font-size:14px;margin:4px 0 8px;color:#38bdf8}
  .box-row{background:#0f172a;border:1px solid #334155;border-radius:6px;padding:6px 8px;margin-bottom:6px;font-size:12px;cursor:pointer}
  .box-row.selected{border-color:#38bdf8}
  .box-row select,.box-row input{background:#1e293b;color:#e2e8f0;border:1px solid #475569;border-radius:4px;padding:2px 4px;font-size:11px}
  #status-bar{font-size:12px;color:#cbd5e1;margin-left:auto}
</style>
</head>
<body>
<div id="sidebar">
  <h2>External GT Gallery (EXIF-Upright)</h2>
  <div id="img-list"></div>
</div>
<div id="main">
  <div id="toolbar">
    <div id="class-bar"></div>
    <button class="zoom-btn" id="btn-zoom-out" title="Zoom Out (-)">-</button>
    <span id="zoom-readout" style="font-size:12px;min-width:48px;text-align:center">Fit</span>
    <button class="zoom-btn" id="btn-zoom-in" title="Zoom In (+)">+</button>
    <button class="zoom-btn" id="btn-zoom-fit" title="Fit to viewport">Fit</button>
    <button class="zoom-btn" id="btn-zoom-100" title="Actual pixels (100%)">100%</button>
    <button class="zoom-btn" id="btn-pan" title="Toggle Pan Mode (or hold Space / middle mouse)">Pan</button>
    <button class="act-btn" id="btn-undo" title="Undo last change (Ctrl+Z)">Undo</button>
    <button class="act-btn" id="btn-del" title="Delete selected box (Del)">Delete Selected</button>
    <button class="act-btn" id="btn-clear" title="Clear all boxes in draft">Clear Draft</button>
    <button class="act-btn" id="btn-save">Confirm &amp; Save Annotations</button>
    <span id="status-bar">Select an image</span>
  </div>
  <div id="workspace">
    <div id="canvas-wrap"><div id="canvas-stage"><canvas id="cv"></canvas></div></div>
    <div id="inspector">
      <h3 id="meta-title">No image</h3>
      <div id="meta-info" style="font-size:12px;color:#94a3b8;margin-bottom:10px"></div>
      <h3>Boxes (click to edit/delete)</h3>
      <div id="box-list"></div>
    </div>
  </div>
</div>
<script>
const COLORS = {
  Biscuits:'#e67e22', Cereal:'#ca8a04', Juice:'#16a34a', Soap:'#2563eb',
  Noodles:'#db2777', Tea:'#7c3aed', product:'#10b981', gap:'#dc2626'
};
const CLASSES = Object.keys(COLORS);
let images = [], activeKey = null, activeImg = null, draft = [], undoStack = [], selectedIdx = -1;
let activeClass = 'product', drawing = false, startPt = null, curPt = null, dirty = false;
let zoom = 1.0, panMode = false, spaceHeld = false, panning = false, panStart = null;

const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const wrap = document.getElementById('canvas-wrap');
const statusBar = document.getElementById('status-bar');
const zoomReadout = document.getElementById('zoom-readout');

function applyZoom(newZoom){
  if (!activeImg) return;
  zoom = Math.max(0.1, Math.min(6.0, newZoom));
  cv.style.width = Math.round(cv.width * zoom) + 'px';
  cv.style.height = Math.round(cv.height * zoom) + 'px';
  zoomReadout.textContent = Math.round(zoom * 100) + '%';
}

function fitToViewport(){
  if (!activeImg) return;
  const availW = Math.max(100, wrap.clientWidth - 28);
  const availH = Math.max(100, wrap.clientHeight - 28);
  applyZoom(Math.min(1.0, availW / cv.width, availH / cv.height));
}

function updateCursor(){
  cv.classList.toggle('panning', panMode || spaceHeld);
}

function renderClassBar(){
  const bar = document.getElementById('class-bar');
  bar.innerHTML = '';
  CLASSES.forEach((c, idx) => {
    const b = document.createElement('button');
    b.className = 'cls-btn' + (c === activeClass ? ' active' : '');
    b.style.borderColor = c === activeClass ? COLORS[c] : '#475569';
    b.textContent = `${idx+1}:${c}`;
    b.onclick = () => { activeClass = c; renderClassBar(); };
    bar.appendChild(b);
  });
}

async function loadList(){
  const r = await fetch('/api/images');
  const d = await r.json();
  images = d.images;
  renderSidebar();
  if (!activeKey && images.length) selectImage(images[0].key);
}

function renderSidebar(){
  const el = document.getElementById('img-list');
  el.innerHTML = '';
  const groups = {};
  images.forEach(im => { (groups[im.category] = groups[im.category] || []).push(im); });
  Object.entries(groups).forEach(([cat, list]) => {
    const h = document.createElement('div');
    h.className = 'cat-hdr';
    h.textContent = `${cat} (${list.length})`;
    el.appendChild(h);
    list.forEach(im => {
      const row = document.createElement('div');
      row.className = 'img-item' + (im.key === activeKey ? ' active' : '');
      const isRev = im.review_status === 'reviewed';
      const bCls = isRev ? 'b-ok' : 'b-un';
      const bTxt = isRev ? `Reviewed (${im.annotation_count})` : `Unreviewed (${im.annotation_count})`;
      row.innerHTML = `<div><strong>${im.filename}</strong><span class="badge ${bCls}">${bTxt}</span></div>` +
        `<div style="color:#94a3b8">${im.upright_size[0]}x${im.upright_size[1]}${im.exif_orientation!==1?' EXIF:'+im.exif_orientation:''}</div>`;
      row.onclick = () => selectImage(im.key);
      el.appendChild(row);
    });
  });
}

function selectImage(key){
  if (dirty && !confirm('Discard unsaved edits on current image?')) return;
  activeKey = key;
  const meta = images.find(x => x.key === key);
  draft = JSON.parse(JSON.stringify(meta.annotations || []));
  undoStack = []; selectedIdx = -1; dirty = false;
  document.getElementById('meta-title').textContent = meta.key;
  document.getElementById('meta-info').textContent =
    `Category: ${meta.category} | Upright: ${meta.upright_size[0]}x${meta.upright_size[1]} | Status: ${meta.review_status} (${meta.annotation_count})`;
  const img = new Image();
  img.onload = () => {
    activeImg = img;
    cv.width = img.naturalWidth;
    cv.height = img.naturalHeight;
    fitToViewport();
    redraw();
    renderBoxList();
    renderSidebar();
    updateStatus();
  };
  img.src = `/api/image?key=${encodeURIComponent(key)}&t=${Date.now()}`;
}

function updateStatus(extra=''){
  const meta = images.find(x => x.key === activeKey);
  statusBar.textContent = `${meta?meta.key:''} | Draft boxes: ${draft.length} ${dirty?'(UNSAVED)':'(Saved)'} ${extra}`;
}

function redraw(){
  if (!activeImg) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(activeImg, 0, 0);
  const lw = Math.max(2, Math.round(cv.width / 450));
  const fs = Math.max(14, Math.round(cv.width / 80));
  ctx.font = `bold ${fs}px sans-serif`;

  draft.forEach((ann, idx) => {
    const [x1, y1, x2, y2] = ann.box;
    const col = COLORS[ann.label] || '#38bdf8';
    ctx.save();
    if (ann.label === 'gap') {
      ctx.fillStyle = 'rgba(239,68,68,0.22)';
      ctx.fillRect(x1, y1, x2-x1, y2-y1);
      ctx.setLineDash([8, 5]);
    }
    ctx.strokeStyle = idx === selectedIdx ? '#ffffff' : col;
    ctx.lineWidth = idx === selectedIdx ? lw + 2 : lw;
    ctx.strokeRect(x1, y1, x2-x1, y2-y1);
    ctx.restore();

    const lbl = `#${idx+1} ${ann.label}`;
    const tw = ctx.measureText(lbl).width + 10;
    const ty = y1 > fs + 8 ? y1 - fs - 6 : y1 + 2;
    ctx.fillStyle = col;
    ctx.fillRect(x1, ty, tw, fs + 6);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(lbl, x1 + 5, ty + fs + 1);
  });

  if (drawing && startPt && curPt) {
    const x1 = Math.min(startPt.x, curPt.x), y1 = Math.min(startPt.y, curPt.y);
    const w = Math.abs(curPt.x - startPt.x), h = Math.abs(curPt.y - startPt.y);
    ctx.save();
    ctx.strokeStyle = COLORS[activeClass] || '#38bdf8';
    ctx.lineWidth = lw;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x1, y1, w, h);
    ctx.restore();
  }
}

function renderBoxList(){
  const el = document.getElementById('box-list');
  el.innerHTML = '';
  draft.forEach((ann, idx) => {
    const div = document.createElement('div');
    div.className = 'box-row' + (idx === selectedIdx ? ' selected' : '');
    const opts = CLASSES.map(c => `<option value="${c}" ${c===ann.label?'selected':''}>${c}</option>`).join('');
    const [x1,y1,x2,y2] = ann.box.map(v => Math.round(v));
    div.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">` +
      `<strong>#${idx+1}</strong><select data-idx="${idx}">${opts}</select>` +
      `<button data-del="${idx}" style="background:#ef4444;color:#fff;border:none;border-radius:4px;padding:2px 6px;cursor:pointer">X</button></div>` +
      `<div style="color:#94a3b8">[${x1}, ${y1}, ${x2}, ${y2}] (${x2-x1}x${y2-y1})</div>`;
    div.onclick = (e) => {
      if (e.target.tagName === 'SELECT' || e.target.tagName === 'BUTTON') return;
      selectedIdx = idx; redraw(); renderBoxList();
    };
    div.querySelector('select').onchange = (e) => {
      pushUndo(); draft[idx].label = e.target.value; dirty = true; redraw(); updateStatus();
    };
    div.querySelector('button').onclick = () => {
      pushUndo(); draft.splice(idx, 1); selectedIdx = -1; dirty = true; redraw(); renderBoxList(); updateStatus();
    };
    el.appendChild(div);
  });
}

function pushUndo(){ undoStack.push(JSON.stringify(draft)); }

function canvasCoords(e){
  const r = cv.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(cv.width, (e.clientX - r.left) * (cv.width / r.width))),
    y: Math.max(0, Math.min(cv.height, (e.clientY - r.top) * (cv.height / r.height)))
  };
}

cv.addEventListener('mousedown', e => {
  if (!activeImg) return;
  if (panMode || spaceHeld || e.button === 1) {
    e.preventDefault();
    panning = true;
    panStart = {x: e.clientX, y: e.clientY, sl: wrap.scrollLeft, st: wrap.scrollTop};
    return;
  }
  drawing = true; startPt = canvasCoords(e); curPt = startPt;
});
window.addEventListener('mousemove', e => {
  if (panning && panStart) {
    wrap.scrollLeft = panStart.sl - (e.clientX - panStart.x);
    wrap.scrollTop = panStart.st - (e.clientY - panStart.y);
    return;
  }
  if (!drawing) return;
  curPt = canvasCoords(e);
  redraw();
  updateStatus(`[${Math.round(Math.min(startPt.x,curPt.x))}, ${Math.round(Math.min(startPt.y,curPt.y))}, ${Math.round(Math.max(startPt.x,curPt.x))}, ${Math.round(Math.max(startPt.y,curPt.y))}]`);
});
window.addEventListener('mouseup', () => {
  if (panning) { panning = false; panStart = null; return; }
  if (!drawing) return;
  drawing = false;
  const x1 = Math.round(Math.min(startPt.x, curPt.x)), y1 = Math.round(Math.min(startPt.y, curPt.y));
  const x2 = Math.round(Math.max(startPt.x, curPt.x)), y2 = Math.round(Math.max(startPt.y, curPt.y));
  if (x2 - x1 >= 4 && y2 - y1 >= 4) {
    pushUndo();
    draft.push({label: activeClass, box: [x1, y1, x2, y2]});
    selectedIdx = draft.length - 1;
    dirty = true;
    renderBoxList();
  }
  redraw();
  updateStatus();
});

wrap.addEventListener('wheel', e => {
  if (!activeImg) return;
  if (e.ctrlKey || e.shiftKey) {
    e.preventDefault();
    applyZoom(zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15));
  }
}, {passive: false});

document.getElementById('btn-zoom-in').onclick = () => applyZoom(zoom * 1.25);
document.getElementById('btn-zoom-out').onclick = () => applyZoom(zoom / 1.25);
document.getElementById('btn-zoom-fit').onclick = () => fitToViewport();
document.getElementById('btn-zoom-100').onclick = () => applyZoom(1.0);
document.getElementById('btn-pan').onclick = () => {
  panMode = !panMode;
  document.getElementById('btn-pan').classList.toggle('active', panMode);
  updateCursor();
};

document.getElementById('btn-undo').onclick = () => {
  if (!undoStack.length) return;
  draft = JSON.parse(undoStack.pop());
  selectedIdx = -1; dirty = true; redraw(); renderBoxList(); updateStatus();
};
document.getElementById('btn-del').onclick = () => {
  if (selectedIdx < 0 || selectedIdx >= draft.length) return;
  pushUndo(); draft.splice(selectedIdx, 1); selectedIdx = -1; dirty = true; redraw(); renderBoxList(); updateStatus();
};
document.getElementById('btn-clear').onclick = () => {
  if (!draft.length) return;
  pushUndo(); draft = []; selectedIdx = -1; dirty = true; redraw(); renderBoxList(); updateStatus();
};
document.getElementById('btn-save').onclick = async () => {
  if (!activeKey) return;
  if (!confirm(`Confirm saving ${draft.length} manual annotation(s) and marking ${activeKey} as reviewed?`)) return;
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({key: activeKey, annotations: draft, confirmed: true})
  });
  const data = await res.json();
  if (!res.ok) { alert('Save failed: ' + data.error); return; }
  dirty = false;
  const meta = images.find(x => x.key === activeKey);
  meta.annotations = data.annotations;
  meta.annotation_count = data.annotation_count;
  meta.review_status = data.review_status;
  document.getElementById('meta-info').textContent =
    `Category: ${meta.category} | Upright: ${meta.upright_size[0]}x${meta.upright_size[1]} | Status: ${meta.review_status} (${meta.annotation_count})`;
  renderSidebar();
  updateStatus('SAVED & REVIEWED');
};

window.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    document.getElementById('btn-undo').click();
    return;
  }
  if (e.code === 'Space') { e.preventDefault(); spaceHeld = true; updateCursor(); return; }
  if (e.key === '+' || e.key === '=') { applyZoom(zoom * 1.25); return; }
  if (e.key === '-') { applyZoom(zoom / 1.25); return; }
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= CLASSES.length) { activeClass = CLASSES[n-1]; renderClassBar(); }
  if (e.key === 'Delete' || e.key === 'Backspace') document.getElementById('btn-del').click();
});
window.addEventListener('keyup', e => {
  if (e.code === 'Space') { spaceHeld = false; updateCursor(); }
});

renderClassBar();
loadList();
</script>
</body>
</html>
"""


def make_handler(gt_path: Path, external_dir: Path, lock: threading.Lock) -> type[BaseHTTPRequestHandler]:
    """Create a thread-safe HTTP request handler bound to gt_path and external_dir."""

    class AnnotatorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = _UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/images":
                with lock:
                    items = get_images_metadata(gt_path, external_dir=external_dir)
                self._send_json(HTTPStatus.OK, {"classes": ALLOWED_GT_LABELS, "images": items})
                return

            if parsed.path == "/api/image":
                qs = urllib.parse.parse_qs(parsed.query)
                key = (qs.get("key") or [""])[0]
                with lock:
                    store = load_annotation_store(gt_path)
                if key not in store["images"]:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown key: {key}"})
                    return
                entry = store["images"][key]
                img_p = Path(entry["image_path"]) if entry.get("image_path") else (external_dir / key)
                if not img_p.is_file() and (external_dir / key).is_file():
                    img_p = external_dir / key
                upright, _ = load_upright_image(img_p)
                buf = io.BytesIO()
                upright.save(buf, format="JPEG", quality=92)
                raw = buf.getvalue()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/save":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                key = str(payload.get("key", ""))
                anns = payload.get("annotations", [])
                confirmed = bool(payload.get("confirmed", False))
                with lock:
                    res = save_confirmed_annotations(
                        gt_path, key, anns, confirmed=confirmed, external_dir=external_dir
                    )
                self._send_json(HTTPStatus.OK, res)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return AnnotatorHandler


def start_annotation_server(
    gt_path: Path = DEFAULT_GT_FILE,
    external_dir: Path = Path("data/external_test"),
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> ThreadingHTTPServer:
    """Create and return a local interactive annotation server."""
    handler_cls = make_handler(gt_path, external_dir, threading.Lock())
    server = ThreadingHTTPServer((host, port), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Interactive GT Annotator listening at {url} (GT file: {gt_path})")
    if open_browser:
        webbrowser.open(url)
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="External GT visual annotation gallery and interactive bounding-box annotator."
    )
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_FILE)
    parser.add_argument("--external-dir", type=Path, default=Path("data/external_test"))
    parser.add_argument("--output", type=Path, default=DEFAULT_GALLERY_OUTPUT)
    parser.add_argument("--gallery", action="store_true", help="Generate grouped HTML & PNG annotation gallery.")
    parser.add_argument("--serve", action="store_true", help="Launch interactive local bounding-box annotator.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    if not args.gallery and not args.serve:
        args.gallery = True

    if args.gallery:
        res = generate_annotation_gallery(
            gt_path=args.gt, external_dir=args.external_dir, output_dir=args.output
        )
        print(
            f"Annotation gallery generated: {res['gallery_html']} "
            f"({res['total_images']} images: {res['reviewed_images']} reviewed "
            f"[{res['reviewed_zero_box_images']} zero-box], {res['unreviewed_images']} unreviewed)"
        )

    if args.serve:
        server = start_annotation_server(
            gt_path=args.gt,
            external_dir=args.external_dir,
            port=args.port,
            open_browser=not args.no_browser,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nAnnotation server stopped.")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
