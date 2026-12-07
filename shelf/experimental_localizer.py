"""Experimental real-world shelf localization and scale-adaptive detection.

This module is strictly isolated from the official AZ4C baseline in
``shelf/detector.py`` and ``shelf/classical.py``. It separates shelf-bay
localization from product/gap detection, honors EXIF orientation, estimates
local shelf-line angles across depth zones, supports close-up and variable
shelf counts, filters pegboard/sign artifacts, and never falls back to
hardcoded 640x480 shelf coordinates.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .classical import PACK_SPECS
from .eval import compute_iou_matrix

EXIF_ORIENTATION_TAG = 274
GENERIC_PRODUCT_LABEL = "product"


def apply_nms(detections: list[dict], iou_thresh: float = 0.45) -> list[dict]:
    """Apply greedy confidence-ordered Non-Maximum Suppression across detections."""
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda d: -float(d.get("score", 0.0)))
    boxes = np.array([d["box"] for d in ordered], dtype=np.float32)
    ious = compute_iou_matrix(boxes, boxes)

    kept: list[dict] = []
    suppressed = np.zeros(len(ordered), dtype=bool)
    for i, det in enumerate(ordered):
        if suppressed[i]:
            continue
        kept.append(det)
        # Suppress overlapping detections of the same broad category (product vs gap)
        # or very high overlap (>= 0.70) across any labels.
        is_gap_i = det["label"] == "gap"
        for j in range(i + 1, len(ordered)):
            if suppressed[j]:
                continue
            is_gap_j = ordered[j]["label"] == "gap"
            thresh = iou_thresh if is_gap_i == is_gap_j else max(0.70, iou_thresh)
            if ious[i, j] >= thresh:
                suppressed[j] = True
    return kept


def _box_filter_1d(arr: np.ndarray, radius: int, axis: int = 0) -> np.ndarray:
    """Fast 1D box smoothing along the specified axis."""
    if radius <= 0 or arr.shape[axis] == 0:
        return arr.astype(np.float32, copy=False)
    moved = np.moveaxis(arr.astype(np.float32, copy=False), axis, 0)
    k = 2 * radius + 1
    pad = np.pad(moved, [(radius, radius)] + [(0, 0)] * (moved.ndim - 1), mode="edge")
    csum = np.cumsum(pad, axis=0, dtype=np.float32)
    zeros = np.zeros((1,) + moved.shape[1:], dtype=np.float32)
    csum = np.concatenate([zeros, csum], axis=0)
    smoothed = (csum[k:] - csum[:-k]) / float(k)
    return np.moveaxis(smoothed, 0, axis)


def upright_box_to_raw(
    box: list[float] | tuple[float, float, float, float],
    orientation: int,
    upright_size: tuple[int, int],
) -> list[float]:
    """Map an [x1, y1, x2, y2] box from EXIF-upright coordinates to raw stored pixels."""
    x1, y1, x2, y2 = (float(v) for v in box)
    uw, uh = upright_size
    if orientation == 2:
        nx1, ny1, nx2, ny2 = uw - x2, y1, uw - x1, y2
    elif orientation == 3:
        nx1, ny1, nx2, ny2 = uw - x2, uh - y2, uw - x1, uh - y1
    elif orientation == 4:
        nx1, ny1, nx2, ny2 = x1, uh - y2, x2, uh - y1
    elif orientation == 5:
        nx1, ny1, nx2, ny2 = y1, x1, y2, x2
    elif orientation == 6:
        nx1, ny1, nx2, ny2 = y1, uw - x2, y2, uw - x1
    elif orientation == 7:
        nx1, ny1, nx2, ny2 = uh - y2, uw - x2, uh - y1, uw - x1
    elif orientation == 8:
        nx1, ny1, nx2, ny2 = uh - y2, x1, uh - y1, x2
    else:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    return [
        round(min(nx1, nx2), 2),
        round(min(ny1, ny2), 2),
        round(max(nx1, nx2), 2),
        round(max(ny1, ny2), 2),
    ]


def raw_box_to_upright(
    box: list[float] | tuple[float, float, float, float],
    orientation: int,
    raw_size: tuple[int, int],
) -> list[float]:
    """Map an [x1, y1, x2, y2] box from raw stored pixels to EXIF-upright coordinates."""
    x1, y1, x2, y2 = (float(v) for v in box)
    rw, rh = raw_size
    if orientation == 2:
        nx1, ny1, nx2, ny2 = rw - x2, y1, rw - x1, y2
    elif orientation == 3:
        nx1, ny1, nx2, ny2 = rw - x2, rh - y2, rw - x1, rh - y1
    elif orientation == 4:
        nx1, ny1, nx2, ny2 = x1, rh - y2, x2, rh - y1
    elif orientation == 5:
        nx1, ny1, nx2, ny2 = y1, x1, y2, x2
    elif orientation == 6:  # Viewer rotates raw 90 CW (270 CCW) -> upright width=rh, height=rw
        nx1, ny1, nx2, ny2 = rh - y2, x1, rh - y1, x2
    elif orientation == 7:
        nx1, ny1, nx2, ny2 = rh - y2, rw - x2, rh - y1, rw - x1
    elif orientation == 8:  # Viewer rotates raw 90 CCW -> upright width=rh, height=rw
        nx1, ny1, nx2, ny2 = y1, rw - x2, y2, rw - x1
    else:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    return [
        round(min(nx1, nx2), 2),
        round(min(ny1, ny2), 2),
        round(max(nx1, nx2), 2),
        round(max(ny1, ny2), 2),
    ]


def load_upright_image(image_path: str | Path) -> tuple[Image.Image, dict]:
    """Load an image, verify it, and apply EXIF orientation while recording geometry."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as im:
        im.verify()

    with Image.open(path) as im:
        raw_w, raw_h = im.size
        if raw_w < 16 or raw_h < 16:
            raise ValueError(f"Image too small ({raw_w}x{raw_h}); minimum 16x16 required.")
        exif = im.getexif()
        orientation = int(exif.get(EXIF_ORIENTATION_TAG, 1) or 1)
        upright = ImageOps.exif_transpose(im).convert("RGB")

    uw, uh = upright.size
    return upright, {
        "raw_size": (raw_w, raw_h),
        "upright_size": (uw, uh),
        "exif_orientation": orientation,
    }


def _shear_y(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Shear a 2D array vertically to align tilted shelf lines to horizontal."""
    if abs(angle_deg) < 1e-3:
        return arr
    h, w = arr.shape
    slope = math.tan(math.radians(angle_deg))
    xs = np.arange(w, dtype=np.float32) - (w - 1) * 0.5
    dy = np.rint(xs * slope).astype(np.int32)
    ys = np.arange(h, dtype=np.int32)[:, None] - dy[None, :]
    valid = (ys >= 0) & (ys < h)
    ys_clipped = np.clip(ys, 0, h - 1)
    out = arr[ys_clipped, np.arange(w)[None, :]]
    return np.where(valid, out, 0.0)


def _find_1d_peaks(profile: np.ndarray, min_dist: int, min_height: float) -> list[int]:
    """Find separated local maxima in a 1D profile."""
    n = len(profile)
    if n < 3:
        return []
    candidates = [
        i
        for i in range(1, n - 1)
        if profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1] and profile[i] >= min_height
    ]
    candidates.sort(key=lambda idx: float(profile[idx]), reverse=True)
    selected: list[int] = []
    for idx in candidates:
        if all(abs(idx - s) >= min_dist for s in selected):
            selected.append(idx)
    selected.sort()
    return selected


def _estimate_local_rails(
    edge_h_smooth: np.ndarray,
    rail_pixel: np.ndarray,
    wh: int,
    ww: int,
) -> tuple[list[dict], float, float, float, float]:
    """Estimate local shelf-rail lines across overlapping vertical zones and +/-18 deg angles."""
    zones = [
        (0, int(round(0.46 * wh))),
        (int(round(0.24 * wh)), int(round(0.76 * wh))),
        (int(round(0.54 * wh)), wh),
    ]
    angles = tuple(float(a) for a in range(-18, 20, 2))
    min_dist = max(20, int(round(0.075 * wh)))
    smooth_r = max(1, wh // 160)

    # First compute global 0-deg baseline stats for noise floor & SNR
    global_cov = np.mean(_box_filter_1d(rail_pixel, radius=max(1, wh // 180), axis=0), axis=1, keepdims=True)
    global_energy = edge_h_smooth * (0.15 + 0.85 * (global_cov ** 1.5))
    global_prof = _box_filter_1d(np.mean(global_energy, axis=1), radius=smooth_r, axis=0)
    med_r = float(np.median(global_prof))
    mad_r = float(np.median(np.abs(global_prof - med_r))) + 1e-4

    raw_rails: list[dict] = []
    zone_peaks_vals: list[float] = []
    max_energy_seen = float(np.max(global_prof))

    for zy1, zy2 in zones:
        if zy2 - zy1 < 24:
            continue
        sub_edge = edge_h_smooth[zy1:zy2, :]
        sub_pix = rail_pixel[zy1:zy2, :]

        best_angle = 0.0
        best_sharp = -1.0
        zero_sharp = 0.0
        best_prof = None
        zero_prof = None

        for angle in angles:
            sh_e = _shear_y(sub_edge, angle)
            sh_p = _shear_y(sub_pix, angle)
            cov_y = np.mean(_box_filter_1d(sh_p, radius=max(1, wh // 180), axis=0), axis=1, keepdims=True)
            cand_e = sh_e * (0.15 + 0.85 * (cov_y ** 1.5))
            prof = _box_filter_1d(np.mean(cand_e, axis=1), radius=smooth_r, axis=0)
            sharp = float(np.percentile(prof, 96) - np.median(prof))
            if angle == 0.0:
                zero_sharp = sharp
                zero_prof = prof
            if sharp > best_sharp:
                best_sharp = sharp
                best_angle = angle
                best_prof = prof

        if best_prof is None or best_sharp <= zero_sharp * 1.07:
            best_angle = 0.0
            best_prof = zero_prof

        assert best_prof is not None
        z_med = float(np.median(best_prof))
        z_mad = float(np.median(np.abs(best_prof - z_med))) + 1e-4
        z_max = float(np.max(best_prof))
        max_energy_seen = max(max_energy_seen, z_max)

        if (z_max - z_med) < 0.30 or z_max < 0.45:
            continue

        thresh = max(z_med + 1.8 * z_mad, z_med + 0.33 * (z_max - z_med), med_r + 1.6 * mad_r)
        z_peaks = _find_1d_peaks(best_prof, min_dist=min_dist, min_height=thresh)
        for p in z_peaks:
            y_mid = zy1 + p
            # Keep peaks away from extreme zone boundary unless near image border
            if (zy1 > 0 and p < 4) or (zy2 < wh and (zy2 - zy1 - p) < 4):
                continue
            val = float(best_prof[p])
            raw_rails.append({"y_mid": float(y_mid), "angle_deg": best_angle, "strength": val})
            zone_peaks_vals.append(val)

    # Deduplicate rails detected in overlapping zones by keeping strongest peak within min_dist
    raw_rails.sort(key=lambda r: r["strength"], reverse=True)
    merged: list[dict] = []
    for r in raw_rails:
        if all(abs(r["y_mid"] - m["y_mid"]) >= min_dist for m in merged):
            merged.append(r)
    merged.sort(key=lambda r: r["y_mid"])

    if len(merged) >= 3:
        top_ref = float(np.percentile([r["strength"] for r in merged], 75))
        merged = [r for r in merged if r["strength"] >= 0.48 * top_ref]

    dom_angle = 0.0
    if merged:
        weights = np.array([r["strength"] for r in merged], dtype=np.float32)
        angs = np.array([r["angle_deg"] for r in merged], dtype=np.float32)
        dom_angle = float(np.sum(weights * angs) / max(float(np.sum(weights)), 1e-6))

    return merged, dom_angle, med_r, mad_r, max_energy_seen


def _sample_trapezoid_bay(
    work_arr: np.ndarray,
    rail_top: dict,
    rail_bot: dict,
    out_h: int,
) -> np.ndarray:
    """Rectify a shelf bay bounded by two independently angled rail lines into a horizontal strip."""
    h, w, _ = work_arr.shape
    xs = np.arange(w, dtype=np.float32) - (w - 1) * 0.5
    s1 = math.tan(math.radians(rail_top["angle_deg"]))
    s2 = math.tan(math.radians(rail_bot["angle_deg"]))

    # Note: _shear_y(angle) shifted row y_orig to y_aligned = y_orig + xs*slope,
    # so the physical line at x is y(x) = y_mid - xs * slope.
    y1_col = rail_top["y_mid"] - xs * s1
    y2_col = rail_bot["y_mid"] - xs * s2

    ts = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    ys = y1_col[None, :] + ts * (y2_col[None, :] - y1_col[None, :])
    ys_idx = np.clip(np.rint(ys).astype(np.int32), 0, h - 1)
    return work_arr[ys_idx, np.arange(w)[None, :], :]


def _bay_has_shelf_structure(bay_rgb: np.ndarray) -> tuple[bool, float]:
    """Validate that a rectified bay strip represents a shelf rather than uniform wall/sky."""
    bh, _, _ = bay_rgb.shape
    if bh < 14:
        return False, 0.0
    lum = 0.299 * bay_rgb[:, :, 0] + 0.587 * bay_rgb[:, :, 1] + 0.114 * bay_rgb[:, :, 2]
    gx = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    gy = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5

    col_profile = np.mean(gx, axis=0)
    col_active_frac = float(np.mean(col_profile > 2.0))
    lum_std = float(np.std(lum))
    edge_mean = float(np.mean(gx)) + 0.5 * float(np.mean(gy))

    has_structure = (lum_std >= 9.0 and edge_mean >= 1.2) or (col_active_frac >= 0.18 and lum_std >= 6.5)
    score = min(1.0, 0.5 * min(1.0, lum_std / 28.0) + 0.5 * min(1.0, edge_mean / 8.0))
    return has_structure, score


def localize_shelves(
    image_path: str | Path,
    work_width: int = 640,
) -> dict:
    """Independently localize variable 1..N shelf bays (including close-ups and tilted views).

    Returns localization status (``"localized"``, ``"uncertain"``, ``"failed"``),
    ``localization_confidence``, ``shelf_bays``, ``rail_ys``, ``tilt_deg``, and EXIF geometry.
    Never falls back to hardcoded 640x480 shelf coordinates.
    """
    try:
        upright, geom = load_upright_image(image_path)
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "status": "failed",
            "localization_confidence": 0.0,
            "shelf_bays": [],
            "rail_ys": [],
            "tilt_deg": 0.0,
            "raw_size": None,
            "upright_size": None,
            "exif_orientation": None,
            "reason": f"{type(exc).__name__}: {exc}",
        }

    uw, uh = geom["upright_size"]
    scale = max(1.0, uw / float(work_width))
    ww = max(64, int(round(uw / scale)))
    wh = max(48, int(round(uh / scale)))
    scale_x = uw / float(ww)
    scale_y = uh / float(wh)

    work_im = upright.resize((ww, wh), Image.Resampling.BILINEAR)
    arr = np.asarray(work_im, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    gy = np.zeros_like(lum)
    gx = np.zeros_like(lum)
    gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5

    edge_h = np.maximum(0.0, gy - 0.85 * gx)
    horiz_rad = max(6, ww // 60)
    edge_h_smooth = _box_filter_1d(edge_h, radius=horiz_rad, axis=1)
    rail_pixel = ((gy > 5.0) & (gx < 0.65 * gy)).astype(np.float32)

    rails, dom_angle, med_r, mad_r, max_r = _estimate_local_rails(edge_h_smooth, rail_pixel, wh, ww)

    if not rails or max_r < 0.45 or (max_r - med_r) < 0.30:
        return {
            "status": "failed",
            "localization_confidence": 0.05,
            "shelf_bays": [],
            "rail_ys": [],
            "tilt_deg": round(dom_angle, 2),
            **geom,
            "reason": "Insufficient horizontal shelf-edge contrast (uniform or non-shelf scene).",
        }

    # Support close-up single shelf bays up to 85% of image height (prevents rejecting close-ups).
    min_bay_h = max(16, int(round(0.06 * wh)))
    max_bay_h = int(round(0.85 * wh))

    bay_pairs: list[tuple[dict, dict]] = []
    for ra, rb in zip(rails[:-1], rails[1:]):
        bh = rb["y_mid"] - ra["y_mid"]
        if min_bay_h <= bh <= max_bay_h:
            bay_pairs.append((ra, rb))

    if bay_pairs:
        med_bh = float(np.median([rb["y_mid"] - ra["y_mid"] for ra, rb in bay_pairs]))
        first_r = rails[0]
        if max(min_bay_h, 0.45 * med_bh) <= first_r["y_mid"] <= 1.85 * med_bh:
            top_y = max(0.0, first_r["y_mid"] - min(med_bh * 1.35, first_r["y_mid"]))
            top_rail = {"y_mid": top_y, "angle_deg": first_r["angle_deg"], "strength": first_r["strength"]}
            bay_pairs.insert(0, (top_rail, first_r))
        last_r = rails[-1]
        if max(min_bay_h, 0.45 * med_bh) <= (wh - last_r["y_mid"]) <= 1.65 * med_bh:
            bot_rail = {"y_mid": min(float(wh - 1), last_r["y_mid"] + med_bh), "angle_deg": last_r["angle_deg"], "strength": last_r["strength"]}
            bay_pairs.append((last_r, bot_rail))
    elif len(rails) == 1:
        # Single strong rail in a close-up: infer bounded close-up bay below top rail or above bottom rail.
        r0 = rails[0]
        if r0["y_mid"] <= 0.30 * wh:
            bot_y = min(float(wh - 1), r0["y_mid"] + 0.62 * wh)
            bay_pairs.append((r0, {"y_mid": bot_y, "angle_deg": r0["angle_deg"], "strength": r0["strength"] * 0.7}))
        elif r0["y_mid"] >= 0.40 * wh:
            top_y = max(0.0, r0["y_mid"] - 0.55 * wh)
            bay_pairs.append(({"y_mid": top_y, "angle_deg": r0["angle_deg"], "strength": r0["strength"] * 0.7}, r0))

    valid_bays: list[dict] = []
    bay_strips: list[tuple[dict, dict, np.ndarray]] = []
    bay_scores: list[float] = []

    for ra, rb in bay_pairs:
        bh_int = max(14, int(round(rb["y_mid"] - ra["y_mid"])))
        rectified = _sample_trapezoid_bay(arr, ra, rb, out_h=bh_int)
        ok, bscore = _bay_has_shelf_structure(rectified)
        if ok:
            avg_ang = 0.5 * (ra["angle_deg"] + rb["angle_deg"])
            valid_bays.append({
                "shelf": len(valid_bays) + 1,
                "y1": round(ra["y_mid"] * scale_y, 2),
                "y2": round(rb["y_mid"] * scale_y, 2),
                "angle_deg": round(avg_ang, 2),
                "bay_score": round(bscore, 4),
            })
            bay_strips.append((ra, rb, rectified))
            bay_scores.append(bscore)

    if not valid_bays:
        return {
            "status": "failed",
            "localization_confidence": 0.10,
            "shelf_bays": [],
            "rail_ys": [round(r["y_mid"] * scale_y, 2) for r in rails],
            "tilt_deg": round(dom_angle, 2),
            **geom,
            "reason": "Candidate horizontal edges lacked internal shelf structure.",
        }

    peak_vals = [r["strength"] for r in rails]
    snr = float(np.clip((np.mean(peak_vals) - med_r) / (mad_r * 6.0 + 1.0), 0.0, 1.0))
    heights = np.array([rb["y_mid"] - ra["y_mid"] for ra, rb, _ in bay_strips], dtype=np.float32)
    is_closeup_bounded = len(valid_bays) == 1 and len(rails) >= 2 and float(heights[0]) >= 0.42 * wh

    if len(heights) >= 2:
        cv = float(np.std(heights) / max(float(np.mean(heights)), 1.0))
        regularity = float(np.clip(1.0 - cv * 1.4, 0.0, 1.0))
    elif is_closeup_bounded:
        regularity = 0.72
    else:
        regularity = 0.45

    bay_mean_score = float(np.mean(bay_scores))
    count_factor = 0.85 if is_closeup_bounded else float(np.clip(len(valid_bays) / 3.0, 0.35, 1.0))

    loc_conf = float(
        np.clip(0.35 * snr + 0.25 * regularity + 0.25 * bay_mean_score + 0.15 * count_factor, 0.0, 0.99)
    )

    if loc_conf < 0.30:
        status = "failed"
        reason = "Very low shelf-edge confidence; rejecting localized bays."
        valid_bays = []
        bay_strips = []
    elif (len(valid_bays) == 1 and not is_closeup_bounded) or loc_conf < 0.55:
        status = "uncertain"
        reason = "Partial or weak shelf-rail evidence; localization marked uncertain."
    else:
        status = "localized"
        kind = "close-up bay" if is_closeup_bounded else f"{len(valid_bays)} shelf bay(s)"
        reason = f"Localized {kind} (dominant tilt={dom_angle:.1f} deg)."

    return {
        "status": status,
        "localization_confidence": round(loc_conf, 4),
        "shelf_bays": valid_bays,
        "rail_ys": [round(r["y_mid"] * scale_y, 2) for r in rails],
        "tilt_deg": round(dom_angle, 2),
        **geom,
        "reason": reason,
        "_work_context": {
            "upright": upright,
            "ww": ww,
            "wh": wh,
            "scale_x": scale_x,
            "scale_y": scale_y,
            "bay_strips": bay_strips,
        },
    }


def _is_pegboard_or_noise(
    crop_rgb: np.ndarray,
    fg_crop: np.ndarray,
    ph: int,
    bay_h: int,
) -> bool:
    """Reject perforated pegboards, wire shelf lips, and low-chroma empty-rack artifacts."""
    fg_fill = float(np.mean(fg_crop))
    if fg_fill < 0.34:
        return True
    chroma = float(np.mean(np.max(crop_rgb, axis=2) - np.min(crop_rgb, axis=2)))
    if fg_fill < 0.52 and chroma < 16.0:
        return True

    lum = 0.299 * crop_rgb[:, :, 0] + 0.587 * crop_rgb[:, :, 1] + 0.114 * crop_rgb[:, :, 2]
    gx = float(np.mean(np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5)) if lum.shape[1] > 2 else 0.0
    gy = float(np.mean(np.abs(lum[2:, :] - lum[:-2, :]) * 0.5)) if lum.shape[0] > 2 else 0.0

    # Short grey metallic wire lips along the bottom of empty shelves are low-chroma and horizontally striped
    if ph < 0.42 * bay_h and chroma < 18.0 and (gy > 1.15 * gx or gx < 3.5):
        return True
    # Uniform/perforated grey metal back panels without colorful packaging or strong vertical edges
    if chroma < 13.0 and gx < 4.5:
        return True
    return False


def _is_white_paper_sign(span_rgb: np.ndarray) -> bool:
    """Reject bright paper notices/signs containing high-contrast dark printed text."""
    if span_rgb.size == 0 or span_rgb.shape[0] < 8 or span_rgb.shape[1] < 8:
        return False
    lum = 0.299 * span_rgb[:, :, 0] + 0.587 * span_rgb[:, :, 1] + 0.114 * span_rgb[:, :, 2]
    p90 = float(np.percentile(lum, 90))
    p10 = float(np.percentile(lum, 10))
    gx = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    gy = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    edge_density = float(np.mean(gx)) + float(np.mean(gy))
    # Printed notices have very bright paper (>175) plus sharp dark text edges
    if p90 >= 175.0 and (p90 - p10) >= 65.0 and edge_density >= 6.5:
        return True
    if float(np.mean(lum)) >= 190.0 and edge_density >= 5.0:
        return True
    return False


def _classify_bay_pack(
    crop_rgb: np.ndarray,
    pw: int,
    ph: int,
    bay_h: int,
    label_mode: str = "auto",
) -> tuple[str, float]:
    """Scale-adaptive pack classification with honest generic 'product' fallback."""
    ch, cw, _ = crop_rgb.shape
    y0, y1 = min(2, ch // 4), max(ch - 2, ch // 2 + 1)
    x0, x1 = min(2, cw // 4), max(cw - 2, cw // 2 + 1)
    inner = crop_rgb[y0:y1, x0:x1, :]
    mean_rgb = np.mean(inner, axis=(0, 1))

    lum_scale = max(float(np.mean(mean_rgb)) / 145.0, 0.35)
    norm_rgb = np.clip(mean_rgb / lum_scale, 0.0, 255.0)

    aspect = pw / max(float(ph), 1.0)
    rel_h = ph / max(float(bay_h), 1.0)

    if label_mode == "generic_product":
        # Confidence reflects foreground structure & reasonable aspect rather than synthetic brand fit.
        geom_score = max(0.0, 1.0 - abs(rel_h - 0.65) * 0.7)
        score = float(np.clip(0.55 + 0.28 * geom_score, 0.50, 0.86))
        return GENERIC_PRODUCT_LABEL, score

    costs: list[tuple[float, str]] = []
    for cls, spec in PACK_SPECS.items():
        spec_aspect = spec["w"] / float(spec["h"])
        spec_rel_h = spec["h"] / 102.0
        geom_cost = ((aspect - spec_aspect) / 0.35) ** 2 + ((rel_h - spec_rel_h) / 0.25) ** 2
        color_dist = float(np.linalg.norm(norm_rgb - spec["body"])) / 65.0
        cost = geom_cost + 0.65 * (color_dist ** 2)
        costs.append((cost, cls))

    costs.sort(key=lambda t: t[0])
    best_cost, best_cls = costs[0]
    margin = (costs[1][0] - costs[0][0]) if len(costs) > 1 else 1.5

    # In 'auto' mode, do not force unknown real-world containers into the 6 synthetic AZ4C classes.
    if label_mode == "auto" and best_cost >= 1.25:
        geom_score = max(0.0, 1.0 - abs(rel_h - 0.65) * 0.7)
        score = float(np.clip(0.52 + 0.26 * geom_score, 0.50, 0.84))
        return GENERIC_PRODUCT_LABEL, score

    score = float(np.clip(0.45 + 0.35 * (1.0 - math.exp(-0.6 * margin)) - 0.05 * best_cost, 0.30, 0.92))
    return best_cls, score


def _detect_within_rectified_bay(
    bay_rgb: np.ndarray,
    rail_top: dict,
    rail_bot: dict,
    ww: int,
    scale_x: float,
    scale_y: float,
    upright_w: int,
    upright_h: int,
    label_mode: str = "auto",
) -> list[dict]:
    """Segment packs & gaps in a rectified shelf bay and map back to angled upright coords."""
    bay_h, bay_w, _ = bay_rgb.shape
    if bay_h < 18:
        return []

    top_end = max(3, min(bay_h - 2, int(round(0.14 * bay_h))))
    back_col = np.median(bay_rgb[1:top_end, :, :], axis=0)
    back_col = _box_filter_1d(back_col, radius=max(2, bay_w // 160), axis=0)

    back_lum = np.mean(back_col, axis=1)
    med_lum = max(float(np.median(back_lum)), 1.0)
    col_thresh = np.clip(24.0 * (back_lum / med_lum), 16.0, 42.0)

    y_top = max(2, int(round(0.06 * bay_h)))
    y_bot = max(y_top + 6, bay_h - max(5, int(round(0.14 * bay_h))))
    strip = bay_rgb[y_top:y_bot, :, :]
    diff = np.linalg.norm(strip - back_col[None, :, :], axis=2)

    fg_mask = diff > col_thresh[None, :]
    min_fg_rows = max(6, int(round(0.26 * (y_bot - y_top))))
    active_col = np.sum(fg_mask, axis=0) >= min_fg_rows

    min_pack_w = max(8, int(round(0.16 * bay_h)))
    # Avoid over-splitting wide real containers (tubs/boxes) while still splitting clear seam valleys
    max_single_w = max(min_pack_w + 8, int(round(0.95 * bay_h)))

    spans: list[tuple[int, int]] = []
    in_span = False
    sx = 0
    for x in range(bay_w):
        if active_col[x] and not in_span:
            sx = x
            in_span = True
        elif not active_col[x] and in_span:
            if x - sx >= min_pack_w:
                spans.append((sx, x))
            in_span = False
    if in_span and bay_w - sx >= min_pack_w:
        spans.append((sx, bay_w))

    # Compute local vertical seam gradient to separate tightly packed adjacent products
    strip_lum = 0.299 * strip[:, :, 0] + 0.587 * strip[:, :, 1] + 0.114 * strip[:, :, 2]
    seam_gx = np.zeros_like(strip_lum)
    seam_gx[:, 1:-1] = np.abs(strip_lum[:, 2:] - strip_lum[:, :-2]) * 0.5
    col_fg_energy = np.mean(diff, axis=0)
    col_seam_edge = np.mean(seam_gx, axis=0)

    refined_spans: list[tuple[int, int]] = []
    for x1, x2 in spans:
        sw = x2 - x1
        if sw <= max_single_w:
            refined_spans.append((x1, x2))
        else:
            # Require a true foreground-energy valley (prevents chopping single wide textured containers)
            seam_score = col_fg_energy[x1:x2] - 0.55 * col_seam_edge[x1:x2]
            med_e = float(np.median(col_fg_energy[x1:x2]))
            splits = [0]
            pos = min_pack_w
            while pos < sw - min_pack_w:
                ws = max(splits[-1] + min_pack_w, pos - max(4, min_pack_w // 3))
                we = min(sw - min_pack_w, pos + max(6, min_pack_w // 2))
                if ws < we:
                    cut = ws + int(np.argmin(seam_score[ws:we]))
                    if col_fg_energy[x1 + cut] < 0.62 * med_e:
                        splits.append(cut)
                        pos = cut + min_pack_w
                        continue
                pos += max(3, min_pack_w // 4)
            splits.append(sw)
            for a, b in zip(splits[:-1], splits[1:]):
                if b - a >= min_pack_w:
                    refined_spans.append((x1 + a, x1 + b))

    full_strip = bay_rgb[2:bay_h, :, :]
    full_diff = np.linalg.norm(full_strip - back_col[None, :, :], axis=2)

    s1 = math.tan(math.radians(rail_top["angle_deg"]))
    s2 = math.tan(math.radians(rail_bot["angle_deg"]))

    def _map_box(wx1: float, by1: float, wx2: float, by2: float) -> list[float]:
        cx = 0.5 * (wx1 + wx2) - (ww - 1) * 0.5
        ry1 = rail_top["y_mid"] - cx * s1
        ry2 = rail_bot["y_mid"] - cx * s2
        t1 = by1 / float(bay_h)
        t2 = by2 / float(bay_h)
        uy1 = max(0.0, min(float(upright_h - 2), (ry1 + t1 * (ry2 - ry1)) * scale_y))
        uy2 = max(uy1 + 2.0, min(float(upright_h), (ry1 + t2 * (ry2 - ry1)) * scale_y))
        return [
            round(max(0.0, wx1 * scale_x), 2),
            round(uy1, 2),
            round(min(float(upright_w), wx2 * scale_x), 2),
            round(uy2, 2),
        ]

    packs: list[dict] = []
    for x1, x2 in refined_spans:
        pad = max(1, (x2 - x1) // 6)
        xa, xb = x1 + pad, max(x1 + pad + 1, x2 - pad)
        col_prof = np.median(full_diff[:, xa:xb], axis=1)
        loc_th = float(np.median(col_thresh[xa:xb]))
        is_fg = col_prof > loc_th
        if int(np.sum(is_fg)) < max(6, int(round(0.22 * bay_h))):
            continue
        anchor = max(0, len(is_fg) - max(4, int(round(0.12 * bay_h))))
        top_idx = anchor
        while top_idx > 0 and (is_fg[top_idx - 1] or (top_idx >= 2 and is_fg[top_idx - 2])):
            top_idx -= 1
        py1 = 2 + top_idx
        py2 = bay_h
        pw, ph = x2 - x1, py2 - py1
        if pw < min_pack_w or ph < max(8, int(round(0.25 * bay_h))):
            continue

        crop_rgb = bay_rgb[py1:py2, x1:x2, :]
        fg_crop = full_diff[max(0, py1 - 2) : max(1, py2 - 2), x1:x2] > loc_th
        if pw >= 0.72 * bay_w:
            lum_crop = 0.299 * crop_rgb[:, :, 0] + 0.587 * crop_rgb[:, :, 1] + 0.114 * crop_rgb[:, :, 2]
            if float(np.mean(np.abs(lum_crop[:, 2:] - lum_crop[:, :-2]) * 0.5)) < 2.5:
                continue
        if _is_pegboard_or_noise(crop_rgb, fg_crop, ph, bay_h):
            continue

        cls, score = _classify_bay_pack(crop_rgb, pw, ph, bay_h, label_mode=label_mode)
        packs.append({
            "label": cls,
            "box": _map_box(x1, py1, x2, py2),
            "score": round(score, 4),
            "_wx1": x1,
            "_wx2": x2,
        })

    detections: list[dict] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in packs]

    nom_gap_w = max(min_pack_w, int(round(0.52 * bay_h)))
    nom_gap_h = max(10, int(round(0.62 * bay_h)))
    spacing = max(2, int(round(0.06 * bay_h)))
    gy1 = max(2, bay_h - nom_gap_h)

    if not packs:
        margin = max(2, int(round(0.03 * bay_w)))
        span_w = bay_w - 2 * margin
        if _is_white_paper_sign(bay_rgb[gy1:bay_h, margin : bay_w - margin, :]):
            return detections
        k = max(1, min(16, int(round(span_w / max(nom_gap_w + spacing, 1)))))
        step = span_w / float(k)
        for i in range(k):
            gx1 = margin + i * step + spacing * 0.5
            gx2 = min(bay_w - margin, gx1 + min(nom_gap_w, step - spacing * 0.5))
            if gx2 > gx1 + 4:
                detections.append({
                    "label": "gap",
                    "box": _map_box(gx1, gy1, gx2, bay_h),
                    "score": 0.65,
                })
        return detections

    empty_spans: list[tuple[int, int]] = []
    if packs[0]["_wx1"] > 0:
        empty_spans.append((0, packs[0]["_wx1"]))
    for a, b in zip(packs, packs[1:]):
        if b["_wx1"] > a["_wx2"]:
            empty_spans.append((a["_wx2"], b["_wx1"]))
    if packs[-1]["_wx2"] < bay_w:
        empty_spans.append((packs[-1]["_wx2"], bay_w))

    for sx1, sx2 in empty_spans:
        sw = sx2 - sx1
        if sw < nom_gap_w + spacing * 0.5:
            continue
        if _is_white_paper_sign(bay_rgb[gy1:bay_h, sx1:sx2, :]):
            continue
        k = max(1, min(14, int(round((sw + spacing) / max(nom_gap_w + spacing, 1)))))
        slot_w = min(float(nom_gap_w), (sw - (k + 1) * spacing) / float(k))
        if slot_w < min_pack_w * 0.7:
            continue
        step_sp = max(1.0, (sw - k * slot_w) / float(k + 1))
        for i in range(k):
            gx1 = sx1 + step_sp * (i + 1) + slot_w * i
            gx2 = min(float(bay_w), gx1 + slot_w)
            if gx2 <= gx1 + 2:
                continue
            conf = float(np.clip(0.84 - 0.08 * abs(sw - (k * nom_gap_w + (k + 1) * spacing)) / max(nom_gap_w, 1), 0.50, 0.90))
            detections.append({
                "label": "gap",
                "box": _map_box(gx1, gy1, gx2, bay_h),
                "score": round(conf, 4),
            })

    return detections


def run_experimental_detection(
    image_path: str | Path,
    work_width: int = 640,
    iou_nms_thresh: float = 0.45,
    label_mode: str = "auto",
) -> dict:
    """Run independent shelf localization followed by bay-scoped detection and NMS."""
    loc = localize_shelves(image_path, work_width=work_width)
    work_ctx = loc.pop("_work_context", None)

    if loc["status"] == "failed" or work_ctx is None:
        return {
            "localization": loc,
            "detections": [],
            "detection_status": "skipped_failed_localization",
        }

    ww = int(work_ctx["ww"])
    scale_x = work_ctx["scale_x"]
    scale_y = work_ctx["scale_y"]
    upright_w, upright_h = loc["upright_size"]

    detections: list[dict] = []
    for ra, rb, rectified in work_ctx["bay_strips"]:
        detections.extend(
            _detect_within_rectified_bay(
                rectified, ra, rb, ww, scale_x, scale_y, upright_w, upright_h, label_mode=label_mode
            )
        )

    detections = apply_nms(detections, iou_thresh=iou_nms_thresh)

    return {
        "localization": loc,
        "detections": detections,
        "detection_status": f"bay_scoped_on_{loc['status']}_shelves",
    }


def detect_experimental(
    image_path: str | Path,
    label_mode: str = "auto",
) -> list[dict]:
    """Convenience wrapper matching detect() list[dict] return shape for experimental tests."""
    return run_experimental_detection(image_path, label_mode=label_mode)["detections"]


def draw_experimental_overlay(
    image_path: str | Path,
    exp_result: dict,
    out_path: Path,
) -> Path:
    """Render EXIF-upright image with angled localized shelf bay lines and detections."""
    from .visualize import (
        DEFAULT_PRODUCT_COLOR,
        GAP_COLOR,
        GAP_FILL_RGBA,
        PRODUCT_COLORS,
        _draw_dashed_rect,
        _draw_label_badge,
        _load_font,
    )

    loc = exp_result["localization"]
    dets = exp_result["detections"]

    with Image.open(image_path) as im:
        base = ImageOps.exif_transpose(im).convert("RGBA")

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(size=max(11, base.size[0] // 140))

    # Draw localized shelf boundaries (angled according to per-bay local tilt)
    w_img, h_img = base.size
    for bay in loc.get("shelf_bays", []):
        y1, y2 = bay["y1"], bay["y2"]
        ang = float(bay.get("angle_deg", 0.0))
        dy = (w_img * 0.5) * math.tan(math.radians(ang))
        line_w = max(2, h_img // 350)
        draw.line([(0, y1 + dy), (w_img, y1 - dy)], fill=(6, 182, 212, 220), width=line_w)
        draw.line([(0, y2 + dy), (w_img, y2 - dy)], fill=(6, 182, 212, 220), width=line_w)

    for det in dets:
        if det["label"] == "gap":
            continue
        x1, y1, x2, y2 = det["box"]
        color = PRODUCT_COLORS.get(det["label"], DEFAULT_PRODUCT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=max(2, w_img // 400))
        _draw_label_badge(draw, f"{det['label']} {det['score']:.2f}", (x1, y1, x2, y2), color, font, base.size)

    for det in dets:
        if det["label"] != "gap":
            continue
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], fill=GAP_FILL_RGBA)
        _draw_dashed_rect(draw, (x1, y1, x2, y2), (*GAP_COLOR, 255), width=max(2, w_img // 350))
        _draw_label_badge(draw, f"GAP {det['score']:.2f}", (x1, y1, x2, y2), GAP_COLOR, font, base.size)

    n_prod = sum(1 for d in dets if d["label"] != "gap")
    n_gap = sum(1 for d in dets if d["label"] == "gap")
    banner = (
        f"Exp | Loc: {loc['status']} ({loc['localization_confidence']:.2f}) | "
        f"Bays: {len(loc.get('shelf_bays', []))} | Tilt: {loc.get('tilt_deg', 0.0):.1f}deg | "
        f"Prod: {n_prod} | Gaps: {n_gap}"
    )
    banner_font = _load_font(size=max(13, w_img // 95))
    bbox = draw.textbbox((0, 0), banner, font=banner_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([8, 8, min(w_img - 8, 22 + tw), 18 + th], fill=(17, 24, 39, 220))
    draw.text((15, 12), banner, fill=(255, 255, 255, 255), font=banner_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_path)
    return out_path
