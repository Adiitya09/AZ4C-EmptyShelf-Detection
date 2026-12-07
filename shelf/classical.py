"""Approach A: Classical Computer Vision detector using only NumPy and Pillow."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

# Nominal pack dimensions and representative RGB colors (used as priors/prototypes)
PACK_SPECS: dict[str, dict] = {
    "Biscuits": {"w": 72, "h": 46, "body": np.array([235, 130, 40], dtype=np.float32), "accent": np.array([110, 60, 30], dtype=np.float32)},
    "Cereal": {"w": 56, "h": 84, "body": np.array([240, 200, 40], dtype=np.float32), "accent": np.array([200, 40, 45], dtype=np.float32)},
    "Juice": {"w": 34, "h": 78, "body": np.array([60, 160, 80], dtype=np.float32), "accent": np.array([240, 240, 235], dtype=np.float32)},
    "Soap": {"w": 46, "h": 32, "body": np.array([110, 170, 225], dtype=np.float32), "accent": np.array([245, 245, 250], dtype=np.float32)},
    "Noodles": {"w": 60, "h": 58, "body": np.array([200, 40, 45], dtype=np.float32), "accent": np.array([245, 205, 50], dtype=np.float32)},
    "Tea": {"w": 46, "h": 66, "body": np.array([85, 40, 120], dtype=np.float32), "accent": np.array([215, 175, 60], dtype=np.float32)},
}


def _smooth_1d(arr: np.ndarray, radius: int = 2) -> np.ndarray:
    """Box-filter smoothing along axis 0 for 1D or 2D arrays."""
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    pad = np.pad(arr, [(radius, radius)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
    csum = np.cumsum(pad, axis=0, dtype=np.float32)
    zeros = np.zeros((1,) + arr.shape[1:], dtype=np.float32)
    csum = np.concatenate([zeros, csum], axis=0)
    return (csum[k:] - csum[:-k]) / k


def _estimate_illumination(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate column-wise multiplicative illumination from the top board strip (rows 1..6)."""
    top_strip = arr[1:6, :, :]  # (5, W, 3) - guaranteed pure board
    col_rgb = np.median(top_strip, axis=0)  # (W, 3)
    col_rgb_smooth = _smooth_1d(col_rgb, radius=2)
    col_lum = np.mean(col_rgb_smooth, axis=1)  # (W,)
    ref_lum = float(np.median(col_lum))
    scale = np.clip(col_lum / max(ref_lum, 1.0), 0.2, 3.0)
    norm_arr = arr / scale[None, :, None]
    board_rgb = np.median(norm_arr[1:6, :, :], axis=(0, 1))
    return norm_arr, board_rgb, scale


def _find_shelves(norm_arr: np.ndarray, board_rgb: np.ndarray) -> list[tuple[int, int]]:
    """Segment horizontal shelf bays (y1, y2) by detecting horizontal board bands."""
    h, _, _ = norm_arr.shape
    dist_board = np.linalg.norm(norm_arr - board_rgb[None, None, :], axis=2)
    row_p35 = np.percentile(dist_board, 35, axis=1)
    row_p65 = np.percentile(dist_board, 65, axis=1)
    is_board = (row_p35 < 22.0) & (row_p65 < 32.0)

    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y in range(h):
        if is_board[y] and not in_band:
            start = y
            in_band = True
        elif not is_board[y] and in_band:
            if y - start >= 5:
                bands.append((start, y))
            in_band = False
    if in_band and h - start >= 5:
        bands.append((start, h))

    shelves: list[tuple[int, int]] = []
    for a, b in zip(bands[:-1], bands[1:]):
        y1, y2 = a[1], b[0]
        if y2 - y1 >= 40:
            shelves.append((y1, y2))

    if not shelves:
        return [(12, 114), (127, 229), (242, 344), (357, 459)]
    return shelves


def _classify_pack(
    crop_norm: np.ndarray, w: int, h: int, available_classes: list[str]
) -> tuple[str, float]:
    """Classify a detected pack crop using (w, h) geometry and normalized RGB color."""
    ch, cw, _ = crop_norm.shape
    y0, y1 = min(2, ch // 4), max(ch - 2, ch // 2 + 1)
    x0, x1 = min(2, cw // 4), max(cw - 2, cw // 2 + 1)
    inner = crop_norm[y0:y1, x0:x1, :]
    mean_rgb = np.mean(inner, axis=(0, 1))
    top_rgb = np.mean(inner[: max(1, inner.shape[0] // 4), :, :], axis=(0, 1))

    best_cls = available_classes[0]
    best_cost = float("inf")
    costs = []
    for cls in available_classes:
        spec = PACK_SPECS[cls]
        dw = (w - spec["w"]) / 3.5
        dh = (h - spec["h"]) / 3.5
        geom_cost = dw * dw + dh * dh

        d_body = float(np.linalg.norm(mean_rgb - spec["body"])) / 45.0
        d_top = min(
            float(np.linalg.norm(top_rgb - spec["body"])),
            float(np.linalg.norm(top_rgb - spec["accent"])),
        ) / 45.0
        cost = geom_cost + 0.8 * d_body * d_body + 0.4 * d_top * d_top
        costs.append((cost, cls))
        if cost < best_cost:
            best_cost = cost
            best_cls = cls

    costs.sort(key=lambda t: t[0])
    margin = (costs[1][0] - costs[0][0]) if len(costs) > 1 else 5.0
    score = float(np.clip(0.65 + 0.33 * (1.0 - np.exp(-0.5 * margin)) - 0.03 * best_cost, 0.52, 0.99))
    return best_cls, score


def _segment_packs_on_shelf(
    arr: np.ndarray, norm_arr: np.ndarray, y1: int, y2: int
) -> list[dict]:
    """Detect all foreground pack segments on a single shelf (y1, y2)."""
    _, w_img, _ = arr.shape
    level = y2 - y1
    available_classes = [c for c, sp in PACK_SPECS.items() if sp["h"] + 3 <= level - 14]
    if not available_classes:
        available_classes = list(PACK_SPECS.keys())

    # Use local per-column back wall RGB from [y1+3 : y1+12] directly on raw arr
    # so horizontal lighting gradients and vertical shadow bands cancel identically.
    top_back_raw = np.median(arr[y1 + 3 : min(y1 + 12, y2 - 1), :, :], axis=0)  # (W, 3)
    back_col = _smooth_1d(top_back_raw, radius=2)  # (W, 3)

    # Also compute adaptive illumination-scaled threshold per column
    back_lum = np.mean(back_col, axis=1)  # (W,)
    med_lum = max(float(np.median(back_lum)), 1.0)
    col_thresh = np.clip(26.0 * (back_lum / med_lum), 16.0, 38.0)

    y_top_search = y1 + 3
    y_bot_search = max(y_top_search + 10, y2 - 7)
    strip = arr[y_top_search:y_bot_search, :, :]
    diff = np.linalg.norm(strip - back_col[None, :, :], axis=2)  # (S, W)

    fg_mask = diff > col_thresh[None, :]
    col_fg_count = np.sum(fg_mask, axis=0)
    active_col = col_fg_count >= 16

    spans: list[tuple[int, int]] = []
    in_span = False
    sx = 0
    for x in range(w_img):
        if active_col[x] and not in_span:
            sx = x
            in_span = True
        elif not active_col[x] and in_span:
            if x - sx >= 20:
                spans.append((sx, x))
            in_span = False
    if in_span and w_img - sx >= 20:
        spans.append((sx, w_img))

    # Split any accidentally merged adjacent packs
    min_pack_w = min(PACK_SPECS[c]["w"] for c in available_classes) - 4
    max_single_w = max(PACK_SPECS[c]["w"] for c in available_classes) + 6
    refined_spans: list[tuple[int, int]] = []
    for x1, x2 in spans:
        sw = x2 - x1
        if sw <= max_single_w:
            refined_spans.append((x1, x2))
        else:
            col_energy = np.mean(diff[:, x1:x2], axis=0)
            splits = [0]
            pos = min_pack_w
            while pos < sw - min_pack_w:
                win_start = max(splits[-1] + min_pack_w, pos - 8)
                win_end = min(sw - min_pack_w, pos + 16)
                if win_start < win_end:
                    rel_min = int(np.argmin(col_energy[win_start:win_end]))
                    cut = win_start + rel_min
                    if col_energy[cut] < 0.65 * np.median(col_energy):
                        splits.append(cut)
                        pos = cut + min_pack_w
                        continue
                pos += 4
            splits.append(sw)
            for a, b in zip(splits[:-1], splits[1:]):
                if b - a >= 20:
                    refined_spans.append((x1 + a, x1 + b))

    # Refine pack_y1 using local column diff in full shelf strip [y1+3 : y2]
    full_strip = arr[y1 + 3 : y2, :, :]
    full_diff = np.linalg.norm(full_strip - back_col[None, :, :], axis=2)

    packs: list[dict] = []
    for x1, x2 in refined_spans:
        pad_x = max(1, (x2 - x1) // 6)
        xa, xb = x1 + pad_x, max(x1 + pad_x + 1, x2 - pad_x)
        col_prof = np.median(full_diff[:, xa:xb], axis=1)
        thresh_loc = float(np.median(col_thresh[xa:xb]))
        is_fg = col_prof > thresh_loc
        # Find top of contiguous pack body scanning downward or requiring >= 15 fg rows below
        fg_rows = np.where(is_fg)[0]
        if len(fg_rows) < 16:
            continue
        # Walk up from bottom of shelf (near y2 - 10) until background starts
        anchor = max(0, len(is_fg) - 12)
        top_idx = anchor
        while top_idx > 0 and (is_fg[top_idx - 1] or (top_idx >= 2 and is_fg[top_idx - 2])):
            top_idx -= 1
        pack_y1 = (y1 + 3) + top_idx
        pack_y2 = y2
        pw = x2 - x1
        ph = pack_y2 - pack_y1
        if pw < 20 or ph < 22:
            continue
        # Re-normalize crop locally using back_lum ratio if top board had slight noise
        crop_norm = norm_arr[pack_y1:pack_y2, x1:x2, :]
        cls, score = _classify_pack(crop_norm, pw, ph, available_classes)
        packs.append({"label": cls, "box": [int(x1), int(pack_y1), int(x2), int(pack_y2)], "score": score})

    return packs


def _estimate_spacing(packs: list[dict]) -> float:
    """Estimate typical inter-facing gap from adjacent packs on the shelf."""
    gaps = [
        b["box"][0] - a["box"][2]
        for a, b in zip(packs, packs[1:])
        if 2 <= (b["box"][0] - a["box"][2]) <= 18
    ]
    if gaps:
        return float(np.median(gaps))
    return 7.0


def _infer_gaps_for_span(
    span_x1: int,
    span_x2: int,
    y2: int,
    sp: float,
    left_cls: str | None,
    right_cls: str | None,
) -> list[dict]:
    """Place k individual gap boxes inside an empty horizontal span [span_x1, span_x2]."""
    span_w = span_x2 - span_x1
    candidates = [c for c in (left_cls, right_cls) if c is not None]
    if not candidates:
        return []
    min_nw = min(PACK_SPECS[c]["w"] for c in candidates)
    if span_w < min_nw + 0.4 * sp:
        return []

    best_fit = None
    best_err = float("inf")
    for cls in dict.fromkeys(candidates):
        nw = PACK_SPECS[cls]["w"]
        max_k = max(1, int((span_w + sp) // (nw + 2)) + 1)
        for k in range(1, max_k + 1):
            expected_w = k * nw + (k + 1) * sp
            err = abs(span_w - expected_w)
            if err < best_err:
                best_err = err
                best_fit = (cls, k)

    if best_fit is None:
        return []
    cls, k = best_fit
    nw, nh = PACK_SPECS[cls]["w"], PACK_SPECS[cls]["h"]

    if best_err > 0.55 * nw and span_w < nw + sp:
        return []

    total_gap_space = max(0.0, span_w - k * nw)
    step_sp = total_gap_space / (k + 1)
    gaps: list[dict] = []
    for i in range(k):
        gx1 = int(round(span_x1 + step_sp * (i + 1) + nw * i))
        gx2 = gx1 + nw
        gy1 = max(0, y2 - nh)
        gy2 = y2
        gx1 = max(0, min(639, gx1))
        gx2 = max(gx1 + 1, min(640, gx2))
        conf = float(np.clip(0.92 - 0.35 * (best_err / max(nw, 1)), 0.55, 0.96))
        gaps.append({"label": "gap", "box": [gx1, gy1, gx2, gy2], "score": conf})
    return gaps


def detect_classical(image_path: str | Path) -> list[dict]:
    """Run Classical CV pack and gap detection on a 640x480 shelf image."""
    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    norm_arr, board_rgb, _ = _estimate_illumination(arr)
    shelves = _find_shelves(norm_arr, board_rgb)

    detections: list[dict] = []
    for y1, y2 in shelves:
        packs = _segment_packs_on_shelf(arr, norm_arr, y1, y2)
        packs.sort(key=lambda d: d["box"][0])
        detections.extend(packs)

        if not packs:
            continue
        sp = _estimate_spacing(packs)

        if packs[0]["box"][0] > 0:
            detections.extend(
                _infer_gaps_for_span(0, packs[0]["box"][0], y2, sp, None, packs[0]["label"])
            )
        for a, b in zip(packs, packs[1:]):
            if b["box"][0] > a["box"][2]:
                detections.extend(
                    _infer_gaps_for_span(
                        a["box"][2], b["box"][0], y2, sp, a["label"], b["label"]
                    )
                )
        if packs[-1]["box"][2] < arr.shape[1]:
            detections.extend(
                _infer_gaps_for_span(
                    packs[-1]["box"][2], arr.shape[1], y2, sp, packs[-1]["label"], None
                )
            )

    return detections
