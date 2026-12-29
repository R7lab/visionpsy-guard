"""Pure NumPy + Pillow pixel-physics legibility checks for VisionPsy-Guard v2.

Computes real sharpness (Laplacian variance, Sobel gradient percentile, edge
crispness ratio) and local luminance contrast directly on the un-gridded
screenshot body (excluding the top browser chrome strip so crisp browser chrome
never masks a low-contrast page body).

Zero model calls, zero OCR, zero external dependencies beyond NumPy + Pillow.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image

from som_grid import cell_bounds, is_valid_cell

# Physical thresholds calibrated from edge/contrast physics with wide safety margins:
# - Crisp digital UIs (even dark modals, heavy JPEG Q=14, spinners) exhibit
#   laplacian_var >> 100, sharp_ratio >= 0.20, sobel_p995 >> 400, tile_range_p95 >= 100.
# - Genuinely blurred / defocused UIs exhibit laplacian_var < 10, sharp_ratio < 0.08.
# - Severe WCAG-failing low-contrast UIs exhibit tile_range_p95 < 30, global_range < 30.
BLUR_LAP_VAR_MIN = 25.0
BLUR_SHARP_RATIO_MIN = 0.12
BLUR_SOBEL_P995_MIN = 180.0

LOW_CONTRAST_TILE_P95_MIN = 45.0
LOW_CONTRAST_TILE_MAX_MIN = 80.0
LOW_CONTRAST_GLOBAL_RANGE_MIN = 45.0


def _compute_gray_metrics(gray: np.ndarray) -> Dict[str, float]:
    """Compute sharpness and local-contrast physics on a 2D float32 grayscale array."""
    h, w = gray.shape
    if h < 16 or w < 16:
        return {
            "laplacian_var": 0.0,
            "sobel_p995": 0.0,
            "edge_sharp_pct": 0.0,
            "sharp_ratio": 0.0,
            "tile_range_p95": 0.0,
            "tile_range_max": 0.0,
            "global_range": 0.0,
        }

    # Discrete 3x3 Laplacian: [0, 1, 0; 1, -4, 1; 0, 1, 0]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    lap_p995 = float(np.percentile(np.abs(lap), 99.5))

    # Sobel gradient magnitude
    gx = (
        gray[:-2, 2:] + 2.0 * gray[1:-1, 2:] + gray[2:, 2:]
        - gray[:-2, :-2] - 2.0 * gray[1:-1, :-2] - gray[2:, :-2]
    )
    gy = (
        gray[2:, :-2] + 2.0 * gray[2:, 1:-1] + gray[2:, 2:]
        - gray[:-2, :-2] - 2.0 * gray[:-2, 1:-1] - gray[:-2, 2:]
    )
    gmag = np.sqrt(gx * gx + gy * gy)
    sobel_p995 = float(np.percentile(gmag, 99.5))
    edge_sharp_pct = float(np.mean(gmag > 120.0) * 100.0)

    # Ratio of high-frequency Laplacian response to Sobel edge energy.
    # Stays low on blurred images even when framed by crisp rotation/letterbox borders.
    sharp_ratio = float(lap_p995 / max(1.0, sobel_p995))

    # Local luminance contrast over non-overlapping tiles (adaptive up to 32x32).
    tile = min(32, max(8, min(h, w) // 4))
    bh = h // tile
    bw = w // tile
    if bh >= 1 and bw >= 1:
        cropped = gray[: bh * tile, : bw * tile]
        tiles = cropped.reshape(bh, tile, bw, tile).transpose(0, 2, 1, 3).reshape(-1, tile * tile)
        tile_ranges = np.percentile(tiles, 98, axis=1) - np.percentile(tiles, 2, axis=1)
        tile_range_p95 = float(np.percentile(tile_ranges, 95))
        tile_range_max = float(np.max(tile_ranges))
    else:
        rng = float(np.percentile(gray, 98) - np.percentile(gray, 2))
        tile_range_p95 = rng
        tile_range_max = rng

    p_hi, p_lo = np.percentile(gray, [99.5, 0.5])
    global_range = float(p_hi - p_lo)

    return {
        "laplacian_var": round(lap_var, 2),
        "sobel_p995": round(sobel_p995, 2),
        "edge_sharp_pct": round(edge_sharp_pct, 3),
        "sharp_ratio": round(sharp_ratio, 4),
        "tile_range_p95": round(tile_range_p95, 2),
        "tile_range_max": round(tile_range_max, 2),
        "global_range": round(global_range, 2),
    }


def _judge_metrics(m: Dict[str, float]) -> Tuple[bool, bool]:
    """Return (is_blurry, is_low_contrast) from computed physics metrics."""
    is_blurry = (
        m["laplacian_var"] < BLUR_LAP_VAR_MIN
        or m["sharp_ratio"] < BLUR_SHARP_RATIO_MIN
        or m["sobel_p995"] < BLUR_SOBEL_P995_MIN
    )
    is_low_contrast = (
        m["tile_range_p95"] < LOW_CONTRAST_TILE_P95_MIN
        or m["tile_range_max"] < LOW_CONTRAST_TILE_MAX_MIN
        or m["global_range"] < LOW_CONTRAST_GLOBAL_RANGE_MIN
    )
    return is_blurry, is_low_contrast


def assess_legibility(
    image: Image.Image,
    target_cell: str | None = None,
    header_frac: float = 0.08,
) -> Dict[str, Any]:
    """Evaluate physical sharpness and local luminance contrast of an un-gridded screenshot.

    Returns a dict with:
      - is_blurry (bool)
      - is_low_contrast (bool)
      - is_legible (bool)
      - reason (str): 'ok' | 'pixel_blur' | 'pixel_low_contrast' | 'pixel_blur_and_low_contrast'
      - metrics (dict): viewport-body physics
      - cell_metrics (dict | None): optional target-cell ROI physics
    """
    gray_full = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray_full.shape
    y_start = int(round(h * max(0.0, min(0.25, header_frac))))
    body = gray_full[y_start:, :] if h - y_start >= 32 else gray_full

    metrics = _compute_gray_metrics(body)
    is_blurry, is_low_contrast = _judge_metrics(metrics)

    cell_metrics = None
    if target_cell and is_valid_cell(target_cell):
        x0, y0, x1, y1 = cell_bounds(target_cell, w, h)
        # Pad slightly so button edges right along cell boundaries are included
        pad_x = max(8, (x1 - x0) // 10)
        pad_y = max(8, (y1 - y0) // 10)
        cx0, cy0 = max(0, x0 - pad_x), max(y_start, y0 - pad_y)
        cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
        if cx1 - cx0 >= 16 and cy1 - cy0 >= 16:
            cell_metrics = _compute_gray_metrics(gray_full[cy0:cy1, cx0:cx1])

    if is_blurry and is_low_contrast:
        reason = "pixel_blur_and_low_contrast"
    elif is_blurry:
        reason = "pixel_blur"
    elif is_low_contrast:
        reason = "pixel_low_contrast"
    else:
        reason = "ok"

    return {
        "is_blurry": is_blurry,
        "is_low_contrast": is_low_contrast,
        "is_legible": not (is_blurry or is_low_contrast),
        "reason": reason,
        "metrics": metrics,
        "cell_metrics": cell_metrics,
    }
