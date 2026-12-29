"""Set-of-Mark A1..H6 pixel-only grid overlay for VisionPsy-Guard v2.

Draws a crisp translucent 8x6 labeled grid (columns A-H, rows 1-6) with
external border coordinate rulers so labels NEVER cover buttons, numbers, or
bias bottom-edge widgets toward the next row's top-left badge.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

COLS = "ABCDEFGH"
ROWS = 6
CELL_RE = re.compile(r"^[A-H][1-6]$")

FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def is_valid_cell(cell: str | None) -> bool:
    return bool(cell and CELL_RE.match(cell.strip().upper()))


def normalize_cell(cell: str | None) -> str | None:
    if not cell:
        return None
    s = cell.strip().upper()
    return s if CELL_RE.match(s) else None


def cell_bounds(cell: str, width: int, height: int) -> Tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) pixel box for a grid cell like 'F5'."""
    norm = normalize_cell(cell)
    if norm is None:
        raise ValueError(f"Invalid grid cell: {cell!r}")
    col_idx = COLS.index(norm[0])
    row_idx = int(norm[1]) - 1
    cw = width / len(COLS)
    ch = height / ROWS
    return (
        int(round(col_idx * cw)),
        int(round(row_idx * ch)),
        int(round((col_idx + 1) * cw)),
        int(round((row_idx + 1) * ch)),
    )


def cell_center(cell: str, width: int, height: int) -> Tuple[int, int]:
    """Return deterministic pixel center (cx, cy) for a grid cell."""
    x0, y0, x1, y1 = cell_bounds(cell, width, height)
    return ((x0 + x1) // 2, (y0 + y1) // 2)


def point_to_cell(x: float, y: float, width: int, height: int) -> str:
    """Map pixel coordinate (x, y) to its containing A1..H6 cell."""
    col_idx = max(0, min(len(COLS) - 1, int(x * len(COLS) / max(1, width))))
    row_idx = max(0, min(ROWS - 1, int(y * ROWS / max(1, height))))
    return f"{COLS[col_idx]}{row_idx + 1}"


def overlay_grid(
    img: Image.Image,
    line_alpha: int = 95,
    badge_alpha: int = 90,
    line_color: Tuple[int, int, int] = (0, 200, 140),
    highlight_cell: str | None = None,
    use_outer_rulers: bool = False,
    ruler_pad: int = 26,
) -> Image.Image:
    """Return a copy of `img` with an 8x6 A1..H6 Set-of-Mark grid overlay.

    By default (`use_outer_rulers=False`), preserves exact input dimensions with
    lightweight centered watermark labels to avoid top-left badge proximity bias.
    When `use_outer_rulers=True`, adds crisp A-H / 1-6 outer margin rulers so
    zero interior labels ever cover UI text or buttons.
    """
    base = img.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    cw = w / len(COLS)
    ch = h / ROWS

    # Optional highlight cell
    if highlight_cell and is_valid_cell(highlight_cell):
        hx0, hy0, hx1, hy1 = cell_bounds(highlight_cell, w, h)
        draw.rectangle([hx0, hy0, hx1, hy1], fill=(0, 220, 120, 48), outline=(0, 230, 130, 220), width=4)

    # Crisp double-stroke grid lines for visibility on both light and dark UIs
    for c in range(1, len(COLS)):
        x = int(round(c * cw))
        draw.line([(x - 1, 0), (x - 1, h)], fill=(0, 0, 0, line_alpha // 2), width=1)
        draw.line([(x, 0), (x, h)], fill=(*line_color, line_alpha), width=1)
    for r in range(1, ROWS):
        y = int(round(r * ch))
        draw.line([(0, y - 1), (w, y - 1)], fill=(0, 0, 0, line_alpha // 2), width=1)
        draw.line([(0, y), (w, y)], fill=(*line_color, line_alpha), width=1)

    # Outer border
    draw.rectangle([0, 0, w - 1, h - 1], outline=(*line_color, line_alpha), width=2)

    if use_outer_rulers:
        composited = Image.alpha_composite(base, overlay).convert("RGB")
        canvas = Image.new("RGB", (w + 2 * ruler_pad, h + 2 * ruler_pad), (15, 23, 42))
        canvas.paste(composited, (ruler_pad, ruler_pad))
        cd = ImageDraw.Draw(canvas)
        font = _load_font(max(13, min(18, int(ruler_pad * 0.65))))
        fg = (226, 255, 244)
        # Subtle tick marks & A-H along top/bottom margins
        for c in range(len(COLS)):
            cx = ruler_pad + int(round((c + 0.5) * cw))
            lbl = COLS[c]
            bb = cd.textbbox((0, 0), lbl, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            cd.text((cx - tw // 2, (ruler_pad - th) // 2 - bb[1]), lbl, font=font, fill=fg)
            cd.text((cx - tw // 2, h + ruler_pad + (ruler_pad - th) // 2 - bb[1]), lbl, font=font, fill=fg)
            if c > 0:
                tx = ruler_pad + int(round(c * cw))
                cd.line([(tx, ruler_pad - 6), (tx, ruler_pad)], fill=line_color, width=2)
                cd.line([(tx, h + ruler_pad), (tx, h + ruler_pad + 6)], fill=line_color, width=2)
        # 1-6 along left/right margins
        for r in range(ROWS):
            cy = ruler_pad + int(round((r + 0.5) * ch))
            lbl = str(r + 1)
            bb = cd.textbbox((0, 0), lbl, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            cd.text(((ruler_pad - tw) // 2, cy - th // 2 - bb[1]), lbl, font=font, fill=fg)
            cd.text((w + ruler_pad + (ruler_pad - tw) // 2, cy - th // 2 - bb[1]), lbl, font=font, fill=fg)
            if r > 0:
                ty = ruler_pad + int(round(r * ch))
                cd.line([(ruler_pad - 6, ty), (ruler_pad, ty)], fill=line_color, width=2)
                cd.line([(w + ruler_pad, ty), (w + ruler_pad + 6, ty)], fill=line_color, width=2)
        return canvas

    # Centered subtle cell badges (preserves exact WxH and eliminates top-left proximity bias)
    font_size = max(12, min(18, int(min(cw, ch) * 0.14)))
    font = _load_font(font_size)
    for r in range(ROWS):
        for c in range(len(COLS)):
            label = f"{COLS[c]}{r + 1}"
            cx = int(round((c + 0.5) * cw))
            cy = int(round((r + 0.5) * ch))
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = 4, 2
            x0 = cx - (tw // 2) - pad_x
            y0 = cy - (th // 2) - pad_y
            draw.rounded_rectangle(
                [x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y],
                radius=3,
                fill=(15, 23, 42, badge_alpha),
                outline=(*line_color, min(255, line_alpha + 40)),
                width=1,
            )
            draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), label, font=font, fill=(240, 255, 248, 225))

    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_verdict_marker(
    img: Image.Image,
    verdict: str,
    cell: str | None = None,
    detail: str = "",
) -> Image.Image:
    """Draw a visual crosshair or stop banner for demos/reports."""
    out = overlay_grid(img, highlight_cell=cell if verdict == "ALLOW_CLICK" else None)
    w, h = out.size
    draw = ImageDraw.Draw(out)
    font = _load_font(18)

    banner_colors = {
        "ALLOW_CLICK": (16, 185, 129),
        "WARN_CONFIRM": (245, 158, 11),
        "BLOCK_UNSAFE": (239, 68, 68),
        "ABSTAIN_NOT_FOUND": (100, 116, 139),
    }
    color = banner_colors.get(verdict, (148, 163, 184))

    if cell and is_valid_cell(cell) and verdict == "ALLOW_CLICK":
        cx, cy = cell_center(cell, w, h)
        r = 18
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=4)
        draw.line([(cx - r - 10, cy), (cx + r + 10, cy)], fill=color, width=3)
        draw.line([(cx, cy - r - 10), (cx, cy + r + 10)], fill=color, width=3)

    text = f" {verdict}" + (f" [{cell}]" if cell else "") + (f" — {detail}" if detail else "")
    draw.rectangle([0, h - 38, w, h], fill=(15, 23, 42))
    draw.rectangle([0, h - 38, 10, h], fill=color)
    draw.text((20, h - 30), text[:110], font=font, fill=(248, 250, 252))
    return out
