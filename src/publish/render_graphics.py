"""
Render the weekly NFL MVP board graphic (1080×1350) by compositing headshots,
team logos, chips and stat blocks onto the background in the repo root.

Port of mlb-awards-predictor/src/render_graphics.py: same fonts, card anatomy and
percentile-based select_top_stats, but one board (top-3 cards + compact rows for
ranks 4–10) instead of one graphic per award/league.

Assets come from stinger-assets (STINGER_ASSETS_DIR):
  nfl/headshots/{player_key}.png    nfl/logos/{espn_code}.png   (all lowercase)

Outputs: predictions/{year}/graphics/mvp_board_latest.png
         predictions/{year}/graphics/mvp_board_{year}_wk{NN}.png
         predictions/{year}/graphics/bubble_board_latest.png        ("On the Bubble", ranks 11–15)
         predictions/{year}/graphics/bubble_board_{year}_wk{NN}.png

Run standalone (from the latest board + chips):
    python -m src.publish.render_graphics
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import (
    BOARD_BACKGROUND, BUBBLE_BACKGROUND, BUBBLE_OVERLAY, BUBBLE_RANKS, BUBBLE_SLOTS,
    CURRENT_PRED_DIR, FONTS_DIR, STINGER_ASSETS_DIR,
)
from src.publish.stats import ESPN_TEAM_CODES, STAT_LABELS, format_stat, stat_cols_for

HEADSHOTS_DIR = STINGER_ASSETS_DIR / "nfl" / "headshots"
LOGOS_DIR     = STINGER_ASSETS_DIR / "nfl" / "logos"

# ── Fonts (OFL, committed in assets/fonts; Windows originals as fallback) ──
_F_WIN = Path("C:/Windows/Fonts")


def _find_font(*candidates: Path) -> str:
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[-1])  # not found → _font() falls back to PIL default


FONT_PATH = {
    "agency_bold": _find_font(FONTS_DIR / "Oswald" / "static" / "Oswald-Bold.ttf", _F_WIN / "AGENCYB.TTF"),
    "fg_med_cond": _find_font(FONTS_DIR / "Barlow_Condensed" / "BarlowCondensed-Medium.ttf", _F_WIN / "FRAMDCN.TTF"),
    "fg_demi":     _find_font(FONTS_DIR / "Barlow_Semi_Condensed" / "BarlowSemiCondensed-SemiBold.ttf", _F_WIN / "FRADM.TTF"),
    "fg_demi_cond": _find_font(FONTS_DIR / "Barlow_Condensed" / "BarlowCondensed-SemiBold.ttf", _F_WIN / "FRADMCN.TTF"),
}

# ── Brand colors ──────────────────────────────────────────────────
GOLD  = (255, 210, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
UP    = (60, 200, 90)
DOWN  = (230, 70, 60)
GREY  = (170, 170, 170)

# ── Canvas ────────────────────────────────────────────────────────
IMG_W, IMG_H = 1080, 1350
CONTENT_TOP  = 220          # below the STINGER header band of the background

LOWER_IS_BETTER: set = set()
_HS_ASPECT = 600 / 436      # ESPN headshot ratio (NFL files are 3400×2450 ≈ same)


# ─────────────────────────────────────────────────────────────────
# STAT SELECTOR — same as MLB, reusable across sports
# ─────────────────────────────────────────────────────────────────
def select_top_stats(player_row: pd.Series, pool_df: pd.DataFrame, stat_cols: List[str],
                     n: int = 3, lower_is_better: Optional[set] = None) -> List[str]:
    """Top-n stat columns for this player, ranked by percentile within pool_df.
    Stats missing for the player (e.g. passer rating for an RB) are skipped."""
    lower_is_better = lower_is_better or set()
    pcts: Dict[str, float] = {}
    for col in stat_cols:
        if col not in pool_df.columns:
            continue
        pval = pd.to_numeric(player_row.get(col), errors="coerce")
        if pd.isna(pval):
            continue
        vals = pd.to_numeric(pool_df[col], errors="coerce").dropna()
        if len(vals) < 2:
            continue
        pct = float((vals < pval).sum()) / len(vals) * 100.0
        pcts[col] = (100.0 - pct) if col in lower_is_better else pct
    return [c for c, _ in sorted(pcts.items(), key=lambda x: x[1], reverse=True)[:n]]


# ─────────────────────────────────────────────────────────────────
# IMAGE HELPERS
# ─────────────────────────────────────────────────────────────────
def _font(key: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH[key], size)
    except Exception:
        return ImageFont.load_default()


def _paste(canvas: Image.Image, layer: Image.Image, xy: Tuple[int, int]):
    canvas.paste(layer, xy, layer) if layer.mode == "RGBA" else canvas.paste(layer, xy)


def load_headshot(player_key: str, target_w: int) -> Optional[Image.Image]:
    path = HEADSHOTS_DIR / f"{player_key}.png"
    if not path.exists():
        return None
    try:
        img = Image.open(path).convert("RGBA")
        target_h = max(1, int(round(target_w * img.height / img.width)))
        return img.resize((target_w, target_h), Image.LANCZOS)
    except Exception:
        return None


def load_headshot_placeholder(target_w: int) -> Image.Image:
    target_h = max(1, int(round(target_w / _HS_ASPECT)))
    ph = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    ImageDraw.Draw(ph).rectangle((0, 0, target_w - 1, target_h - 1), fill=(70, 70, 70, 180))
    return ph


def load_logo(team_abbr: str, size: int) -> Image.Image:
    code = ESPN_TEAM_CODES.get(team_abbr.upper(), team_abbr).lower()
    p = LOGOS_DIR / f"{code}.png"
    if p.exists():
        img = Image.open(p).convert("RGBA")
        img.thumbnail((size, size), Image.LANCZOS)
        return img
    return Image.new("RGBA", (size, size), (0, 0, 0, 0))


def overlay_rect(canvas: Image.Image, box: Tuple, radius: int, fill_rgba: Tuple,
                 outline_rgba: Optional[Tuple] = None, outline_w: int = 2):
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(box, radius=radius, fill=fill_rgba,
                                            outline=outline_rgba, width=outline_w)
    canvas.alpha_composite(layer)


def draw_text_centered(draw, cx, y, text, font, fill, stroke_fill=(0, 0, 0), stroke_w=2):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - tw // 2, y), text, font=font, fill=stroke_fill,
              stroke_width=stroke_w, stroke_fill=stroke_fill)
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)
    return th


def text_w(draw, text, font) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0]


def fit_text(draw, text, font, max_w) -> str:
    if text_w(draw, text, font) <= max_w:
        return text
    while len(text) > 4:
        text = text[:-1]
        if text_w(draw, text + "…", font) <= max_w:
            return text + "…"
    return text


def wrap_text(draw, text, font, max_w, max_lines: int) -> List[str]:
    """Greedy word-wrap by pixel width; the last allowed line is ellipsized if it overflows."""
    lines: List[str] = []
    cur = ""
    for word in text.split():
        if cur and text_w(draw, f"{cur} {word}", font) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    lines[-1] = fit_text(draw, lines[-1], font, max_w)
    return lines


def draw_rank_badge(canvas: Image.Image, cx: int, cy: int, r: int, rank: int, size: int,
                    outline_w: int = 2):
    bl = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(bl).ellipse((cx - r, cy - r, cx + r, cy + r),
                               fill=(*GOLD, 255), outline=(*BLACK, 255), width=outline_w)
    canvas.alpha_composite(bl)
    draw = ImageDraw.Draw(canvas)
    font = _font("agency_bold", size)
    bb = draw.textbbox((0, 0), f"#{rank}", font=font)
    draw.text((cx - (bb[2] - bb[0]) // 2 - bb[0], cy - (bb[3] - bb[1]) // 2 - bb[1]),
              f"#{rank}", font=font, fill=BLACK)


def draw_movement(draw, x: int, y: int, movement: str, size: int) -> int:
    """Draw ▲3 / ▼2 / – / NEW at (x, y) top-left. Returns width drawn.
    Triangles are drawn as polygons — the condensed fonts have no arrow glyphs."""
    font = _font("fg_demi", size)
    m = str(movement)
    if m in ("NEW", "", "nan"):
        draw.text((x, y), "NEW", font=font, fill=GOLD)
        return text_w(draw, "NEW", font)
    if m[0] in "↑↓":
        up = m[0] == "↑"
        t = int(size * 0.55)
        top = y + int(size * 0.3)
        pts = ([(x, top + t), (x + t, top + t), (x + t // 2, top)] if up
               else [(x, top), (x + t, top), (x + t // 2, top + t)])
        draw.polygon(pts, fill=UP if up else DOWN)
        draw.text((x + t + 4, y), m[1:], font=font, fill=UP if up else DOWN)
        return t + 4 + text_w(draw, m[1:], font)
    draw.text((x, y), "–", font=font, fill=GREY)
    return text_w(draw, "–", font)


# ─────────────────────────────────────────────────────────────────
# LAYOUT (Dec 2026: tiers; "Whose numbers look like an MVP's?")
# ─────────────────────────────────────────────────────────────────
#   y=0–220     header band (background: STINGER MVP WATCH)
#   y=222       week badge, then the tagline
#   y=318       FRONT RUNNERS label; y=342–806 five hero cards (ranks 1–5, 216 px columns)
#   y=786       IN THE CONVERSATION label; y=818–1154 compact rows, 2 columns × 3 (ranks 6–10, then an
#               On the Bubble teaser naming ranks 11–15)
#   y=1182–1336 footer: stats through, model line ("Not a prediction")
TAGLINE      = "WHOSE NUMBERS LOOK LIKE AN MVP'S?"
FOOTER_MODEL = ("Model: nflverse stats projected to a 17-game pace, compared with past MVP vote-getters. "
                "Not a prediction.")
FR_LABEL_Y   = 318
CARD_TOP     = 342
CARD_COL_W   = IMG_W // 5
CARD_CX      = [CARD_COL_W // 2 + i * CARD_COL_W for i in range(5)]
_HS_W        = 206
_LOGO_SZ     = 112
_BADGE_R     = 18
_NAME_H      = 40
_META_H      = 24
_CHIP_H      = 26
_CELL_H      = 54
CONV_LABEL_Y = 786

_ROW_TOP   = 818
_ROW_H     = 112
_ROW_PAD   = 16
_ROW_GAP   = 16
_ROW_W     = (IMG_W - 2 * _ROW_PAD - _ROW_GAP) // 2
_ROW_LEFTS = [_ROW_PAD, _ROW_PAD + _ROW_W + _ROW_GAP]
_ROW_HS_W  = 128
FOOTER_Y   = 1182


def draw_tag(canvas: Image.Image, x: int, y: int, text: str, size: int = 16, center: bool = False) -> int:
    """A small black-on-gold pill ("DARK HORSE"); returns its width. x is the left edge, or the centre."""
    draw = ImageDraw.Draw(canvas)
    font = _font("agency_bold", size)
    w, h = text_w(draw, text, font) + 16, size + 10
    x0 = x - w // 2 if center else x
    overlay_rect(canvas, (x0, y, x0 + w, y + h), radius=h // 2, fill_rgba=(*GOLD, 250),
                 outline_rgba=(*BLACK, 255), outline_w=2)
    draw = ImageDraw.Draw(canvas)
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((x0 + (w - (bb[2] - bb[0])) // 2 - bb[0], y + (h - (bb[3] - bb[1])) // 2 - bb[1]), text,
              font=font, fill=BLACK)
    return w


def draw_section_label(canvas: Image.Image, y: int, text: str):
    """Gold section label centred between two thin rules."""
    draw = ImageDraw.Draw(canvas)
    font = _font("agency_bold", 26)
    tw = text_w(draw, text, font)
    draw.line([(40, y + 16), (IMG_W // 2 - tw // 2 - 18, y + 16)], fill=(*GOLD, 255), width=2)
    draw.line([(IMG_W // 2 + tw // 2 + 18, y + 16), (IMG_W - 40, y + 16)], fill=(*GOLD, 255), width=2)
    draw_text_centered(draw, IMG_W // 2, y, text, font, GOLD, stroke_w=2)


def draw_tagline(canvas: Image.Image):
    draw = ImageDraw.Draw(canvas)
    draw_text_centered(draw, IMG_W // 2, CONTENT_TOP + 52, TAGLINE, _font("agency_bold", 30), WHITE, stroke_w=2)


def is_dark_horse(player: pd.Series) -> bool:
    return str(player.get("dark_horse", "")).strip().lower() in ("true", "1")


def draw_card(canvas: Image.Image, player: pd.Series, pool_df: pd.DataFrame,
              chip_row: Optional[dict], rank: int, col: int):
    """A Front Runner's hero card in column col (0-4): logo, headshot, small rank badge, name, meta + movement,
    his first chip, two stat cells, and a DARK HORSE tag if he is one."""
    cx = CARD_CX[col]
    left, right = cx - CARD_COL_W // 2 + 4, cx + CARD_COL_W // 2 - 4
    width = right - left

    headshot = load_headshot(str(player.get("player_key", "")), _HS_W) or load_headshot_placeholder(_HS_W)
    hs_y = CARD_TOP + 56
    hs_bot = hs_y + headshot.height
    logo = load_logo(str(player.get("team", "")), _LOGO_SZ)
    _paste(canvas, logo, (cx - logo.width // 2, CARD_TOP))
    _paste(canvas, headshot, (cx - headshot.width // 2, hs_y))
    draw_rank_badge(canvas, left + _BADGE_R + 4, hs_bot - _BADGE_R, _BADGE_R, rank, 20)

    name_y = hs_bot + 4
    overlay_rect(canvas, (left, name_y, right, name_y + _NAME_H), radius=6, fill_rgba=(0, 0, 0, 235))
    draw = ImageDraw.Draw(canvas)
    name = str(player.get("player_name", "")).upper()
    for size in range(24, 15, -1):
        name_font = _font("agency_bold", size)
        if text_w(draw, name, name_font) <= width - 10:
            break
    name = fit_text(draw, name, name_font, width - 10)
    draw_text_centered(draw, cx, name_y + (_NAME_H - size) // 2 - 2, name, name_font, WHITE, stroke_w=0)

    y = name_y + _NAME_H + 4
    meta_font = _font("fg_demi", 18)
    meta = f"{player.get('team', '')} · {player.get('position', '')}  "
    mw = text_w(draw, meta, meta_font)
    probe = Image.new("RGBA", (10, 10))
    move_w = draw_movement(ImageDraw.Draw(probe), 0, 0, player.get("movement", ""), 18)
    mx = cx - (mw + move_w) // 2
    draw.text((mx, y), meta, font=meta_font, fill=WHITE, stroke_width=1, stroke_fill=BLACK)
    draw_movement(draw, mx + mw, y, player.get("movement", ""), 18)
    y += _META_H + 4

    chip_str = chip_row.get("Chip") if chip_row else None
    if isinstance(chip_str, str) and chip_str.strip():
        chip = chip_str.split("|")[0].strip()
        for size in range(17, 10, -1):
            chip_font = _font("fg_med_cond", size)
            if text_w(draw, chip, chip_font) + 20 <= width - 8:
                break
        cw = text_w(draw, chip, chip_font) + 20
        overlay_rect(canvas, (cx - cw // 2, y, cx + cw // 2, y + _CHIP_H), radius=13, fill_rgba=(*GOLD, 235))
        draw = ImageDraw.Draw(canvas)
        bb = draw.textbbox((0, 0), chip, font=chip_font)
        draw.text((cx - (bb[2] - bb[0]) // 2 - bb[0], y + (_CHIP_H - (bb[3] - bb[1])) // 2 - bb[1]), chip,
                  font=chip_font, fill=BLACK)
    y += _CHIP_H + 6

    top_stats = select_top_stats(player, pool_df, stat_cols_for(player), n=2, lower_is_better=LOWER_IS_BETTER)
    lbl_font, val_font = _font("fg_med_cond", 14), _font("fg_demi", 24)
    for i, col_name in enumerate(top_stats):
        cy_top = y + i * _CELL_H
        overlay_rect(canvas, (left, cy_top + 2, right, cy_top + _CELL_H - 2), radius=6, fill_rgba=(15, 15, 15, 200))
        draw = ImageDraw.Draw(canvas)
        draw_text_centered(draw, cx, cy_top + 6, STAT_LABELS.get(col_name, col_name), lbl_font, GOLD, stroke_w=1)
        draw_text_centered(draw, cx, cy_top + 22, format_stat(col_name, player.get(col_name)), val_font, WHITE)
    if is_dark_horse(player):
        draw_tag(canvas, cx, hs_y + 4, "DARK HORSE", 15, center=True)


def draw_compact_row(canvas: Image.Image, player: pd.Series, pool_df: pd.DataFrame,
                     rank: int, row_top: int, row_left: int):
    row_right, row_bot = row_left + _ROW_W, row_top + _ROW_H
    row_cy = (row_top + row_bot) // 2
    overlay_rect(canvas, (row_left + 4, row_top + 4, row_right - 4, row_bot - 4),
                 radius=14, fill_rgba=(10, 10, 10, 192))

    headshot = load_headshot(str(player.get("player_key", "")), _ROW_HS_W) or load_headshot_placeholder(_ROW_HS_W)
    hs_x, hs_y = row_left + 14, row_cy - headshot.height // 2
    _paste(canvas, headshot, (hs_x, hs_y))
    logo = load_logo(str(player.get("team", "")), 36)
    _paste(canvas, logo, (hs_x + headshot.width - logo.width + 6, hs_y - 4))
    draw_rank_badge(canvas, hs_x + 12, hs_y + headshot.height - 12, 16, rank, 18)

    draw = ImageDraw.Draw(canvas)
    text_x = hs_x + headshot.width + 14
    max_w = row_right - text_x - 14
    tag_w = 0
    if is_dark_horse(player):
        tag_w = draw_tag(canvas, row_right - 14 - text_w(draw, "DARK HORSE", _font("agency_bold", 15)) - 16,
                         row_top + 14, "DARK HORSE", 15) + 8
        draw = ImageDraw.Draw(canvas)

    name = str(player.get("player_name", "")).upper()
    for size in range(26, 17, -1):               # shrink before truncating (a DARK HORSE tag takes room)
        name_font = _font("agency_bold", size)
        if text_w(draw, name, name_font) <= max_w - tag_w:
            break
    name = fit_text(draw, name, name_font, max_w - tag_w)
    draw.text((text_x, row_top + 12), name, font=name_font, fill=WHITE, stroke_width=1, stroke_fill=BLACK)

    meta_font = _font("fg_med_cond", 17)
    meta = f"{player.get('team', '')} · {player.get('position', '')}   "
    draw.text((text_x, row_top + 50), meta, font=meta_font, fill=GREY)
    draw_movement(draw, text_x + text_w(draw, meta, meta_font), row_top + 48, player.get("movement", ""), 17)

    lbl_font, val_font = _font("fg_med_cond", 15), _font("fg_demi", 20)
    sx, sy = text_x, row_top + 76
    top_stats = select_top_stats(player, pool_df, stat_cols_for(player), n=2, lower_is_better=LOWER_IS_BETTER)
    for i, col in enumerate(top_stats):
        lbl, val = STAT_LABELS.get(col, col) + ":", format_stat(col, player.get(col))
        draw.text((sx, sy + 2), lbl, font=lbl_font, fill=GOLD)
        sx += text_w(draw, lbl, lbl_font) + 4
        draw.text((sx, sy - 1), val, font=val_font, fill=WHITE, stroke_width=1, stroke_fill=BLACK)
        sx += text_w(draw, val, val_font) + 10
        if i < len(top_stats) - 1:
            draw.text((sx, sy - 1), "·", font=val_font, fill=GOLD)
            sx += text_w(draw, "·", val_font) + 10


def draw_bubble_teaser(canvas: Image.Image, bubble: pd.DataFrame, row_top: int, row_left: int):
    """The sixth row slot: who's On the Bubble (ranks 11-15), pointing to the next slide."""
    row_right, row_bot = row_left + _ROW_W, row_top + _ROW_H
    overlay_rect(canvas, (row_left + 4, row_top + 4, row_right - 4, row_bot - 4),
                 radius=14, fill_rgba=(10, 10, 10, 150), outline_rgba=(*GOLD, 200), outline_w=2)
    draw = ImageDraw.Draw(canvas)
    cx = (row_left + row_right) // 2
    draw_text_centered(draw, cx, row_top + 14, "ON THE BUBBLE · NEXT SLIDE", _font("agency_bold", 24), GOLD, stroke_w=1)
    names = ", ".join(str(n).split()[-1] for n in bubble.sort_values("rank")["player_name"])
    f = _font("fg_med_cond", 19)
    for line_i, line in enumerate(wrap_text(draw, names, f, _ROW_W - 40, 2)):
        draw_text_centered(draw, cx, row_top + 50 + line_i * 24, line, f, WHITE, stroke_w=1)


def draw_week_badge(canvas: Image.Image, season: int, week: int):
    font = _font("agency_bold", 30)
    label = f"{season} · WEEK {week}"
    draw = ImageDraw.Draw(canvas)
    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    bw, bh = tw + 40, 40
    bx, by = IMG_W // 2 - bw // 2, CONTENT_TOP + 2
    overlay_rect(canvas, (bx, by, bx + bw, by + bh), radius=10, fill_rgba=(*GOLD, 245),
                 outline_rgba=(*BLACK, 255), outline_w=2)
    draw = ImageDraw.Draw(canvas)
    draw.text((bx + (bw - tw) // 2 - bb[0], by + (bh - th) // 2 - bb[1]), label, font=font, fill=BLACK)


def draw_footer(canvas: Image.Image, week: int):
    draw = ImageDraw.Draw(canvas)
    overlay_rect(canvas, (16, FOOTER_Y, IMG_W - 16, IMG_H - 14), radius=14, fill_rgba=(10, 10, 10, 200))
    draw = ImageDraw.Draw(canvas)
    draw_text_centered(draw, IMG_W // 2, FOOTER_Y + 18, f"STATS THROUGH WEEK {week}", _font("agency_bold", 30), GOLD, stroke_w=1)
    f = _font("fg_med_cond", 19)
    for i, line in enumerate(wrap_text(draw, FOOTER_MODEL, f, IMG_W - 120, 2)):
        draw_text_centered(draw, IMG_W // 2, FOOTER_Y + 66 + i * 25, line, f, GREY, stroke_w=0)


def placeholder_background() -> Image.Image:
    """Plain dark board with a header band — used until MVP Awards NFL.png is provided."""
    bg = Image.new("RGBA", (IMG_W, IMG_H), (12, 14, 20, 255))
    d = ImageDraw.Draw(bg)
    for y in range(IMG_H):                      # subtle vertical gradient
        c = int(12 + 14 * y / IMG_H)
        d.line([(0, y), (IMG_W, y)], fill=(c, c + 2, c + 10, 255))
    draw_text_centered(d, IMG_W // 2, 40, "STINGER", _font("agency_bold", 40), GOLD, stroke_w=0)
    draw_text_centered(d, IMG_W // 2, 92, "NFL MVP WATCH", _font("agency_bold", 78), WHITE, stroke_w=0)
    d.line([(60, 205), (IMG_W - 60, 205)], fill=(*GOLD, 255), width=3)
    return bg


def load_background() -> Image.Image:
    if BOARD_BACKGROUND.exists():
        bg = Image.open(BOARD_BACKGROUND).convert("RGBA")
        return bg if bg.size == (IMG_W, IMG_H) else bg.resize((IMG_W, IMG_H), Image.LANCZOS)
    print(f"  [WARN] {BOARD_BACKGROUND.name} not found — using placeholder background")
    return placeholder_background()


# ─────────────────────────────────────────────────────────────────
# MAIN RENDER
# ─────────────────────────────────────────────────────────────────
def _tiers(df: pd.DataFrame) -> pd.Series:
    """The tier column, or tiers from rank for an older board CSV without one."""
    from src.tiers import assign_tiers
    if "tier" in df.columns and df["tier"].notna().any():
        return df["tier"].fillna("")
    return assign_tiers(df)


def render_board(board: pd.DataFrame, chip_df: pd.DataFrame, gfx_dir: Path,
                 season: int, week: int) -> Optional[Path]:
    """The main board by tier: Front Runners as hero cards, In the Conversation as compact rows, an On the Bubble
    teaser. board: the deep board (BOARD_DEPTH rows; at least the top 10)."""
    df = board.sort_values("rank").reset_index(drop=True)
    if df.empty:
        print("  No board data — skipping graphic")
        return None
    df["tier"] = _tiers(df)
    fr, conv, bub = (df[df["tier"] == t] for t in ("front_runner", "conversation", "bubble"))
    pool = df.head(10)

    canvas = load_background()
    chip_map: Dict[str, dict] = {}
    if chip_df is not None and not chip_df.empty:
        chip_map = chip_df.set_index("player_key").to_dict(orient="index")

    shown = pd.concat([fr, conv, bub])
    missing = [k for k in shown["player_key"] if not (HEADSHOTS_DIR / f"{k}.png").exists()]
    if missing:
        print(f"  [WARN] {len(missing)} headshot(s) not in {HEADSHOTS_DIR}: {', '.join(missing)}")

    draw_week_badge(canvas, season, week)
    draw_tagline(canvas)
    draw_section_label(canvas, FR_LABEL_Y, "FRONT RUNNERS")
    for col, (_, p) in enumerate(fr.head(5).iterrows()):
        draw_card(canvas, p, pool, chip_map.get(p["player_key"]), int(p["rank"]), col)

    draw_section_label(canvas, CONV_LABEL_Y, "IN THE CONVERSATION")
    slots = [(_ROW_LEFTS[0], _ROW_TOP + i * _ROW_H) for i in range(3)] + \
            [(_ROW_LEFTS[1], _ROW_TOP + i * _ROW_H) for i in range(3)]
    for (left, top), (_, p) in zip(slots, conv.head(5).iterrows()):
        draw_compact_row(canvas, p, pool, int(p["rank"]), top, left)
    if not bub.empty:
        draw_bubble_teaser(canvas, bub, slots[-1][1], slots[-1][0])
    draw_footer(canvas, week)

    final = Image.new("RGB", (IMG_W, IMG_H), BLACK)
    final.paste(canvas, mask=canvas.split()[3])
    gfx_dir.mkdir(parents=True, exist_ok=True)
    out = gfx_dir / f"mvp_board_{season}_wk{week:02d}.png"
    final.save(out, "PNG")
    final.save(gfx_dir / "mvp_board_latest.png", "PNG")
    print(f"Graphic -> {out}")
    return out


# ─────────────────────────────────────────────────────────────────
# "ON THE BUBBLE" SLIDE — ranks BUBBLE_RANKS, ported from make_bubble_bg.py
# ─────────────────────────────────────────────────────────────────
def circle_headshot(img: Image.Image, d: int) -> Image.Image:
    """Circular crop of the upper-centre square (the face on an ESPN 600×436), d×d."""
    w, h = img.size
    side = int(h * 0.92)
    x0 = (w - side) // 2
    img = img.crop((x0, 0, x0 + side, side)).resize((d, d), Image.LANCZOS)
    m = Image.new("L", (d, d), 0)
    ImageDraw.Draw(m).ellipse((0, 0, d - 1, d - 1), fill=255)
    out = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    out.paste(img, (0, 0), Image.composite(img.getchannel("A"), m, m))
    return out


def _bubble_headshot(player_key: str, d: int) -> Image.Image:
    try:
        img = Image.open(HEADSHOTS_DIR / f"{player_key}.png").convert("RGBA")
    except Exception:
        img = load_headshot_placeholder(600)
    return circle_headshot(img, d)


def draw_bubble_label(canvas: Image.Image, slot: dict, player: pd.Series, why: Optional[str]):
    """Name / TEAM · POS + movement / gold Why (up to 2 wrapped lines), centred in the
    slot's label_box. The plate is sized for two Why lines; fewer lines shift the block down."""
    draw = ImageDraw.Draw(canvas)
    lb = slot["label_box"]
    cx, max_w = (lb[0] + lb[2]) // 2, lb[2] - lb[0] - 16
    wf, why_lh = _font("fg_med_cond", 20), 21
    why_lines = wrap_text(draw, why.strip(), wf, max_w, max_lines=2) if isinstance(why, str) and why.strip() else []
    top = lb[1] + (2 - len(why_lines)) * why_lh // 2

    nf = _font("agency_bold", 30 if slot["d"] > 240 else 26)
    name = fit_text(draw, str(player.get("player_name", "")).upper(), nf, max_w)
    draw.text((cx - text_w(draw, name, nf) // 2, top + 6), name, font=nf, fill=WHITE,
              stroke_width=1, stroke_fill=BLACK)

    mf = _font("fg_demi_cond", 22)
    meta = f"{player.get('team', '')} · {player.get('position', '')}  "
    probe = Image.new("RGBA", (10, 10))
    move_w = draw_movement(ImageDraw.Draw(probe), 0, 0, player.get("movement", ""), 22)
    x = cx - (text_w(draw, meta, mf) + move_w) // 2
    draw.text((x, top + 44), meta, font=mf, fill=GREY)
    draw_movement(draw, x + text_w(draw, meta, mf), top + 44, player.get("movement", ""), 22)

    for i, wt in enumerate(why_lines):
        draw.text((cx - text_w(draw, wt, wf) // 2, top + 66 + i * why_lh), wt, font=wf, fill=GOLD)


def render_bubble_graphic(board: pd.DataFrame, chip_df: pd.DataFrame, gfx_dir: Path,
                          season: int, week: int) -> Optional[Path]:
    """Ranks BUBBLE_RANKS from the deep board → bubble_board_{season}_wk{NN}.png.
    Geometry comes from assets/bubble_slots.json; the overlay (gold rings, gloss)
    is composited over the headshots. Bubbles with no player stay empty."""
    lo, hi = BUBBLE_RANKS
    df = board[board["rank"].between(lo, hi)]
    if df.empty:
        print(f"  No players ranked {lo}–{hi} — skipping bubble graphic")
        return None
    if not BUBBLE_BACKGROUND.exists() or not BUBBLE_SLOTS.exists():
        print(f"  [WARN] {BUBBLE_BACKGROUND.name} or {BUBBLE_SLOTS.name} not found — skipping bubble graphic")
        return None

    layout = json.loads(BUBBLE_SLOTS.read_text(encoding="utf-8"))
    canvas = Image.open(BUBBLE_BACKGROUND).convert("RGBA")
    players = {int(p["rank"]): p for _, p in df.iterrows()}
    slots = [s for s in layout["slots"] if s["rank"] in players]
    whys: Dict[str, str] = {}
    if chip_df is not None and not chip_df.empty and "Why" in chip_df.columns:
        whys = dict(zip(chip_df["player_key"], chip_df["Why"]))

    missing = [k for k in (str(players[s["rank"]]["player_key"]) for s in slots)
               if not (HEADSHOTS_DIR / f"{k}.png").exists()]
    if missing:
        print(f"  [WARN] {len(missing)} bubble headshot(s) not in {HEADSHOTS_DIR}: {', '.join(missing)}")

    # 1. Headshots into the wells, then rings + gloss over them
    for s in slots:
        r = s["d"] // 2
        canvas.alpha_composite(_bubble_headshot(str(players[s["rank"]]["player_key"]), s["d"] - 8),
                               (s["cx"] - r + 4, s["cy"] - r + 4))
    if BUBBLE_OVERLAY.exists():
        canvas = Image.alpha_composite(canvas, Image.open(BUBBLE_OVERLAY).convert("RGBA"))
    else:
        print(f"  [WARN] {BUBBLE_OVERLAY.name} not found — bubbles drawn without rings")

    # 2. Logo badge (~1:30 on the ring), rank badge (~7:30), label
    for s in slots:
        p = players[s["rank"]]
        draw = ImageDraw.Draw(canvas)
        bx, by = s["logo_badge"]
        br = max(30, s["d"] // 7)
        draw.ellipse((bx - br, by - br, bx + br, by + br), fill=(15, 25, 15), outline=GOLD, width=3)
        logo = load_logo(str(p.get("team", "")), int(br * 1.5))
        canvas.alpha_composite(logo, (bx - logo.width // 2, by - logo.height // 2))

        rx, ry = s["rank_badge"]
        rr = max(26, s["d"] // 9)
        draw_rank_badge(canvas, rx, ry, rr, s["rank"], int(rr * 0.95), outline_w=3)
        draw_bubble_label(canvas, s, p, whys.get(p["player_key"]))

    # 3. Footer
    draw = ImageDraw.Draw(canvas)
    fx, fy = layout["footer"]["cx"], layout["footer"]["cy"]
    f1, f2 = _font("agency_bold", 24), _font("fg_med_cond", 16)
    t1, t2 = f"STATS THROUGH WEEK {week}", "Close to the vote-getter profile, not there yet"
    t3 = "Not a prediction · Movement = rank change in our top 30"
    draw.text((fx - text_w(draw, t1, f1) // 2, fy - 20), t1, font=f1, fill=GOLD,
              stroke_width=1, stroke_fill=BLACK)
    draw.text((fx - text_w(draw, t2, f2) // 2, fy + 10), t2, font=f2, fill=GREY)
    draw.text((fx - text_w(draw, t3, f2) // 2, fy + 28), t3, font=f2, fill=GREY)

    gfx_dir.mkdir(parents=True, exist_ok=True)
    out = gfx_dir / f"bubble_board_{season}_wk{week:02d}.png"
    final = canvas.convert("RGB")
    final.save(out, "PNG")
    final.save(gfx_dir / "bubble_board_latest.png", "PNG")
    print(f"Bubble graphic -> {out}")
    return out


if __name__ == "__main__":
    deep = pd.read_csv(CURRENT_PRED_DIR / "board_mvp_latest.csv")
    chip_path = CURRENT_PRED_DIR / "chip_data" / "chip_data_latest.csv"
    chips = pd.read_csv(chip_path) if chip_path.exists() else pd.DataFrame()
    season, week = int(deep["season"].iloc[0]), int(deep["through_week"].iloc[0])
    render_board(deep, chips, CURRENT_PRED_DIR / "graphics", season, week)
    render_bubble_graphic(deep, chips, CURRENT_PRED_DIR / "graphics", season, week)
