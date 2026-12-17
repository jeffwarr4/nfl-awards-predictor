"""
Weekly NFL MVP reel: one story from the board as a silent 1080×1920 MP4 (20 s + a 1 s hold) and a narration
script Jeff voices over in Instagram. Posted first, the afternoon the board completes; the static board
posts the next day (order reversed 2026-11-24).

Reworked Nov 2026 for retention: four scenes (hook, proof, context, ask). Frame 0 already shows the hook, the
player and his rank (no fade-in), and the reel ends on a comment question instead of a spoken URL.

    python -m src.publish.render_reel                       # predictions/{CURRENT_YEAR}/
    python -m src.publish.render_reel --outdir <replay dir> # a replay folder
    python -m src.publish.render_reel --frames-only         # one PNG per scene (+ safe-zone guides), no video
    python -m src.publish.render_reel --no-script           # skip the API call (no narration; fallback question)

Reads board_mvp_latest.csv and .prev_board_mvp.csv (movement baseline) from the folder, picks the story
(reel_story.pick_story), writes the script (reel_script, REEL_MODEL), renders frames with Pillow and pipes
them to ffmpeg (imageio-ffmpeg's bundled binary): H.264, 30 fps, yuv420p, +faststart, no audio.

Outputs ({outdir}/reel/):
  reel_latest.mp4    not committed (.gitignore); the workflow uploads it to the "reel-latest" release
                     as nfl_reel_{season}_wk{NN}.mp4 (reel_meta.json: release_asset)
  reel_script.txt    scene-by-scene script, readable on a phone
  reel_meta.json     story, player, ranks, question, caption, hashtags, week
  frames/            --frames-only: frame 0, the last frame of each scene, and *_guides.png with the platform
                     UI zones shaded

Layout keeps everything important inside x 120–960, y 250–1520 (config REEL_SAFE_*).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import (
    BOARD_BACKGROUND, CURRENT_PRED_DIR, DATA_PROC, FAN_ACCOUNTS, MVP_VOTES_CSV, MVP_WINNERS_CSV,
    NOTABLE_FROM_HISTORY_TOP, NOTABLE_PLAYERS, REEL_FPS, REEL_HOLD_S, REEL_MODEL, REEL_SAFE_BOTTOM,
    REEL_SAFE_LEFT, REEL_SAFE_RIGHT, REEL_SAFE_TOP, REEL_SCENES, REEL_SIZE, TOP_N, VERIFIED_FACTS,
)
from src.publish.generate_chips import _record
from src.publish.reel_script import fallback_question, finish, fold, generate_reel_script, meaningful
from src.publish.reel_story import (
    Story, case_stats, comparison_row, load_history, load_prev_ranks, pair_stats, rank_history, rotate,
    season_lows, story_menu,
)
from src.publish.render_graphics import (
    BLACK, DOWN, GOLD, GREY, HEADSHOTS_DIR, UP, WHITE, _font, circle_headshot, draw_movement, fit_text,
    load_headshot, load_headshot_placeholder, load_logo, placeholder_background, select_top_stats, text_w,
    wrap_text,
)
from src.publish.stats import RATE_COLS, REEL_LABELS, format_stat, per_game, stat_cols_for

W, H = REEL_SIZE
CX = W // 2
SIDE = max(REEL_SAFE_LEFT, REEL_SAFE_RIGHT)       # symmetric margins keep things centred
X0, X1 = SIDE, W - SIDE                           # 120 … 960
Y0, Y1 = REEL_SAFE_TOP, H - REEL_SAFE_BOTTOM      # 250 … 1520
MAX_W = X1 - X0
XFADE = 0.15                                      # crossfade between scenes, seconds (none into the first)
DURATION = REEL_SCENES[-1][2] + REEL_HOLD_S

F = lru_cache(maxsize=None)(_font)


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def prog(t: float, start: float, dur: float) -> float:
    return ease((t - start) / dur) if dur > 0 else float(t >= start)


def with_alpha(img: Image.Image, a: float) -> Image.Image:
    if a >= 1:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * max(0.0, a))))
    return out


def put(canvas: Image.Image, img: Image.Image, xy, a: float = 1.0):
    if a <= 0:
        return
    x, y = int(xy[0]), int(xy[1])
    canvas.alpha_composite(with_alpha(img, a), (x, y)) if 0 <= x and 0 <= y and \
        x + img.width <= canvas.width and y + img.height <= canvas.height else \
        _put_clipped(canvas, with_alpha(img, a), x, y)


def _put_clipped(canvas, img, x, y):
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    layer.paste(img, (x, y))
    canvas.alpha_composite(layer)


@lru_cache(maxsize=None)
def text_img(text: str, font_key: str, size: int, fill=WHITE, stroke: int = 0, stroke_fill=BLACK) -> Image.Image:
    """Tightly cropped RGBA image of one line of text (cached)."""
    font = F(font_key, size)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    l, t, r, b = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
    img = Image.new("RGBA", (max(1, r - l), max(1, b - t)), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((-l, -t), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return img


def put_text_c(canvas, cx, y, text, font_key, size, fill=WHITE, stroke=0, a=1.0, scale=1.0):
    img = text_img(text, font_key, size, fill, stroke)
    if scale != 1.0:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    put(canvas, img, (cx - img.width // 2, y - img.height // 2), a)
    return img.height


def fit_size(text: str, font_key: str, start: int, max_w: int, min_size: int = 20) -> int:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    size = start
    while size > min_size and text_w(probe, text, F(font_key, size)) > max_w:
        size -= 2
    return size


def wrap_fit(text: str, font_key: str, start: int, max_w: int, max_lines: int, min_size: int = 40):
    """Largest size (from start down) at which text wraps into max_lines lines without ellipsis."""
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    size = start
    while True:
        lines = wrap_text(probe, text, F(font_key, size), max_w, max_lines)
        if (" ".join(lines) == " ".join(text.split()) and all(text_w(probe, l, F(font_key, size)) <= max_w for l in lines)) \
                or size <= min_size:
            return size, lines
        size -= 4


def panel(size, radius, fill, outline=None, width=0) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=fill,
                                          outline=outline, width=width)
    return img


@lru_cache(maxsize=None)
def headshot(player_key: str, width: int) -> Image.Image:
    return load_headshot(player_key, width) or load_headshot_placeholder(width)


@lru_cache(maxsize=None)
def headshot_circle(player_key: str, d: int) -> Image.Image:
    try:
        img = Image.open(HEADSHOTS_DIR / f"{player_key}.png").convert("RGBA")
    except Exception:
        img = load_headshot_placeholder(600)
    ring = Image.new("RGBA", (d + 8, d + 8), (0, 0, 0, 0))
    ImageDraw.Draw(ring).ellipse((0, 0, d + 7, d + 7), fill=(20, 20, 20, 255), outline=(*GOLD, 255), width=4)
    ring.alpha_composite(circle_headshot(img, d), (4, 4))
    return ring


@lru_cache(maxsize=None)
def logo(team: str, size: int) -> Image.Image:
    return load_logo(team, size)


def arrow(up: bool, size: int, color) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pts = [(0, size), (size, size), (size // 2, 0)] if up else [(0, 0), (size, 0), (size // 2, size)]
    ImageDraw.Draw(img).polygon(pts, fill=(*color, 255))
    return img


ARROW_WORD = "→"     # in hook text; the reel fonts have no arrow glyph, so it's drawn


def _arrow_right(size: int, color=GOLD) -> Image.Image:
    """A right arrow sized to a line of text at font size `size` (shaft + head), with a black outline."""
    w, h = int(size * 0.72), int(size * 0.5)
    img = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    sh = max(6, h // 4)
    pts = [(4, 4 + h // 2 - sh // 2), (4 + int(w * 0.55), 4 + h // 2 - sh // 2), (4 + int(w * 0.55), 4),
           (4 + w, 4 + h // 2), (4 + int(w * 0.55), 4 + h), (4 + int(w * 0.55), 4 + h // 2 + sh // 2),
           (4, 4 + h // 2 + sh // 2)]
    d.polygon(pts, fill=(*color, 255), outline=(*BLACK, 255), width=4)
    return img


def _word_w(word: str, size: int) -> int:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    return _arrow_right(size).width if word == ARROW_WORD else text_w(probe, word, F("agency_bold", size))


def hook_layout(text: str, max_w: int, max_lines: int, start: int, min_size: int):
    """Largest size (from start down) at which the hook wraps into max_lines lines; "→" counts as a word."""
    words = text.split()
    size = start
    while True:
        space = _word_w(" ", size) or size // 4
        lines, cur, cur_w = [], [], 0
        for w in words:
            ww = _word_w(w, size)
            if cur and cur_w + space + ww > max_w:
                lines.append(" ".join(cur))
                cur, cur_w = [w], ww
            else:
                cur_w = cur_w + (space if cur else 0) + ww
                cur.append(w)
        lines.append(" ".join(cur))
        if (len(lines) <= max_lines and all(_word_w(w, size) <= max_w for w in words)) or size <= min_size:
            return size, lines[:max_lines]
        size -= 4


def hook_line_img(line: str, size: int) -> Image.Image:
    """One line of hook text: white with a black stroke, numbers ("No. 30") in gold, "→" drawn."""
    parts = []
    for w in line.split():
        if w == ARROW_WORD:
            parts.append(_arrow_right(size))
        else:
            gold = any(ch.isdigit() for ch in w)
            parts.append(text_img(w, "agency_bold", size, GOLD if gold else WHITE, 5))
    space = max(12, size // 4)
    h = max(i.height for i in parts)
    img = Image.new("RGBA", (sum(i.width for i in parts) + space * (len(parts) - 1), h), (0, 0, 0, 0))
    x = 0
    for i in parts:
        img.alpha_composite(i, (x, h - i.height if i.height > size * 0.6 else (h - i.height) // 2))
        x += i.width + space
    return img


# ─────────────────────────────────────────────────────────────────
def value_img(value: str, size: int, max_w: int) -> Image.Image:
    """A card value: plain ("28.2") or then → now ("1-4 → 9-6"), the "now" in white, the "then" in grey,
    shrunk to fit max_w."""
    while True:
        if ARROW_WORD not in value:
            img = text_img(value, "agency_bold", size, WHITE)
        else:
            then, now = (x.strip() for x in value.split(ARROW_WORD, 1))
            parts = [text_img(then, "agency_bold", int(size * 0.8), GREY), _arrow_right(int(size * 0.8)),
                     text_img(now, "agency_bold", size, WHITE)]
            gap = max(10, size // 6)
            h = max(i.height for i in parts)
            img = Image.new("RGBA", (sum(i.width for i in parts) + gap * 2, h), (0, 0, 0, 0))
            x = 0
            for i in parts:
                img.alpha_composite(i, (x, h - i.height if i is not parts[1] else (h - i.height) // 2))
                x += i.width + gap
        if img.width <= max_w or size <= 48:
            return img
        size -= 6


# Static layers: turf background and the STINGER / MVP WATCH banner
# ─────────────────────────────────────────────────────────────────
def _source_board() -> Image.Image:
    if BOARD_BACKGROUND.exists():
        return Image.open(BOARD_BACKGROUND).convert("RGB").resize((1080, 1350), Image.LANCZOS)
    return placeholder_background().convert("RGB")


@lru_cache(maxsize=1)
def background() -> Image.Image:
    """The board's turf (below its header band) scaled to 1080×1920, darkened, with darker top/bottom
    bands where the platform UI sits."""
    turf = _source_board().crop((0, 245, 1080, 1350))
    scale = H / turf.height
    turf = turf.resize((round(turf.width * scale), H), Image.LANCZOS)
    left = (turf.width - W) // 2
    turf = turf.crop((left, 0, left + W, H))
    arr = np.asarray(turf).astype(np.float32) * 0.62
    y = np.arange(H, dtype=np.float32)[:, None]
    shade = 1 - 0.45 * np.clip((Y0 - y) / Y0, 0, 1) - 0.45 * np.clip((y - Y1) / (H - Y1), 0, 1)
    arr = (arr * shade[..., None]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGBA")


@lru_cache(maxsize=None)
def banner(width: int) -> Image.Image:
    """The board graphic's header (bees, STINGER, MVP WATCH) with the green turf keyed out."""
    hdr = np.asarray(_source_board().crop((0, 0, 1080, 225))).astype(np.int16)
    r, g, b = hdr[..., 0], hdr[..., 1], hdr[..., 2]
    green = (g - np.maximum(r, b)).clip(0, None)              # turf ≈ 40–70, yellow/black ≈ 0
    alpha = (255 - (green - 12) * 12).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(np.dstack([hdr.astype(np.uint8), alpha]), "RGBA")
    return img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)


TIER_PILLS = {"front_runner": "FRONT RUNNER", "conversation": "IN THE CONVERSATION", "bubble": "ON THE BUBBLE"}


def tier_label(story: Story, custom: bool = True) -> str:
    """The pill on frame 0: the story's own "pill" if it has one (a story file, positional_outlier,
    notable_outside), DARK HORSE / WHAT IF for those stories, else the featured player's tier."""
    if custom and story.extra.get("pill"):
        return str(story.extra["pill"]).upper()
    if story.story_type == "dark_horse":
        return "DARK HORSE"
    if story.story_type == "what_if":
        return "WHAT IF"
    if story.story_type == "head_to_head":
        return ""
    t = story.player.get("tier")
    if not isinstance(t, str) or not t:
        from src.tiers import tier_of
        t = tier_of(int(story.cur_rank))
    return TIER_PILLS.get(t, "")


def _last_name(p: pd.Series) -> str:
    parts = str(p["player_name"]).split()
    return parts[-2] if len(parts) > 2 and parts[-1].rstrip(".").upper() in ("JR", "SR", "II", "III", "IV") else parts[-1]


def format_stat_value(v) -> str:
    """A per-game comparison value as shown on screen: one decimal, thousands without decimals."""
    v = float(v)
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.1f}"


# ─────────────────────────────────────────────────────────────────
# Scenes. Each draws onto a fresh copy of the background at local time t (seconds into the scene).
# ─────────────────────────────────────────────────────────────────
class Reel:
    def __init__(self, story: Story, board: pd.DataFrame, cards: List[tuple], script: Optional[dict],
                 season: int, week: int, featured_movement: bool = True):
        """cards: [(label, value)] for the Proof scene. featured_movement=False hides the featured player's
        week-over-week arrow in the top-5 list (a one-off story tells its own before/after)."""
        self.s, self.board, self.cards, self.script = story, board.sort_values("rank"), cards, script
        self.featured_movement = featured_movement
        self.season, self.week = season, week
        self.p = story.player
        self.key = str(self.p["player_key"])
        self.question = ((script or {}).get("question") or fallback_question(story, board)).strip()
        self.then_week = None                # set by make_reel when the cards are then → now
        self.rival = story.rival             # head_to_head: the other player (split-screen scenes)
        self.what_if = story.extra.get("what_if")
        self.tier_label = tier_label(story)
        if story.extra.get("pill") and text_img(self.tier_label, "agency_bold", 52, BLACK).width + 56 > MAX_W:
            self.tier_label = tier_label(story, custom=False)        # too wide for the pill: the tier instead
        self.scenes = [(name, start, end, getattr(self, f"scene_{name}")) for name, start, end in REEL_SCENES]

    def pill(self, c: Image.Image, text: str, cx: int, y: int, size: int = 52):
        """A gold tier pill (FRONT RUNNER, DARK HORSE, WHAT IF ...) centred on cx."""
        lab = text_img(text, "agency_bold", size, BLACK)
        pl = panel((lab.width + 56, lab.height + 26), (lab.height + 26) // 2, (*GOLD, 250))
        pl.alpha_composite(lab, (28, 13))
        put(c, pl, (cx - pl.width // 2, y))
        return pl.height

    def record_line(self) -> str:
        """Under the stat cards: the team's record (by stint for a traded player, as on the board)."""
        return f"{self.p['team']} · {_record(self.p)} record".upper()

    # 1. Hook: everything is on screen from frame 0 (no fade-ins). The rank flips by 0.8 s, then punches.
    def scene_hook(self, c: Image.Image, t: float):
        if self.rival is not None:
            return self.hook_pair(c, t)
        hook = self.s.hook.upper().replace("NO. ", "No. ")      # "No. 3", as on the rank badge
        size, lines = hook_layout(hook, MAX_W, 2, 124, 76)
        lh = int(size * 1.08)
        y = Y0 + 20
        for line in lines:
            img = hook_line_img(line, size)
            put(c, img, (CX - img.width // 2, y))
            y += lh
        top = max(y + 30, Y0 + 300)

        hs = headshot(self.key, 600)
        put(c, hs, (CX - hs.width // 2, top))
        lg = logo(str(self.p["team"]), 210)
        put(c, lg, (X1 - lg.width + 10, top - 10), 0.95)
        bar_y = top + hs.height
        if self.tier_label:                 # the tier, prominent on frame 0 (the cover)
            self.pill(c, self.tier_label, CX, bar_y - 96)
        name = str(self.p["player_name"]).upper()
        put(c, panel((MAX_W, 104), 14, (0, 0, 0, 230)), (X0, bar_y))
        put_text_c(c, CX, bar_y + 52, name, "agency_bold", fit_size(name, "agency_bold", 78, MAX_W - 40), WHITE)

        prev, cur = self.s.prev_rank, self.s.cur_rank
        moving = prev is not None and prev != cur
        y_rank = bar_y + 104 + 150
        if moving:
            shown = prev if t < 0.45 else round(prev + (cur - prev) * prog(t, 0.45, 0.35))
            caption = self.s.labels[0] if t < 0.8 else self.s.labels[1]
            scale = 1.0 + 0.22 * (1 - prog(t, 0.8, 0.35)) if t >= 0.8 else 1.0
        else:
            shown, scale = cur, 1.0
            caption = ("HOLDS No. 1" if prev == cur == 1 else "SAME SPOT AS LAST WEEK" if prev == cur
                       else "FIRST BOARD OF THE SEASON" if self.s.reason.startswith("no previous")
                       else "NEW TO OUR TOP 30")
        put_text_c(c, CX, y_rank - 112, caption, "fg_demi", 42, GOLD)
        put_text_c(c, CX, y_rank, f"No. {shown}", "agency_bold", 180, GOLD, 6, 1.0, scale)
        if moving and t >= 0.8:
            up = cur < prev
            n = abs(prev - cur)
            txt = text_img(f"{'UP' if up else 'DOWN'} {n} SPOT{'S' if n != 1 else ''}", "agency_bold", 60,
                           UP if up else DOWN, 3)
            ar = arrow(up, 50, UP if up else DOWN)
            x = CX - (ar.width + 16 + txt.width) // 2
            a = prog(t, 0.8, 0.15)
            put(c, ar, (x, y_rank + 118), a)
            put(c, txt, (x + ar.width + 16, y_rank + 118 + (ar.height - txt.height) // 2), a)
        mark = banner(220)
        put(c, mark, (CX - mark.width // 2, Y1 - mark.height), 0.9)

    def hook_pair(self, c: Image.Image, t: float):
        """head_to_head frame 0: the hook, both headshots and names side by side, "VS" between them, both ranks."""
        hook = self.s.hook.upper()
        size, lines = hook_layout(hook, MAX_W, 2, 110, 70)
        y = Y0 + 20
        for line in lines:
            img = hook_line_img(line, size)
            put(c, img, (CX - img.width // 2, y))
            y += int(size * 1.08)
        self.pill(c, "THE CLOSEST RACE ON OUR BOARD", CX, y + 20, 40)
        col_w = (MAX_W - 80) // 2
        top = y + 130
        for i, p in enumerate((self.p, self.rival)):
            cx = X0 + col_w // 2 + i * (col_w + 80)
            ring = headshot_circle(str(p["player_key"]), col_w - 20)
            put(c, ring, (cx - ring.width // 2, top))
            lg = logo(str(p["team"]), 110)
            put(c, lg, (cx + ring.width // 2 - lg.width + 10, top - 10), 0.95)
            name = str(p["player_name"]).upper()
            ny = top + ring.height + 20
            put(c, panel((col_w, 132), 14, (0, 0, 0, 230)), (cx - col_w // 2, ny))
            parts = name.split(" ", 1)
            put_text_c(c, cx, ny + 32, parts[0], "agency_bold", fit_size(parts[0], "agency_bold", 38, col_w - 20), GREY)
            put_text_c(c, cx, ny + 88, parts[-1], "agency_bold", fit_size(parts[-1], "agency_bold", 56, col_w - 20), WHITE)
            put_text_c(c, cx, ny + 200, f"No. {int(p['rank'])}", "agency_bold", 110, GOLD, 5)
        vs = text_img("VS", "agency_bold", 110, GOLD, 6)
        put(c, vs, (CX - vs.width // 2, top + (col_w - 20) // 2 - vs.height // 2))
        mark = banner(220)
        put(c, mark, (CX - mark.width // 2, Y1 - mark.height), 0.9)

    # 2. Proof: the stat cards punch in, then the team's record and the board's one-line why
    def scene_proof(self, c: Image.Image, t: float):
        if self.rival is not None:
            return self.proof_pair(c, t)
        ring = headshot_circle(self.key, 150)
        put(c, ring, (X0, Y0 + 20))
        nx = X0 + ring.width + 30
        name = str(self.p["player_name"]).upper()
        put(c, text_img(name, "agency_bold", fit_size(name, "agency_bold", 64, X1 - nx)), (nx, Y0 + 40))
        meta = f"No. {self.s.cur_rank} · {self.p['team']} · {self.p['position']}"
        put(c, text_img(meta, "fg_demi", 40, GOLD), (nx, Y0 + 120))

        step, y = 0.45, 470
        header = (f"WEEK {self.then_week} {ARROW_WORD} WEEK {self.week}" if self.then_week is not None
                  else f"{_last_name(self.p).upper()} VS PAST FRONT-RUNNERS" if self.s.extra.get("case") else None)
        if header:
            lab = hook_line_img(header, 46)
            if lab.width > MAX_W:
                lab = lab.resize((MAX_W, int(lab.height * MAX_W / lab.width)), Image.LANCZOS)
            put(c, lab, (CX - lab.width // 2, y - 14), prog(t, 0, 0.2))
            y += 50
            if self.s.extra.get("case"):
                put_text_c(c, CX, y + 10, f"at this point of the season", "fg_demi", 34, GREY, 0, prog(t, 0, 0.2))
                y += 50
        for i, (label, value) in enumerate(self.cards):
            ai = prog(t, 0.15 + step * i, 0.25)
            if ai <= 0:
                continue
            card = panel((MAX_W, 150), 18, (10, 10, 10, 220))
            ImageDraw.Draw(card).rounded_rectangle((0, 0, 14, 149), radius=7, fill=(*GOLD, 255))
            val = value_img(str(value), 104, MAX_W - 300)
            lab_w = MAX_W - val.width - 124
            lab = text_img(str(label).upper(), "fg_demi", fit_size(str(label).upper(), "fg_demi", 44, lab_w), GOLD)
            card.alpha_composite(lab, (44, (150 - lab.height) // 2))
            card.alpha_composite(val, (MAX_W - val.width - 40, (150 - val.height) // 2))
            k = 1.06 - 0.06 * ai                                   # a small punch as it lands
            card = card.resize((int(card.width * k), int(card.height * k)), Image.LANCZOS)
            put(c, card, (CX - card.width // 2, y + i * 170 + (150 - card.height) // 2), ai)
        y_rec = y + len(self.cards) * 170 + 40
        t_rec = 0.15 + step * len(self.cards)
        if self.then_week is None:           # then → now cards already carry the record
            rec = self.record_line()
            put_text_c(c, CX, y_rec, rec, "agency_bold", fit_size(rec, "agency_bold", 60, MAX_W), WHITE, 4, prog(t, t_rec, 0.25))
        else:
            y_rec -= 60
        # the board's one-line why lists stats; with then → now cards the narration explains the move instead
        fact = self.s.extra.get("fact")                 # numbers_vs_narrative: the voter-history fact, verbatim
        blurb = f"VOTER HISTORY: {fact}" if fact else self.p.get("why_blurb")
        if (self.then_week is None or fact) and isinstance(blurb, str) and blurb.strip():
            size, lines = wrap_fit(blurb, "fg_demi", 46, MAX_W, 4, 34)
            for j, line in enumerate(lines):
                put_text_c(c, CX, y_rec + 80 + j * int(size * 1.2), line, "fg_demi", size, GREY, 3,
                           prog(t, t_rec + 0.5, 0.3))

    def proof_pair(self, c: Image.Image, t: float):
        """head_to_head Why scene: both players across the top, then one row per stat that separates them (the
        leader's value in gold), then both team records. Values only, never a score."""
        col_w = (MAX_W - 60) // 2
        xs = (X0 + col_w // 2, X1 - col_w // 2)
        for cx, p in zip(xs, (self.p, self.rival)):
            ring = headshot_circle(str(p["player_key"]), 170)
            put(c, ring, (cx - ring.width // 2, Y0 + 10))
            nm = _last_name(p).upper()
            put_text_c(c, cx, Y0 + 220, nm, "agency_bold", fit_size(nm, "agency_bold", 64, col_w), WHITE, 3)
            put_text_c(c, cx, Y0 + 280, f"No. {int(p['rank'])} · {p['team']} · {p['position']}", "fg_demi", 36, GOLD)
        put_text_c(c, CX, Y0 + 100, "VS", "agency_bold", 80, GOLD, 4)
        rows = [(c_["label"], format_stat_value(c_["a"]), format_stat_value(c_["b"]), c_["leader"])
                for c_ in self.s.extra.get("pair", [])]
        rows.append(("Team record", _record(self.p), _record(self.rival), ""))
        y = Y0 + 360
        for i, (label, va, vb, lead) in enumerate(rows):
            ai = prog(t, 0.15 + 0.5 * i, 0.25)
            if ai <= 0:
                continue
            card = panel((MAX_W, 190), 18, (10, 10, 10, 225))
            lab = text_img(label.upper(), "fg_demi", fit_size(label.upper(), "fg_demi", 44, MAX_W - 60), GOLD)
            card.alpha_composite(lab, ((MAX_W - lab.width) // 2, 16))
            for j, (v, who) in enumerate(((va, "a"), (vb, "b"))):
                img = value_img(str(v), 96, col_w - 40)
                if lead and lead != who:
                    img = with_alpha(img, 0.55)
                card.alpha_composite(img, (j * (MAX_W // 2) + (MAX_W // 2 - img.width) // 2, 70))
            put(c, card, (X0, y + i * 210), ai)

    # 3. Context: compact top 5, featured player highlighted (shown as a 6th row if outside the top 5)
    def scene_context(self, c: Image.Image, t: float):
        title = f"IF {self.what_if['short'].upper()}" if self.what_if else "OUR FRONT RUNNERS"
        put_text_c(c, CX, Y0 + 40, title, "agency_bold", fit_size(title, "agency_bold", 76, MAX_W), GOLD, 4)
        rows = list(self.board.head(5).iterrows())
        extra = int(self.p["rank"]) > 5
        if extra:
            rows.append((None, self.p))
        row_h, y = 168, Y0 + 110
        for i, (_, r) in enumerate(rows):
            if extra and i == 5:
                put_text_c(c, CX, y + 14, "· · ·", "agency_bold", 48, GREY, 0, prog(t, 0.45, 0.2))
                y += 40
            ai = prog(t, 0.05 + 0.08 * i, 0.25)
            put(c, self._row(r, str(r["player_key"]) in self.featured_keys()), (X0 + int(50 * (1 - ai)), y), ai)
            y += row_h

    def featured_keys(self) -> set:
        keys = {self.key}
        if self.rival is not None:
            keys.add(str(self.rival["player_key"]))
        return keys

    def _row(self, r: pd.Series, featured: bool) -> Image.Image:
        h = 156
        fg = BLACK if featured else WHITE
        row = panel((MAX_W, h), 18, (*GOLD, 240) if featured else (10, 10, 10, 205))
        d = ImageDraw.Draw(row)
        rk = text_img(str(int(r["rank"])), "agency_bold", 84, fg)
        row.alpha_composite(rk, (60 - rk.width // 2, (h - rk.height) // 2))
        ring = headshot_circle(str(r["player_key"]), 124)
        row.alpha_composite(ring, (112, (h - ring.height) // 2))
        tx = 112 + ring.width + 24
        name = str(r["player_name"]).upper()
        nm = text_img(name, "agency_bold", fit_size(name, "agency_bold", 54, MAX_W - tx - 130), fg)
        row.alpha_composite(nm, (tx, 30))
        meta = text_img(f"{r['team']} · {r['position']}", "fg_demi", 36, (60, 60, 60) if featured else GREY)
        row.alpha_composite(meta, (tx, 98))
        mv = str(r.get("movement", ""))
        if featured and not self.featured_movement:
            return row
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        mw = draw_movement(probe, 0, 0, mv, 44)
        mx = MAX_W - mw - 34
        if featured:     # green/red arrows don't read on gold: give them a dark pill
            d.rounded_rectangle((mx - 16, (h - 64) // 2, mx + mw + 16, (h + 64) // 2), radius=14, fill=(15, 15, 15, 235))
        draw_movement(d, mx, (h - 52) // 2, mv, 44)
        return row

    # 4. Ask: the comment question, then the brand and URL small (held for REEL_HOLD_S at the end).
    #    Every animation is done by 1.0 s, when encode() starts holding the frame.
    def scene_ask(self, c: Image.Image, t: float):
        ring = headshot_circle(self.key, 220)
        put(c, ring, (CX - ring.width // 2, Y0 + 20))
        if self.what_if:                     # the scenario stays labelled to the last frame
            self.pill(c, f"WHAT IF: {self.what_if['short'].upper()}", CX, Y0 + 20 + ring.height - 30, 36)
        q = self.question.upper().replace("NO. ", "No. ")             # "No. 1", as everywhere else
        size, lines = wrap_fit(q, "agency_bold", 120, MAX_W, 4, 70)
        lh = int(size * 1.1)
        y = Y0 + 20 + ring.height + 60
        k = 1.08 - 0.08 * prog(t, 0, 0.3)
        for i, line in enumerate(lines):
            put_text_c(c, CX, y + i * lh + lh // 2, line, "agency_bold", size, WHITE, 5, 1.0, k)
        y = y + len(lines) * lh + 50
        a = prog(t, 0.35, 0.25)
        lab = text_img("COMMENT BELOW", "agency_bold", 64, GOLD, 3)
        ar = arrow(False, 48, GOLD)
        bob = int(12 * np.sin(np.pi * min(1.0, max(0.0, (t - 0.35) / 0.6))))
        x = CX - (lab.width + 18 + ar.width) // 2
        put(c, lab, (x, y), a)
        put(c, ar, (x + lab.width + 18, y + (lab.height - ar.height) // 2 + bob), a)
        mark = banner(520)
        yb = Y1 - mark.height - 70
        put(c, mark, (CX - mark.width // 2, yb), prog(t, 0.5, 0.3))
        put_text_c(c, CX, yb + mark.height + 40, "stingercollectibles.com", "fg_demi", 44, WHITE, 0, prog(t, 0.6, 0.3))

    # Frame at absolute time t; a short crossfade into each scene after the first
    def frame(self, t: float) -> Image.Image:
        idx = next((i for i, (_, s, e, _) in enumerate(self.scenes) if t < e), len(self.scenes) - 1)
        name, start, end, draw = self.scenes[idx]
        c = background().copy()
        draw(c, t - start)
        if idx > 0 and t - start < XFADE:
            _, ps, pe, pdraw = self.scenes[idx - 1]
            prev = background().copy()
            pdraw(prev, pe - ps)
            c = Image.blend(prev, c, (t - start) / XFADE)
        return c


# ─────────────────────────────────────────────────────────────────
# Video, frames and text outputs
# ─────────────────────────────────────────────────────────────────
def encode(reel: Reel, out: Path) -> Path:
    import imageio_ffmpeg
    n = round(DURATION * REEL_FPS)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(REEL_FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last_scene_static = REEL_SCENES[-1][1] + 1.0      # the ask's animations are done by then
    held = None
    try:
        for i in range(n):
            t = i / REEL_FPS
            if t >= last_scene_static:
                held = held or reel.frame(t).convert("RGB").tobytes()
                proc.stdin.write(held)
            else:
                proc.stdin.write(reel.frame(t).convert("RGB").tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")
    return out


def guides(img: Image.Image) -> Image.Image:
    g = img.copy()
    layer = Image.new("RGBA", g.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    red = (255, 0, 0, 90)
    d.rectangle((0, 0, W, Y0), fill=red)
    d.rectangle((0, Y1, W, H), fill=red)
    d.rectangle((W - REEL_SAFE_RIGHT, Y0, W, Y1), fill=red)
    d.rectangle((0, Y0, REEL_SAFE_LEFT, Y1), fill=red)
    d.rectangle((X0, Y0, X1, Y1), outline=(0, 255, 255, 200), width=3)
    g.alpha_composite(layer)
    return g


def save_frames(reel: Reel, frames_dir: Path) -> List[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    first = reel.frame(0)
    first.convert("RGB").save(frames_dir / "0_first_frame.png")
    guides(first).convert("RGB").save(frames_dir / "0_first_frame_guides.png")
    out = [frames_dir / "0_first_frame.png"]
    for i, (name, start, end, _) in enumerate(reel.scenes, 1):
        img = reel.frame(end - 0.05)
        p = frames_dir / f"{i}_{name}.png"
        img.convert("RGB").save(p)
        guides(img).convert("RGB").save(frames_dir / f"{i}_{name}_guides.png")
        out.append(p)
    return out


def script_text(story: Story, script: Optional[dict], season: int, week: int, cards: List[tuple],
                board: Optional[pd.DataFrame] = None, stem: str = "reel", menu: Sequence[Story] = (),
                flags: Sequence[str] = ()) -> str:
    p = story.player
    prev = f"No. {story.prev_rank}" if story.prev_rank else "NEW"
    lines = [f"NFL MVP REEL — WEEK {week}, {season}" + ("" if story.labels[0] == "LAST WEEK" else f" ({story.story_type})"),
             f"Story: {story.story_type} — {story.hook}",
             f"{p['player_name']} ({p['team']} {p['position']}): {prev} -> No. {story.cur_rank}",
             f"Why this story: {story.reason}",
             f"Video: {DURATION} s ({REEL_SCENES[-1][2]} s + {REEL_HOLD_S} s hold). Post this first; the board posts the next day.",
             "Record over the video in Instagram; add the Captions sticker (most people watch muted).",
             ""]
    if flags:
        lines += ["FLAGGED FOR YOU (not made into a story)", *[f"- {fl}" for fl in flags], ""]
    others = [s for s in menu if s is not story]
    if others:
        lines += ["Other stories this week (ranked; tell one with a --story file): " + "; ".join(
            f"{s.story_type} {s.player['player_name']} ({s.reason})" for s in others), ""]
    if not script:
        lines += ["(No narration: the script step was skipped or failed.)",
                  f"Stat cards on screen: {', '.join(f'{l} {v}' for l, v in cards)}",
                  f"Question on screen: {fallback_question(story, board)}"]
        return "\n".join(lines + posting_checklist(story, stem)) + "\n"
    f = script.get("frame")
    if f:
        lines += [f"Story frame: {f['window']}; driver: {f['driver']}; milestone: {f['milestone']}"
                  + (f" ({f['milestone_player']})" if f.get("milestone_player") else ""), ""]
    lines.append(f"SCRIPT ({script['words']} words)")
    for i, b in enumerate(script["beats"], 1):
        when = (f"0:{b['start']:02d}–0:{b['end']:02d}" if b.get("start") is not None
                else "face-cam, recorded by you (not in the video)")
        lines += ["", f"SCENE {i} · {b['scene'].upper()} · {when}", b["text"]]
    lines += ["", "QUESTION ON SCREEN", script["question"],
              "", "INSTAGRAM CAPTION", script["instagram_caption"],
              "", "HASHTAGS", " ".join(script["hashtags"])]
    if "rewritten" in script:
        first = script.get("first_draft_problems") or []
        lines += ["", "CHECKS", f"First draft: {'; '.join(first) if first else 'passed'}"
                  + (" (rewritten)" if script["rewritten"] else "")]
    if script.get("warnings"):
        lines += ["", "CHECK BEFORE RECORDING", *[f"- {w}" for w in script["warnings"]]]
    return "\n".join(lines + posting_checklist(story, stem)) + "\n"


def posting_checklist(story: Story, stem: str = "reel") -> List[str]:
    """Set frame 0 as the cover; tag 1-2 fan accounts for the featured team(s) (config.FAN_ACCOUNTS)."""
    lines = ["", "POSTING CHECKLIST",
             f"- Set {stem}_cover.png (frame 0, the hook frame) as the cover, not the closing question card."]
    teams = [str(story.player["team"])] + ([str(story.rival["team"])] if story.rival is not None else [])
    for team in dict.fromkeys(teams):
        handles = list(FAN_ACCOUNTS.get(team, []))[:2]
        lines.append(f"- Tag 1-2 active fan accounts for {team}: " + (" ".join(handles) if handles else
                     f"(none set: add {team} to FAN_ACCOUNTS in config.py)"))
    return lines + [f"- {item}" for item in story.extra.get("checklist", [])]   # a story file's own items


def _story_from_file(spec: dict, board: pd.DataFrame) -> Story:
    """A one-off story (a correction, a feature) instead of the weekly picker. See make_reel."""
    rows = board[board["player_name"].str.lower() == spec["player_name"].lower()]
    if rows.empty:
        raise SystemExit(f"{spec['player_name']} isn't on this board")
    row = rows.iloc[0]
    return Story(spec.get("story_type", "feature"), row, spec.get("prev_rank"), int(spec.get("cur_rank", row["rank"])),
                 spec["hook"], spec.get("note", ""), tuple(spec.get("labels", ("LAST WEEK", "THIS WEEK"))),
                 extra={k: spec[k] for k in ("pill", "checklist") if spec.get(k)})


def _prepared_script(spec: dict, story: Story, board: Optional[pd.DataFrame] = None) -> dict:
    """A hand-written script from the story file (beats for REEL_SCENES, question, instagram_caption,
    hashtags), checked and finished like a generated one."""
    data = {k: spec["script"].get(k, "" if k != "hashtags" else []) for k in ("beats", "question", "instagram_caption", "hashtags")}
    return finish(data, story, board)


def then_now_cards(p: pd.Series, then: pd.Series) -> List[tuple]:
    """Proof cards as then → now: the team's record (skipped for a player traded since then), then the rate stats
    for his position that moved most since then (relative change, the ones that
    went the same way as his rank first). Rates, not season totals, which only go up.
    The NFL model is a logistic regression on pace-projected totals whose passing terms overlap (TD:INT carries a
    negative weight), so unlike the NBA reel the cards aren't ranked by model weight."""
    p, then = per_game(p), per_game(then)
    cards = []
    if str(then.get("team")) == str(p.get("team")):
        cards.append((f"{p['team']} record", f"{_record(then)} {ARROW_WORD} {_record(p)}"))
    cols = [c for c in RATE_COLS.get(str(p.get("position", "")).upper(), RATE_COLS["QB"])
            if c in then and c in p and pd.notna(then[c]) and pd.notna(p[c])]

    up = int(p["rank"]) <= int(then["rank"])           # a climb (or a hold): show the rates that improved first

    def moved(c):          # meaningful changes (REEL_MIN_CHANGE) first: a steady stat is only filler
        a, b = float(then[c]), float(p[c])
        better = (b < a) if c == "gaa" else (b > a)
        return (meaningful(c, a, b), better == up, abs(b - a) / max(abs(a), 1e-9))

    for c in sorted(cols, key=moved, reverse=True)[: 3 - len(cards)]:
        cards.append((REEL_LABELS.get(c, c), f"{format_stat(c, then[c])} {ARROW_WORD} {format_stat(c, p[c])}"))
    if len(cards) < 3 and pd.notna(then.get("total_tds")) and pd.notna(p.get("total_tds")):
        cards.append((REEL_LABELS.get("total_tds", "Total TD"),
                      f"{format_stat('total_tds', then['total_tds'])} {ARROW_WORD} {format_stat('total_tds', p['total_tds'])}"))
    return cards


STORY_HISTORY_KEEP = 4


def story_history(outdir: Path, week: int) -> List[dict]:
    """Earlier weeks' reel stories, newest first, from the weekly reel_meta.json's story_history (a same-week rerun
    doesn't count its own week). A one-off reel (reel_<name>_meta.json) for a week replaces that week's weekly story:
    it's the one that was posted. Empty in a replay folder."""
    reel = Path(outdir) / "reel"
    meta = reel / "reel_meta.json"
    hist = []
    if meta.exists():
        try:
            hist = json.loads(meta.read_text(encoding="utf-8")).get("story_history") or []
        except (ValueError, OSError):
            hist = []
    by_week = {int(h.get("week", 0)): h for h in hist}
    one_offs = []
    for m in reel.glob("reel_*_meta.json") if reel.exists() else []:
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
            one_offs.append((str(d.get("updated_utc", "")), {"week": int(d["through_week"]), "story_type": d["story_type"],
                                                             "player_key": d["player"]["player_key"], "one_off": m.name}))
        except (ValueError, OSError, KeyError, TypeError):
            continue
    for _, h in sorted(one_offs, key=lambda x: x[0]):                  # the latest one-off of a week wins
        by_week[h["week"]] = h
    return [by_week[w] for w in sorted(by_week, reverse=True) if w < int(week)]


def add_story_facts(story: Story, board: pd.DataFrame, week: int) -> Optional[List[tuple]]:
    """case_for: two of his per-game stats vs the median past top-3 finisher at this point (story.extra["case"]);
    head_to_head: the two stats that separate the pair (story.extra["pair"]). Returns the Proof cards for those
    stories (also what the script sees), else None."""
    if story.story_type in ("case_for", "numbers_vs_narrative"):
        prof_path = DATA_PROC / "frontrunner_profile.csv"
        profile = pd.read_csv(prof_path) if prof_path.exists() else pd.DataFrame(columns=["position", "phase"])
        story.extra["case"] = case_stats(story.player, profile, week)
        if story.extra["case"]:
            return [(c["label"], f"{format_stat_value(c['his'])} vs {format_stat_value(c['past'])}")
                    for c in story.extra["case"]]
    if story.story_type == "positional_outlier" and story.extra.get("outlier"):
        o, p = story.extra["outlier"], story.player
        mix = " · ".join(f"{n} {pos}" for pos, n in sorted({**o["others"], o["position"]: 1}.items(),
                                                          key=lambda kv: (-kv[1], kv[0])))
        return [("Total yards", f"{int(p['total_yards']):,}"), ("Total TDs", f"{int(p['total_tds'])}"),
                ("Our top 10" if o["scope"] == "top10" else "Front Runners", mix)]
    if story.story_type == "notable_outside" and story.extra.get("notable"):
        return [tuple(c) for c in story.extra["notable"]["cards"]]
    if story.story_type == "head_to_head" and story.rival is not None:
        story.extra["pair"] = pair_stats(story.player, story.rival, board)
        return [(c["label"], f"{format_stat_value(c['a'])} | {format_stat_value(c['b'])}") for c in story.extra["pair"]]
    return None


def what_if_story(spec: dict, board: pd.DataFrame, season: int, week: int) -> tuple:
    """(Story, scenario board, Proof cards) for a manual what-if (src/publish/what_if.py). The scenario board is
    only for this reel's context scene and reel_<name>_scenario.csv; never a board file."""
    from src.publish import what_if as wi
    sc = wi.parse_scenario(spec["what_if"]) if isinstance(spec["what_if"], str) else dict(spec["what_if"])
    r = wi.run(season, week, sc)
    rows = board[board["player_name"].str.lower() == sc["player"].lower()]
    if rows.empty:
        raise SystemExit(f"what-if: {sc['player']} isn't on this week's board")
    p = rows.iloc[0]
    facts = {k: r[k] for k in ("rank_now", "rank_if", "passed", "label", "short", "how")}
    story = Story("what_if", p, r["rank_now"], r["rank_if"] or len(board) + 1, f"What if {r['short']}?", r["label"],
                  labels=("NOW", "WHAT IF"), extra={"what_if": facts})
    # Movement on the scenario board = the change from this week's real board (the context scene's arrows)
    now = dict(zip(board["player_name"], board["rank"].astype(int)))
    scen = r["board_if"].copy()
    scen["movement"] = [("–" if now.get(nm) == rk else f"↑{now[nm] - rk}" if now.get(nm, 0) > rk else f"↓{rk - now[nm]}")
                        if nm in now else "NEW" for nm, rk in zip(scen["player_name"], scen["rank"])]
    r["board_if"] = scen
    g, t, n = int(p["games"]), int(p["team_games"]), int(sc["miss_games"])
    cards = [("Games played", f"{g} of {t} {ARROW_WORD} {g} of {t + n}"),
             ("Our board", f"No. {r['rank_now']} {ARROW_WORD} " + (f"No. {r['rank_if']}" if r["rank_if"] else "off"))]
    return story, r["board_if"], cards


def narrative_outline(story: Story) -> dict:
    """numbers_vs_narrative: a template outline (no LLM, so no opinion is ever generated). Hook (his tier), numbers
    (two stats vs past front-runners), voter history (Jeff's fact, verbatim), [YOUR TAKE] (Jeff records it), ask."""
    p = story.player
    name, last = str(p["player_name"]), _last_name(p)
    tier = tier_label(story)
    hook = (f"{name}'s numbers look like an MVP front-runner's." if tier == "FRONT RUNNER"
            else f"{name} is {tier.lower()} on our board.")
    case = story.extra.get("case") or []
    lc = lambda s: s[0].lower() + s[1:]
    proof = ("; ".join(f"{'His' if i == 0 else 'his'} {lc(c['label'])} is {format_stat_value(c['his'])}, against "
                       f"{format_stat_value(c['past'])} for past MVP front-runners" for i, c in enumerate(case))
             + " at this point of the season.") if case else "(no front-runner profile for his position)"
    fact = story.extra.get("fact") or "[voter-history fact from the story file]"
    ask = f"Numbers or narrative: which wins out for {last}?"
    beats = [{"scene": "hook", "text": hook}, {"scene": "proof", "text": proof},
             {"scene": "context", "text": f"The voter history: {fact}"},
             {"scene": "your_take", "text": "[YOUR TAKE] Record this beat yourself (face-cam): your opinion, said as yours. "
                                            "The generator never writes it."},
             {"scene": "ask", "text": ask}]
    windows = {s: (a, b) for s, a, b in REEL_SCENES}
    for b in beats:
        b["start"], b["end"] = windows.get(b["scene"], (None, None))
    tags = ["#StingerNFL", "#NFLMVP", "#MVPRace", "#" + "".join(ch for ch in name if ch.isalnum())]
    data = {"beats": beats, "question": ask, "instagram_caption":
            f"{hook} {fact} Numbers or narrative? Full board at stingercollectibles.com.",
            "hashtags": tags + ["#NFL"], "words": sum(len(b["text"].split()) for b in beats if b["scene"] != "your_take")}
    from src.publish.language import probability_language
    data["warnings"] = [f"language: {h}" for b in beats for h in probability_language(b["text"])]
    data["warnings"].append(check_voter_fact(fact))
    return data


def check_voter_fact(fact: str) -> str:
    """A check line for the voter-history fact. Claims about non-QB winners "since YEAR" are checked against
    data/raw/mvp_winners.csv; anything else is flagged to verify by hand."""
    import re as _re
    from config import MVP_WINNERS_CSV
    m = _re.search(r"non-?QB.*?since (\d{4})", fact, _re.IGNORECASE)
    if not m or not MVP_WINNERS_CSV.exists():
        return f'fact check: verify "{fact}" before recording (no automatic check for this kind of fact)'
    year = int(m.group(1))
    w = pd.read_csv(MVP_WINNERS_CSV)
    nonqb = w[(w["season"] >= year) & (w["position"] != "QB")].sort_values("season")
    after = nonqb[nonqb["season"] > year]
    names = ", ".join(f"{r.player_name} ({r.season}, {r.position})" for r in nonqb.itertuples()) or "none"
    return (f"fact check (mvp_winners.csv): non-QB winners from {year} on: {names}; after {year}: "
            f"{len(after)}. \"Since {year}\" is only true for one if {year} itself counts; \"no non-QB has won "
            f"since {nonqb.iloc[0]['player_name']} in {year}\" is the exact version."
            if len(nonqb) == 1 and nonqb.iloc[0]['season'] == year
            else f"fact check (mvp_winners.csv): non-QB winners from {year} on: {names}.")


def notable_candidates(outdir: Path, board: pd.DataFrame, season: int) -> tuple:
    """Notable players outside the top 10 (config.NOTABLE_PLAYERS, plus last season's winner and top
    NOTABLE_FROM_HISTORY_TOP vote-getters) and the model's reason for each (src/explain.py, against No. 10).
    Returns (clear: [{player_id, player_name, why_notable, driver, reason, avoid, cards, explain}], best first;
    flags: [text] for players whose reason is unclear or a model quirk, never made into a story). Needs
    board_inputs_latest.csv from the scoring step; without it, nothing (and a flag)."""
    from src.explain import gap_drivers, load_inputs, load_model, notable_names, reason_text
    names = notable_names(season, list(NOTABLE_PLAYERS), MVP_VOTES_CSV, MVP_WINNERS_CSV, NOTABLE_FROM_HISTORY_TOP)
    b = board.sort_values("rank")
    folded = {fold(n).lower(): n for n in names}
    hits = [r for _, r in b.iterrows() if fold(str(r["player_name"])).lower() in folded and int(r["rank"]) > TOP_N]
    if not hits:
        return [], []
    inputs = load_inputs(outdir)
    if inputs is None:
        return [], [f"notable_outside skipped: no {outdir.name}/board_inputs_latest.csv (rerun the scoring step)"]
    inputs = inputs.assign(player_id=inputs["player_id"].astype(str)).set_index("player_id")
    cut_row = b[b["rank"] == TOP_N]
    if cut_row.empty or str(cut_row.iloc[0]["player_id"]) not in inputs.index:
        return [], ["notable_outside skipped: No. 10 isn't in board_inputs_latest.csv"]
    cutoff = inputs.loc[str(cut_row.iloc[0]["player_id"])]
    model = load_model()
    clear, flags = [], []
    for r in hits:
        pid = str(r["player_id"])
        why = names[folded[fold(str(r["player_name"])).lower()]]
        if pid not in inputs.index:
            flags.append(f"notable_outside: {r['player_name']} isn't in board_inputs_latest.csv")
            continue
        row = inputs.loc[pid]
        d = gap_drivers(row, cutoff, model)
        summary = {"status": d["status"], "driver": d["driver"], "why": d["why"], "gap": round(d["gap"], 3),
                   "options": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}
                               for o in d["options"]],
                   "quirks": d.get("quirks", []),
                   "contribution_gap_top": dict(list(d["contribution_gap"].items())[:6])}
        if d["status"] != "clear":
            flags.append(f"notable_outside NOT generated for {r['player_name']} (No. {int(r['rank'])}, {why}): "
                         f"{d['status']}: {d['why']}. Check it before telling this story by hand.")
            continue
        reason, avoid, cards = reason_text(row, cutoff, d)
        clear.append({"player_id": pid, "player_name": str(r["player_name"]), "why_notable": why,
                      "driver": d["driver"], "reason": reason, "avoid": avoid, "cards": cards, "explain": summary})
    first = sorted(clear, key=lambda n: (0 if n["why_notable"].endswith(" MVP") else 1,
                                         int(b.loc[b["player_id"].astype(str) == n["player_id"], "rank"].iloc[0])))
    return first, flags


def _menu_story_facts(story: Story, outdir: Path, board: pd.DataFrame, season: int) -> List[str]:
    """A story file whose story_type is positional_outlier or notable_outside gets that story's facts (the outlier,
    or the model's reason) as the weekly menu would, unless it brings its own. Returns flags."""
    from src.publish.reel_story import positional_outliers
    pid = str(story.player["player_id"])
    if story.story_type == "positional_outlier" and "outlier" not in story.extra:
        o = next((o for r, o in positional_outliers(board) if str(r["player_id"]) == pid), None)
        if o is None:
            return [f"{story.player['player_name']} isn't a positional outlier on this board"]
        story.extra["outlier"] = o
        story.extra.setdefault("pill", o["pill"])
    if story.story_type == "notable_outside" and "notable" not in story.extra:
        clear, flags = notable_candidates(outdir, board, season)
        n = next((n for n in clear if n["player_id"] == pid), None)
        if n is None:
            return flags or [f"{story.player['player_name']}: no clear reason from the model (or not notable)"]
        story.extra["notable"] = n
        story.extra.setdefault("pill", f"OUTSIDE OUR TOP {TOP_N}")
        return []
    return []


def verify_facts(winners_csv: Path = None) -> List[str]:
    """Problems with config.VERIFIED_FACTS against data/raw/mvp_winners.csv; empty when every check holds."""
    from config import MVP_WINNERS_CSV as default
    w = pd.read_csv(winners_csv or default)
    out = []
    for f in VERIFIED_FACTS:
        c = f.get("check") or {}
        if "no_winner_position" in c and (w["position"] == c["no_winner_position"]).any():
            out.append(f"{f['fact']}: a {c['no_winner_position']} won in "
                       f"{', '.join(map(str, w.loc[w['position'] == c['no_winner_position'], 'season']))}")
        if "last_non_qb" in c:
            year, name = c["last_non_qb"]
            nq = w[w["position"] != "QB"].sort_values("season")
            if nq.empty or int(nq.iloc[-1]["season"]) != year or nq.iloc[-1]["player_name"] != name:
                out.append(f"{f['fact']}: the last non-QB winner is {nq.iloc[-1]['player_name']} ({nq.iloc[-1]['season']})")
        if "all_qb_since" in c and (w[w["season"] >= c["all_qb_since"]]["position"] != "QB").any():
            out.append(f"{f['fact']}: a non-QB won since {c['all_qb_since']}")
        if not c:
            out.append(f"{f['fact']}: no automatic check; verify it by hand")
    return out


def make_reel(outdir: Path = CURRENT_PRED_DIR, frames_only: bool = False, write_script: bool = True,
              story_file: Optional[Path] = None, script_only: bool = False, spec: Optional[dict] = None) -> Path:
    """The weekly reel, or with story_file a one-off. The story file (JSON) names the board player and the hook,
    and may set story_type, prev_rank/cur_rank, labels (over the rank, before/after), pill (the frame 0 label in
    place of the tier), checklist (extra posting-checklist lines), note (facts for the
    script), cards ([[label, value]] for the Proof scene, instead of stat cells), script (hand-written beats for
    REEL_SCENES, question, instagram_caption, hashtags; else one is generated) and name. A one-off writes
    reel/reel_{name}.mp4, _script.txt and _meta.json, leaving the weekly files alone."""
    outdir = Path(outdir)
    board = pd.read_csv(outdir / "board_mvp_latest.csv", dtype={"player_id": str})
    season, week = int(board["season"].iloc[0]), int(board["through_week"].iloc[0])
    spec = spec or (json.loads(Path(story_file).read_text(encoding="utf-8")) if story_file else None)
    kind = (spec or {}).get("story_type")
    # Earlier weeks' boards (board_mvp_wkNN.csv): who has held No. 1, and the featured player's path this season
    history = load_history(outdir, week)
    past_no1 = frozenset(history.loc[history["rank"] == 1, "player_id"].astype(str))
    recent = story_history(outdir, week)            # earlier weeks' stories, newest first (rotation)
    scenario = None
    menu, flags = [], []
    if kind == "what_if":                            # manual: the board with a scenario applied (src/publish/what_if.py)
        story, scenario, own_cards = what_if_story(spec, board, season, week)
    else:
        if spec:
            story = _story_from_file(spec, board)
            flags = _menu_story_facts(story, outdir, board, season)    # a menu story told from a story file
        else:
            notables, flags = notable_candidates(outdir, board, season)
            menu = story_menu(board, load_prev_ranks(outdir / ".prev_board_mvp.csv"), past_no1,
                              season_lows(history, week), week=week, recent=recent, notables=notables)
            story = rotate(menu, recent)
            print("Story menu (ranked): " + "; ".join(
                f"{s.story_type} {s.player['player_name']}" + (" <- picked" if s is story else "") for s in menu))
        for fl in flags:
            print(f"  [WARN] {fl}")
        if kind == "numbers_vs_narrative":
            story.extra["fact"] = str(spec.get("voter_fact", "")).strip()
            if story.extra["fact"] and fold(story.extra["fact"]).lower().rstrip(".") not in \
                    {fold(f["fact"]).lower().rstrip(".") for f in VERIFIED_FACTS}:
                flags.append("voter_fact isn't in config.VERIFIED_FACTS: " + f'"{story.extra["fact"]}"; add it '
                             "there with a source once checked")
            story.reason = story.reason or "manual: numbers vs narrative (your take is recorded face-cam)"
        own_cards = add_story_facts(story, board, week)  # case_for / numbers vs narrative / head_to_head stats
    path = rank_history(history, str(story.player["player_id"]))
    print(f"Reel story: {story.story_type} — {story.player['player_name']} "
          f"({'NEW' if story.prev_rank is None else f'No. {story.prev_rank}'} -> No. {story.cur_rank}). {story.reason}")

    pool = board[board["rank"] <= TOP_N]
    if int(story.player["rank"]) > TOP_N:
        pool = pd.concat([pool, story.player.to_frame().T])
    # The record line under the cards already shows the team's record, so win % isn't a card here
    chips = select_top_stats(story.player, pool, [c for c in stat_cols_for(story.player) if c != "win_pct"], n=3)
    # Then vs now: his row on an earlier weekly board (the path hook's week, else up to REEL_LOOKBACK_WEEKS back)
    low = season_lows(history, week).get(str(story.player["player_id"]))
    prefer = week - low[1] if low and ARROW_WORD in story.hook else None
    then = None if (spec and spec.get("cards")) or own_cards else comparison_row(   # own cards tell their own story
        history, str(story.player["player_id"]), week, prefer_week=prefer,
        prev_rank=story.prev_rank, cur_rank=story.cur_rank)
    if own_cards:
        cards = own_cards
    elif spec and spec.get("cards"):
        cards = [tuple(c) for c in spec["cards"]]
    elif then is not None:
        cards = then_now_cards(story.player, then)
    else:
        cards = [(REEL_LABELS.get(c, c), format_stat(c, story.player.get(c))) for c in chips]

    if spec and spec.get("script"):
        script = _prepared_script(spec, story, board)
    elif kind == "numbers_vs_narrative":            # a template outline; Jeff records [YOUR TAKE] himself
        script = narrative_outline(story)
    else:
        earlier = None if then is None else history[history["week"] == int(then["week"])]
        script = generate_reel_script(story, board, cards, season, week, path, then, earlier) if write_script else None
    reel = Reel(story, scenario if scenario is not None else board, cards, script, season, week,
                featured_movement=spec is None)
    reel.then_week = None if then is None else int(then["week"])
    reel_dir = outdir / "reel"
    reel_dir.mkdir(parents=True, exist_ok=True)
    stem = f"reel_{spec.get('name', story.story_type)}" if spec else "reel"
    video_name = f"{stem}.mp4" if spec else "reel_latest.mp4"

    (reel_dir / f"{stem}_script.txt").write_text(script_text(story, script, season, week, cards, board, stem, menu, flags),
                                                encoding="utf-8")
    p = story.player
    meta = {
        "sport": "nfl", "season": season, "through_week": week, "stats_through": f"Week {week}",
        "story_type": story.story_type, "hook": story.hook, "reason": story.reason,
        "player": {k: str(p[k]) for k in ("player_name", "team", "position", "player_key")},
        "prev_rank": story.prev_rank, "cur_rank": story.cur_rank, "season_ranks": path,
        "stat_chips": [{"label": l, "value": v} for l, v in cards],
        "compare_week": None if then is None else int(then["week"]),
        "question": (script or {}).get("question") or fallback_question(story, board),
        "script_frame": (script or {}).get("frame"),
        "first_draft_problems": (script or {}).get("first_draft_problems"),
        "rewritten": (script or {}).get("rewritten"),
        "captions": [],                       # retired with the Nov 2026 rework (no on-screen caption chunks)
        "instagram_caption": (script or {}).get("instagram_caption", ""),
        "hashtags": (script or {}).get("hashtags", []),
        "script_model": ("hand-written" if spec and spec.get("script") else REEL_MODEL) if script else None,
        "script_words": (script or {}).get("words"),
        "warnings": (script or {}).get("warnings", []),
        "video": video_name, "duration_s": DURATION,
        # The workflow uploads the MP4 under this name to the repo's "reel-latest" release; the website's
        # social-drafts job downloads it by this name, so a failed upload can't send last week's video.
        "release_tag": "reel-latest",
        "release_asset": f"nfl_{stem}_{season}_wk{week:02d}.mp4" if spec else f"nfl_reel_{season}_wk{week:02d}.mp4",
        "cover": f"{stem}_cover.png",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }
    if scenario is not None:              # the what-if board: this reel only, never a board file
        scenario.head(30)[[c for c in ("rank", "player_name", "team", "position", "games", "team_games", "scenario")
                           if c in scenario.columns]].to_csv(reel_dir / f"{stem}_scenario.csv", index=False)
    if story.rival is not None:
        meta["rival"] = {k: str(story.rival[k]) for k in ("player_name", "team", "position", "player_key")}
    if menu:                              # every candidate this week, ranked (config.REEL_STORY_WEIGHTS)
        meta["story_menu"] = [{"story_type": s.story_type, "player_key": str(s.player["player_key"]), "reason": s.reason,
                               "picked": s is story} for s in menu]
    if flags:
        meta["flags"] = list(flags)
    facts = {k: v for k, v in story.extra.items() if k in ("direction", "case", "pair", "what_if", "outlier", "notable")}
    if facts:
        meta["story_facts"] = facts
    if not spec:                          # the weekly reel keeps the last few weeks' stories (rotation rule)
        meta["story_history"] = ([{"week": week, "story_type": story.story_type, "player_key": str(p["player_key"])}]
                                 + recent)[:STORY_HISTORY_KEEP]
    (reel_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float) + "\n",
                                               encoding="utf-8")
    print(f"Reel script -> {reel_dir / f'{stem}_script.txt'}")
    if script_only:                       # script and meta only, for reviewing scripts (no frames, no MP4)
        return reel_dir / f"{stem}_script.txt"

    # The cover: frame 0 (the hook frame with the tier label), never the closing question card
    reel.frame(0.0).convert("RGB").save(reel_dir / f"{stem}_cover.png")
    print(f"Reel cover -> {reel_dir / f'{stem}_cover.png'}")
    if frames_only:
        paths = save_frames(reel, reel_dir / ("frames" if not spec else f"frames_{stem}"))
        print(f"Reel frames -> {paths[0].parent}")
        return paths[0].parent
    out = encode(reel, reel_dir / video_name)
    print(f"Reel -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=CURRENT_PRED_DIR)
    ap.add_argument("--frames-only", action="store_true", help="save one PNG per scene instead of the video")
    ap.add_argument("--no-script", action="store_true", help="skip the narration API call")
    ap.add_argument("--script-only", action="store_true", help="write the script and meta only (no frames, no video)")
    ap.add_argument("--story", type=Path, default=None,
                    help="one-off reel from a story file (JSON; see make_reel) instead of the weekly picker")
    ap.add_argument("--what-if", default=None,
                    help='manual what-if reel, e.g. "player=Jahmyr Gibbs,miss_games=2[,team_record=1-1]" (see what_if.py)')
    a = ap.parse_args()
    spec = None
    if a.what_if:
        from src.publish.what_if import parse_scenario
        sc = parse_scenario(a.what_if)
        slug = "_".join(sc["player"].lower().split())
        spec = {"name": f"whatif_{slug}_{sc['miss_games']}", "story_type": "what_if", "what_if": a.what_if}
    make_reel(a.outdir, a.frames_only, not a.no_script, a.story, a.script_only, spec=spec)


if __name__ == "__main__":
    main()
