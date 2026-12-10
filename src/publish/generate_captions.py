"""
Generate a ready-to-paste Instagram/Facebook caption with hashtags for the
weekly NFL MVP carousel: slide 1 the board by tier, slide 2 "On the Bubble" (ranks 11–15).

Port of mlb-awards-predictor/src/generate_captions.py (one board instead of
four award/league graphics).

Output:
  predictions/{year}/graphics/caption_mvp.txt

Skipped with a warning when ANTHROPIC_API_KEY is not set.

Run standalone (from the latest 30-deep board, else the top 10, + chips):
    python -m src.publish.generate_captions
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from config import BUBBLE_RANKS, CURRENT_PRED_DIR, TIER_RANKS
from src.publish.generate_chips import CLAUDE_MODEL
from src.publish.language import probability_language
from src.publish.stats import stat_line

TEAM_HASHTAGS = {
    "ARI": "#AZCardinals",  "ATL": "#RiseUp",         "BAL": "#RavensFlock",  "BUF": "#BillsMafia",
    "CAR": "#KeepPounding", "CHI": "#DaBears",        "CIN": "#RuleTheJungle", "CLE": "#DawgPound",
    "DAL": "#DallasCowboys", "DEN": "#BroncosCountry", "DET": "#OnePride",    "GB":  "#GoPackGo",
    "HOU": "#Texans",       "IND": "#ForTheShoe",     "JAX": "#DUUUVAL",      "KC":  "#ChiefsKingdom",
    "LA":  "#RamsHouse",    "LAC": "#BoltUp",         "LV":  "#RaiderNation", "MIA": "#FinsUp",
    "MIN": "#Skol",         "NE":  "#Patriots",       "NO":  "#Saints",       "NYG": "#NYGiants",
    "NYJ": "#TakeFlight",   "PHI": "#FlyEaglesFly",   "PIT": "#HereWeGo",     "SEA": "#GoHawks",
    "SF":  "#FTTB",         "TB":  "#GoBucs",         "TEN": "#Titans",       "WAS": "#HTTC",
}

SYSTEM_PROMPT = """You are a sports social media manager for STINGER. Our NFL MVP board ("Whose numbers look like an MVP's?") shows whose numbers look like past MVP vote-getters, in tiers: Front Runners (No. 1-5), In the Conversation (No. 6-10) and On the Bubble (No. 11-15). It is NOT a prediction: voters weigh things the numbers don't (narrative, big moments, position), so we never say who will win.

Write the weekly update post for our NFL MVP carousel: slide 1 is the board by tier, slide 2 is "On the Bubble". Produce:
1. A caption body — 3 sentences max, under 320 characters total. Lead with the tiers: the first sentence names the Front Runners this week ("Front Runners this week: ..."). The second may add one stat-backed note about a Front Runner or someone In the Conversation (slide 1). The last sentence names the top bubble player and why his numbers are close (slide 2). Reference actual stats from the input. You may use the history note for context, but don't force it. No filler ("Let's dive in!", "Check this out!"). 1-2 emoji max. Do NOT include hashtags in the body. Write ranks as "No. 11", never "#11" (Instagram reads "#11" as a hashtag).
   Allowed phrases: "numbers look like past MVP front-runners / vote-getters", "front-runner", "in the conversation", "dark horse", "strongest statistical case". Never: "will win", "predict", "projected winner", "our pick", "favorite", "lock", "contender for the win", or any probability, %, odds, chances or betting language (a completion percentage is fine; never a win percentage, say the record).
   Describe team records only with the numbers given: never call a record perfect or undefeated unless it has no losses, and don't claim standings (division or conference leads, playoff spots) the input doesn't state.
2. 5 hashtags for Instagram, most important first (Instagram now limits posts to 5). Choose ONLY from the approved base tags below plus the player-name and team tags given in the user message. Do NOT invent tags that aren't in the approved list or given in the message.
3. 5 hashtags for Facebook, most important first (favour generic NFL + award tags over player/team specifics).

Approved base hashtags (pick the most relevant, always include #StingerNFL):
#NFL #NFLTwitter #FootballTwitter #NFLFootball #NFL{year} #NFLSeason
#NFLMVP #MVPRace #MVPWatch #MVPAward #NFLStats #NFLWeek{week}
#StingerNFL #StingerSports

Output ONLY valid JSON in exactly this shape, no markdown fences, no preamble:
{{"caption": "...", "hashtags_instagram": ["#tag1", ...], "hashtags_facebook": ["#tag1", ...]}}"""


# Context for the bubble sentence (from the 2010–2025 week-by-week replay).
BUBBLE_HISTORY = ("2012 Adrian Peterson was No. 15 at Week 8 and won MVP; "
                  "2025 Trevor Lawrence was No. 25 at Week 8 and finished 5th.")


def team_record(p: pd.Series) -> str:
    """', team 6-1' from win_pct x team_games (ties count as half a win, so this is close but not exact
    in a season with a tie), so the caption sees a record rather than a bare .857."""
    try:
        g, w = int(p["team_games"]), float(p["win_pct"]) * int(p["team_games"])
    except (KeyError, TypeError, ValueError):
        return ""
    wins = int(w + 0.5)
    return f", team {wins}-{g - wins}"


def _build_prompt(board: pd.DataFrame, chip_df: pd.DataFrame, week: int) -> str:
    whys = dict(zip(chip_df["player_key"], chip_df["Why"])) if not chip_df.empty else {}
    board = board.sort_values("rank")

    def line(p: pd.Series) -> str:
        out = (f"No. {int(p['rank'])} {p['player_name']} ({p['team']} {p['position']}{team_record(p)}): "
               f"{stat_line(p)}")
        if isinstance(whys.get(p["player_key"]), str) and whys[p["player_key"]]:
            out += f"  | {whys[p['player_key']]}"
        return out

    fr_lo, fr_hi = TIER_RANKS["front_runner"]
    ic_lo, ic_hi = TIER_RANKS["conversation"]
    front = board[board["rank"].between(fr_lo, fr_hi)]
    conv = board[board["rank"].between(ic_lo, ic_hi)]
    lines = [f"NFL MVP board — through Week {week}", "", f"Slide 1 — Front Runners (No. {fr_lo}-{fr_hi}):"]
    lines += [line(p) for _, p in front.iterrows()]
    lines += ["", f"In the Conversation (No. {ic_lo}-{ic_hi}): "
              + ", ".join(f"No. {int(p['rank'])} {p['player_name']}" for _, p in conv.iterrows())]
    dark = board[board.get("dark_horse", pd.Series(False, index=board.index)).astype(str).str.lower().isin(["true", "1"])]
    if not dark.empty:
        lines.append("Dark horse (his numbers rose the most in three weeks among No. 6-10): "
                     + ", ".join(dark["player_name"]))
    bubble = board[board["rank"].between(*BUBBLE_RANKS)]
    if not bubble.empty:
        lines += ["", f"Slide 2 — On the Bubble (ranks {BUBBLE_RANKS[0]}-{BUBBLE_RANKS[1]}):"]
        lines += [line(p) for _, p in bubble.iterrows()]
        lines += ["", f"History note: {BUBBLE_HISTORY}"]
    top3 = front                                    # tags for the Front Runners
    name_tags = " ".join("#" + re.sub(r"[^A-Za-z0-9]", "", n) for n in top3["player_name"])
    team_tags = " ".join(TEAM_HASHTAGS[t] for t in top3["team"] if t in TEAM_HASHTAGS)
    lines += ["", f"Player tags: {name_tags}", f"Team tags: {team_tags}"]
    return "\n".join(lines)


def generate_caption(client, board: pd.DataFrame, chip_df: pd.DataFrame,
                     season: int, week: int, retries: int = 2) -> Optional[dict]:
    prompt = _build_prompt(board, chip_df, week)
    system = SYSTEM_PROMPT.format(year=season, week=week)
    for attempt in range(retries + 1):
        try:
            resp = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=400,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            block = next((b for b in resp.content if hasattr(b, "text")), None)
            if block is None:
                raise ValueError("No text block in response")
            text = re.sub(r"^```json|```$", "", block.text.strip(), flags=re.MULTILINE).strip()
            data = json.loads(text)
            hits = probability_language(data.get("caption", ""))
            if hits and attempt < retries:
                prompt = (f"{_build_prompt(board, chip_df, week)}\n\nYour last caption used words we never use: "
                          f"{', '.join(sorted(set(hits)))}. Rewrite it without them.")
                continue
            if hits:
                print(f"  [WARN] Caption language: {', '.join(sorted(set(hits)))}")
            return data
        except Exception as e:
            if attempt == retries:
                print(f"  ! Caption generation failed: {e}")
                return None
            time.sleep(1.5)


def generate_caption_file(board: pd.DataFrame, chip_df: pd.DataFrame, gfx_dir: Path,
                          season: int, week: int) -> Optional[Path]:
    """board: the 30-deep board (a top-10-only board still works; slide 2 is then omitted)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[WARN] ANTHROPIC_API_KEY not set — caption generation skipped")
        return None

    from anthropic import Anthropic
    print("  Generating caption: NFL MVP")
    data = generate_caption(Anthropic(), board, chip_df, season, week)
    if data is None:
        return None

    gfx_dir.mkdir(parents=True, exist_ok=True)
    path = gfx_dir / "caption_mvp.txt"
    path.write_text(
        f"=== NFL MVP WATCH — WEEK {week}, {season} ===\n\n"
        f"CAPTION:\n{data['caption']}\n\n"
        f"INSTAGRAM HASHTAGS:\n{' '.join(data['hashtags_instagram'])}\n\n"
        f"FACEBOOK HASHTAGS:\n{' '.join(data['hashtags_facebook'])}\n",
        encoding="utf-8",
    )
    print(f"Caption -> {path}")
    return path


if __name__ == "__main__":
    deep = CURRENT_PRED_DIR / "board_mvp_latest.csv"
    top = pd.read_csv(deep if deep.exists() else CURRENT_PRED_DIR / "top10_mvp_latest.csv")
    chip_path = CURRENT_PRED_DIR / "chip_data" / "chip_data_latest.csv"
    chips = pd.read_csv(chip_path) if chip_path.exists() else pd.DataFrame(columns=["player_key", "Why"])
    generate_caption_file(top, chips, CURRENT_PRED_DIR / "graphics",
                          int(top["season"].iloc[0]), int(top["through_week"].iloc[0]))
