"""
Tiers: whose numbers look like past MVP vote-getters (Dec 2026 repositioning; not a prediction).

Rank bands on the board (config.TIER_RANKS): Front Runners 1-5, In the Conversation 6-10, On the Bubble 11-15; ""
below that. docs/tier-backtest.md scores these bands against past MVP voting (how often eventual vote-getters sat in
each band during the season).

Dark horse: the In the Conversation player whose score rose the most over the last DARK_HORSE_WEEKS weekly boards, by
at least DARK_HORSE_MIN_RISE on the log-odds scale (model_logit, never shown), at most one; plus DARK_HORSE_OVERRIDES
(names, at most one). Measured from the numbers only: there is no attention or buzz measure.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from config import DARK_HORSE_MIN_RISE, DARK_HORSE_OVERRIDES, DARK_HORSE_WEEKS, TIER_RANKS

TIERS = ("front_runner", "conversation", "bubble")
LEVEL = {"front_runner": 3, "conversation": 2, "bubble": 1, "": 0}


def tier_of(rank: int, bands: dict = TIER_RANKS) -> str:
    for t in TIERS:
        lo, hi = bands[t]
        if lo <= int(rank) <= hi:
            return t
    return ""


def assign_tiers(board: pd.DataFrame, bands: dict = TIER_RANKS) -> pd.Series:
    """tier for each board row, from its rank."""
    return board["rank"].map(lambda r: tier_of(r, bands))


def at_least(tier: str, level: str) -> bool:
    return LEVEL.get(tier, 0) >= LEVEL[level]


def dark_horses(board: pd.DataFrame, tiers: pd.Series, history: pd.DataFrame, week: int,
                overrides: Iterable[str] = DARK_HORSE_OVERRIDES, weeks: int = DARK_HORSE_WEEKS,
                min_rise: float = DARK_HORSE_MIN_RISE) -> pd.Series:
    """dark_horse flag per board row. history: earlier weekly rows with week, player_id, model_logit."""
    flag = pd.Series(False, index=board.index)
    conv = board.index[tiers == "conversation"]
    if len(conv) and not history.empty and "model_logit" in history.columns:
        then = history[history["week"] == week - weeks]
        before = dict(zip(then["player_id"].astype(str), then["model_logit"]))
        rise = {i: float(board.at[i, "model_logit"]) - before[str(board.at[i, "player_id"])]
                for i in conv if str(board.at[i, "player_id"]) in before and pd.notna(before[str(board.at[i, "player_id"])])}
        rise = {i: r for i, r in rise.items() if r >= min_rise}
        if rise:
            flag[max(rise, key=rise.get)] = True
    names = {n.lower() for n in overrides}
    if names:
        hits = board.index[board["player_name"].str.lower().isin(names)]
        if len(hits):
            flag[hits[0]] = True
    return flag
