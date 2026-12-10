"""
What-if scenarios for the reel (manual only: `render_reel --what-if "player=Jahmyr Gibbs,miss_games=2"`).

How the model treats games played, and so what it can answer truthfully:
  - predict_current.project_to_pace scales every counting stat AND games by 17 / his TEAM's games. A game he misses
    while his team plays adds to team_games but not to his totals, so it counts as a zero: his projected totals and
    projected games drop, his per-game rates don't change.
  - win_pct is his team's record over his stint, including games he missed: those results count.
  - Eligibility: games / team_games >= MIN_TEAM_GAME_SHARE (0.6); enough missed games drop him off the board.
Supported scenarios (the only ones the board can measure):
  - miss_games=N: his team plays N games without him; his team's win rate holds, unless team_record=W-L gives
    those N games' results. Everyone else holds his current pace (pace projections don't change when a player keeps
    producing at his rate), so only his row is rescored against them.
  - falling off the board under the games-share rule (reported automatically).
Not supported: how bad an injury is or whether it happens, his play after he returns, a backup's numbers, other
teams' results, how voters react. The scenario board is written only to reel/reel_<name>_scenario.csv (with a
`scenario` column); it is never a board file.
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd
from joblib import load

from config import FEATURES, MIN_TEAM_GAME_SHARE, MODEL_TARGET, model_path
from src.features import add_derived_features, feature_matrix

SUPPORTED = ("player", "miss_games", "team_record")


def parse_scenario(text: str) -> dict:
    """'player=Jahmyr Gibbs,miss_games=2[,team_record=1-1]' -> {player, miss_games, team_record}."""
    out: dict = {}
    for part in [p for p in text.split(",") if p.strip()]:
        if "=" not in part:
            raise ValueError(f"what-if: '{part.strip()}' isn't key=value")
        k, v = (x.strip() for x in part.split("=", 1))
        if k not in SUPPORTED:
            raise ValueError(f"what-if: '{k}' isn't something our board can measure; supported: {', '.join(SUPPORTED)}")
        out[k] = v
    if "player" not in out or "miss_games" not in out:
        raise ValueError("what-if needs player=... and miss_games=N")
    out["miss_games"] = int(out["miss_games"])
    if out["miss_games"] < 0:
        raise ValueError("what-if: miss_games must be 0 or more")
    if "team_record" in out:
        m = re.fullmatch(r"(\d+)-(\d+)", out["team_record"])
        if not m:
            raise ValueError("what-if: team_record must be W-L, e.g. 1-1")
        w, l = int(m.group(1)), int(m.group(2))
        if w + l != out["miss_games"] and out["miss_games"]:
            raise ValueError("what-if: team_record must cover exactly the missed games")
        out["team_wins"], out["team_losses"] = w, l
    return out


def label(sc: dict, player_name: str) -> str:
    n = sc["miss_games"]
    text = f"{player_name} misses {n} game{'s' if n != 1 else ''}"
    if "team_record" in sc:
        text += f" and his team goes {sc['team_record']}"
    return text


def apply(board: pd.DataFrame, sc: dict) -> pd.DataFrame:
    """The full scored pool (predict_current.build_board's board, with raw totals) with the scenario applied to his
    row: team_games += N, and his team's record over those games (its current rate, or team_record)."""
    b = board.copy()
    hit = b.index[b["player_name"].str.lower() == sc["player"].lower()]
    if not len(hit):
        raise ValueError(f"what-if: {sc['player']} isn't in this week's pool")
    i = hit[0]
    n = int(sc["miss_games"])
    t = float(b.at[i, "team_games"])
    wins = float(b.at[i, "win_pct"]) * t
    if n:                               # his team plays n games without him: zeros against his 17-game pace
        wins += sc["team_wins"] if "team_wins" in sc else float(b.at[i, "win_pct"]) * n
        b.at[i, "team_games"] = t + n
        b.at[i, "win_pct"] = wins / (t + n)
    elif "team_wins" in sc:             # a record change with him playing those games at his current pace
        extra = sc["team_wins"] + sc["team_losses"]
        g = float(b.at[i, "games"])
        for c in _counting(b):
            b.at[i, c] = float(b.at[i, c]) * (g + extra) / g
        b.at[i, "games"] = g + extra
        b.at[i, "team_games"] = t + extra
        b.at[i, "win_pct"] = (wins + sc["team_wins"]) / (t + extra)
    return b


def _counting(b: pd.DataFrame) -> list:
    from src.Predictions.predict_current import COUNTING_COLS
    return [c for c in COUNTING_COLS if c in b.columns]


def rescore(pool: pd.DataFrame, model=None) -> pd.DataFrame:
    """Score and rank the pool the way build_board does (pace projection, the shipped model), dropping anyone
    under the games-share rule."""
    from src.Predictions.predict_current import project_to_pace
    model = model if model is not None else load(model_path(MODEL_TARGET))
    p = pool[pool["games"] / pool["team_games"] >= MIN_TEAM_GAME_SHARE].copy()
    X = feature_matrix(add_derived_features(project_to_pace(p)), FEATURES)
    p["model_score"], p["model_logit"] = model.predict_proba(X)[:, 1], model.decision_function(X)
    p = p.sort_values("model_score", ascending=False).reset_index(drop=True)
    p["rank"] = p.index + 1
    return p


def run(season: int, week: int, sc: dict, pool: Optional[pd.DataFrame] = None) -> dict:
    """{rank_now, rank_if (None = off the board), passed, label, short, how, board_if (scenario board)}."""
    if pool is None:
        from src.Predictions.predict_current import build_board
        pool, _ = build_board(season, week)
    base = rescore(pool)
    name = base.loc[base["player_name"].str.lower() == sc["player"].lower(), "player_name"]
    if name.empty:
        raise ValueError(f"what-if: {sc['player']} isn't on this week's board")
    name = name.iloc[0]
    rank_now = int(base.loc[base["player_name"] == name, "rank"].iloc[0])
    scen = rescore(apply(pool, sc))
    row = scen[scen["player_name"] == name]
    rank_if = int(row["rank"].iloc[0]) if len(row) else None
    ahead_before = set(base.loc[base["rank"] < rank_now, "player_name"])
    passed = [n for n in scen.loc[scen["rank"] < (rank_if or 10**6), "player_name"] if n not in ahead_before]
    n = sc["miss_games"]
    how = ("each game he misses counts as a zero against a 17-game pace (stats are projected by his team's games), "
           "his team's win rate held" + (f" (team goes {sc['team_record']} in those games)" if "team_record" in sc else "")
           + "; everyone else keeps his current pace")
    if rank_if is None:
        how += f"; under {MIN_TEAM_GAME_SHARE:.0%} of his team's games he drops off our board"
    return {"rank_now": rank_now, "rank_if": rank_if, "passed": passed, "label": label(sc, name),
            "short": f"{name.split()[-1]} misses {n}", "how": how, "board_if": scen.assign(scenario=label(sc, name))}
