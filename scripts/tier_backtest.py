"""
Tier backtest: how the rank-band tiers (config.TIER_RANKS: Front Runners 1-5, In the Conversation 6-10, On the
Bubble 11-15) line up with past MVP voting. An honest scorecard, not a tuning step.

  python -m scripts.tier_backtest            # replays (cached in data/processed/tier_backtest_rows.csv) + report
  python -m scripts.tier_backtest --rebuild  # redo the replays (16 seasons, a few minutes)

1. Replays: every season 2010-2025, Weeks 4 through the last regular-season week, built with the live pipeline
   (predict_current.build_board: pace projection, eligibility) but scored with a LEAVE-ONE-SEASON-OUT model (trained
   on every season except the one replayed), so no season is scored by a model that saw its votes.
2. Labels: each player-week gets his eventual finish from training_data.csv (any_votes, vote_share). Ranked
   five-place ballots only start in 2022; before that most seasons have 1-4 vote-getters.
3. Report: where the eventual winner and top-5 vote-getters sat each week from Week 10 on, the 2025 tier table, and
   the dark horses the rule (src/tiers.dark_horses) would have flagged in 2025.
Writes docs/tier-backtest.md and data/processed/frontrunner_profile.csv (median per-game numbers of eventual top-3
finishers by position and season phase, for the reel's "case for" story).
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import DATA_PROC, ROOT_DIR, TIER_RANKS, TRAINING_CSV
from src.features import add_derived_features
from src.modeling.train_model import fit
from src.Predictions import predict_current as pc
from src.tiers import at_least, dark_horses, tier_of

ROWS_CSV = DATA_PROC / "tier_backtest_rows.csv"
SEASONS = range(2010, 2026)
PROFILE = range(2010, 2025)         # the front-runner profile comes from these (2025 held out)
PHASES = ((1, 6), (7, 12), (13, 18))
SCORECARD = 2025
HALF = 10                           # "second half" = Week 10 on
KEEP = ["season", "week", "player_id", "player_name", "position", "team", "rank", "model_logit", "games",
        "team_games", "win_pct", "passer_rating", "td_int", "pass_ypg", "total_yards", "total_tds", "rush_yards"]


def cache_nflverse() -> None:
    """nflreadpy is called per build_board; cache the season loads for the replays."""
    real = pc.nfl                     # the nflreadpy module, captured before the wrapper replaces it
    stats, sched = lru_cache(None)(lambda s: real.load_player_stats([s])), \
        lru_cache(None)(lambda s: real.load_schedules([s]))

    class NFL:
        @staticmethod
        def load_player_stats(seasons):
            return stats(seasons[0])

        @staticmethod
        def load_schedules(seasons):
            return sched(seasons[0])
    pc.nfl = NFL


def replay_rows() -> pd.DataFrame:
    train = add_derived_features(pd.read_csv(TRAINING_CSV))
    cache_nflverse()
    out = []
    for season in SEASONS:
        model = fit(train[train["season"] != season], config.MODEL_TARGET)
        last = 17 if season <= 2020 else 18
        for week in range(4, last + 1):
            board, _ = pc.build_board(season, week, model=model)
            if board.empty:
                continue
            out.append(board.rename(columns={"through_week": "week"})[[c for c in KEEP if c in board.columns or c == "week"]])
        print(f"  {season}: weeks 4-{last} replayed", flush=True)
    return pd.concat(out, ignore_index=True)


def labels() -> pd.DataFrame:
    t = pd.read_csv(TRAINING_CSV, usecols=["season", "player_id", "player_display_name", "any_votes",
                                           "vote_share", "mvp_winner"])
    v = t[t["any_votes"] == 1].copy()
    v["finish"] = v.groupby("season")["vote_share"].rank(ascending=False, method="first").astype(int)
    return v[["season", "player_id", "player_display_name", "vote_share", "finish", "mvp_winner"]]


def label_rows(rows: pd.DataFrame) -> pd.DataFrame:
    lab = labels()
    r = rows.merge(lab[["season", "player_id", "finish", "mvp_winner"]], on=["season", "player_id"], how="left")
    r["voter"] = r["finish"].notna()
    r["top3"] = r["finish"].le(3)
    r["winner"] = r["mvp_winner"].eq(1)
    r["phase"] = r["week"].map(lambda w: next(i for i, (lo, hi) in enumerate(PHASES) if w <= hi))
    return r


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild or not ROWS_CSV.exists():
        print("Replaying 2010-2025 with leave-one-season-out models...")
        replay_rows().to_csv(ROWS_CSV, index=False)
    rows = pd.read_csv(ROWS_CSV, dtype={"player_id": str})
    r = label_rows(rows)

    r["tier"] = r["rank"].map(tier_of)

    # Profile of eventual top-3 finishers (for the reel's "case for"), by position and phase
    t3 = r[r["top3"] & r["season"].isin(PROFILE)].copy()
    t3["total_ypg"] = t3["total_yards"] / t3["games"]
    t3["total_td_pg"] = t3["total_tds"] / t3["games"]
    t3["rush_ypg"] = t3["rush_yards"] / t3["games"]
    prof = t3.groupby(["position", "phase"])[["passer_rating", "td_int", "pass_ypg", "total_ypg", "total_td_pg",
                                              "rush_ypg", "win_pct"]].median().round(3)
    prof["n_player_weeks"] = t3.groupby(["position", "phase"]).size()
    prof.reset_index().to_csv(DATA_PROC / "frontrunner_profile.csv", index=False)

    md = report(r)
    out = ROOT_DIR / "docs" / "tier-backtest.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nWrote {out} and data/processed/frontrunner_profile.csv")


def report(r: pd.DataFrame) -> str:
    bands = ", ".join(f"{t.replace('_', ' ')} {lo}-{hi}" for t, (lo, hi) in TIER_RANKS.items())
    L = ["# Tier backtest", "",
         "Generated by `python -m scripts.tier_backtest`. In-season replays (Weeks 4+) of 2010-2025 through the live "
         "pipeline, each season scored by a model trained without it. Tiers are rank bands "
         f"({bands}) and **not a prediction**: they group whose numbers look most like past MVP vote-getters.", "",
         "Data limit: ranked five-place MVP ballots start in 2022. Before that most seasons have 1-4 vote-getters.", ""]

    # Capture: second half
    half = r[r["week"] >= HALF]
    L += ["", f"## Capture, Week {HALF} on (each season scored by a model trained without it)", "",
          "| Season | Winner | Winner in Conversation+ | Winner a Front Runner | Top-5 vote-getters in Conversation+ (player-weeks) |",
          "|---|---|---|---|---|"]
    misses = []
    for s in sorted(half["season"].unique()):
        h = half[half["season"] == s]
        w = h[h["winner"]]
        wname = w["player_name"].iloc[0] if len(w) else "(not on the board)"
        n_weeks = h["week"].nunique()
        w_conv = sum(at_least(t, "conversation") for t in w["tier"])
        w_fr = sum(at_least(t, "front_runner") for t in w["tier"])
        t5 = h[h["finish"].le(5)]
        t5_conv = sum(at_least(t, "conversation") for t in t5["tier"])
        L.append(f"| {s} | {wname} | {w_conv}/{n_weeks} | {w_fr}/{n_weeks} | {t5_conv}/{len(t5)} |")
        for _, row in t5[~t5["tier"].map(lambda t: at_least(t, "conversation"))].iterrows():
            misses.append((s, int(row["week"]), row["player_name"], int(row["finish"]), int(row["rank"]), row["tier"] or "none"))
        # vote-getters never on the board that week (eligibility) are missing rows, counted below
    L += ["", "Weeks a top-5 vote-getter was below In the Conversation (season, week, player, vote finish, board rank, tier):", ""]
    by_player: dict = {}
    for s, wk, name, fin, rk, t in misses:
        by_player.setdefault((s, name, fin), []).append(f"W{wk} No.{rk} {t}")
    for (s, name, fin), weeks in sorted(by_player.items()):
        L.append(f"- {s} {name} (finished {fin}): {', '.join(weeks)}")

    # 2025 scorecard
    lab = labels()
    top5 = lab[(lab["season"] == SCORECARD) & lab["finish"].le(5)].sort_values("finish")
    s25 = r[r["season"] == SCORECARD]
    weeks = sorted(s25["week"].unique())
    L += ["", f"## {SCORECARD} scorecard (held out): tier each week", "",
          "| Player (finish) | " + " | ".join(f"W{w}" for w in weeks) + " |", "|---|" + "---|" * len(weeks)]
    short = {"front_runner": "FR", "conversation": "IC", "bubble": "B", "": "-"}
    for _, p in top5.iterrows():
        cells = []
        for w in weeks:
            row = s25[(s25["week"] == w) & (s25["player_id"] == p["player_id"])]
            cells.append(f"{short[row['tier'].iloc[0]]} {int(row['rank'].iloc[0])}" if len(row) else "off")
        L.append(f"| {p['player_display_name']} ({int(p['finish'])}) | " + " | ".join(cells) + " |")
    L += ["", "FR = Front Runner, IC = In the Conversation, B = On the Bubble, - = below the bubble; the number is the board rank."]
    fr25 = s25[s25["tier"] == "front_runner"].groupby("week")["player_name"].apply(lambda x: ", ".join(x))
    L += ["", f"{SCORECARD} Front Runners by week:", ""] + [f"- W{w}: {n}" for w, n in fr25.items()]

    # Dark horses the rule would have flagged: how often it fires across all seasons, and 2025 in full
    fired, total, lines25 = 0, 0, []
    for s, g in r.groupby("season"):
        for w in sorted(g["week"].unique()):
            b = g[g["week"] == w].reset_index(drop=True)
            flag = dark_horses(b, b["tier"], g[g["week"] < w], int(w), overrides=())
            total += 1
            if flag.any():
                fired += 1
            if s == SCORECARD:
                if flag.any():
                    p = b[flag].iloc[0]
                    fin = f", finished {int(p['finish'])} in the vote" if pd.notna(p["finish"]) else ", no votes"
                    lines25.append(f"- W{int(w)}: {p['player_name']} (No. {int(p['rank'])}{fin})")
                else:
                    lines25.append(f"- W{int(w)}: none")
    L += ["", "## Dark horses (biggest score rise over 3 weeks among ranks 6-10, above the minimum rise in config)", "",
          f"Fired in {fired} of {total} replayed weeks across 2010-{SCORECARD}.", "", f"{SCORECARD}:", ""] + lines25
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
