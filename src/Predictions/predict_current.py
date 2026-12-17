"""
Score the live NFL season and write the weekly MVP board.

Pipeline
1. Weekly regular-season stats (nflreadpy) → season-to-date totals per player.
   passing_cpoe is an attempt-weighted mean across weeks, not a sum.
2. Team record from played regular-season games only.
3. Eligibility: QB/RB/WR who played ≥ MIN_TEAM_GAME_SHARE of his team's games
   (works from Week 1 and survives byes, unlike a fixed games floor).
4. Counting stats (incl. games) projected to a SEASON_GAMES pace before scoring —
   the model was trained on full seasons; raw partial totals collapse it.
5. Score with config.MODEL_TARGET and rank. No probability is displayed: with
   pace-projected stats the top-10 scores all sit at 0.99+, so any % shown
   (share of total ≈ 10% each) carried no information. model_score is the raw output.

Outputs (predictions/{year}/)
  top10_mvp_latest.csv       ← Google Sheet import
  top10_mvp_{ts}.csv         ← archive (ARCHIVES_TO_KEEP most recent kept)
  board_mvp_latest.csv       ← BOARD_DEPTH-deep board, same columns (+ archives); + chips, why_blurb after chips run
  .prev_board_mvp.csv        ← previous week's BOARD_DEPTH board; drives rank_delta / movement
  chip_data/, graphics/      ← chips, rendered board + bubble PNGs, caption (see src/publish/)
  reel/                      ← weekly reel: MP4 (not committed), narration script, meta (render_reel.py)
predictions/nfl_candidates.csv ← headshot candidates fetched by stinger-assets

Run:
    python -m src.Predictions.predict_current
    python -m src.Predictions.predict_current --season 2025 --through-week 4   # replay
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
import nflreadpy as nfl

from config import (
    CURRENT_YEAR, FEATURES, MODEL_TARGET, model_path, PREDICTIONS, CANDIDATES_CSV,
    SEASON_GAMES, MIN_TEAM_GAME_SHARE, BOARD_POSITIONS, TOP_N, BOARD_DEPTH, CANDIDATE_POOL,
    ARCHIVES_TO_KEEP, CHECKS_DIRNAME, EXCLUDE_PLAYERS,
)
from src.checks.exclusions import ExclusionLog
from src.features import add_derived_features, feature_matrix


# Season totals that scale with games played. Rates (passing_cpoe, win_pct) are not projected.
COUNTING_COLS = [
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
    "passing_epa", "rushing_yards", "rushing_tds", "rushing_epa",
    "receiving_yards", "receiving_tds", "receiving_epa",
]

# Trailing columns of board_mvp_latest.csv only (after chips, why_blurb): src/tiers.py. model_logit is internal
# (tiers' dark-horse rule, the reel's closeness); it's never shown.
TIER_COLS = ["tier", "dark_horse", "model_logit"]

# Columns written to top10_mvp_latest.csv, in order (the Sheet import contract).
# board_mvp_latest.csv uses the same columns.
BOARD_COLS = [
    "player_key", "rank", "rank_delta", "movement", "player_name", "team", "position",
    "model_score",
    "games", "team_games", "win_pct", "passer_rating", "total_tds", "td_int",
    "total_yards", "pass_ypg", "rush_yards",
    "season", "through_week", "updated_utc", "player_id",
]


# ------------------------
# Keys
# ------------------------
def _headshot_key(name: str, team: str) -> str:
    """firstname_lastname_team slug for stinger-assets headshots.
    Must match safe_filename(f"{name} {team}") in sync_espn_headshots.py:
    accents stripped, apostrophes and periods dropped, hyphens split.
    e.g. 'C.J. Stroud', 'HOU' → 'cj_stroud_hou'; "Ja'Marr Chase", 'CIN' → 'jamarr_chase_cin'
    """
    n = unicodedata.normalize("NFKD", f"{name} {team}")
    n = "".join(ch for ch in n if not unicodedata.combining(ch)).lower()
    n = n.replace("'", "").replace(".", "").replace("-", " ")
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", n)).strip("_")


# ------------------------
# Data
# ------------------------
def load_weekly(season: int, through_week: int | None) -> pd.DataFrame:
    w = nfl.load_player_stats([season]).to_pandas()
    w = w[w["season_type"] == "REG"]
    if through_week is not None:
        w = w[w["week"] <= through_week]
    return w


def team_results(season: int, through_week: int | None) -> pd.DataFrame:
    """One row per team per played regular-season game: team, week, win (ties count as non-wins)."""
    sched = nfl.load_schedules([season]).to_pandas()
    played = sched[(sched["game_type"] == "REG")
                   & sched["home_score"].notna() & sched["away_score"].notna()]
    if through_week is not None:
        played = played[played["week"] <= through_week]
    return pd.concat([
        pd.DataFrame({"team": played["home_team"], "week": played["week"],
                      "win": (played["home_score"] > played["away_score"]).astype(int)}),
        pd.DataFrame({"team": played["away_team"], "week": played["week"],
                      "win": (played["away_score"] > played["home_score"]).astype(int)}),
    ], ignore_index=True)


def team_records(season: int, through_week: int | None) -> pd.DataFrame:
    rec = team_results(season, through_week).groupby("team") \
        .agg(team_games=("win", "size"), wins=("win", "sum")).reset_index()
    rec["win_pct"] = rec["wins"] / rec["team_games"]
    return rec


def player_records(weekly: pd.DataFrame, results: pd.DataFrame, week: int) -> pd.DataFrame:
    """team_games, wins and win_pct per player from the teams he was on, stint by stint.

    A stint is a run of weeks with one team: the first starts at week 1, each later one the week after the
    previous stint's last game, and the last runs through `week`. A player who never changed teams gets his
    team's full record (the same as team_records). One traded mid-season gets his old team's games and
    results for his weeks there and his new team's after, instead of the new team's record for the whole
    season (2026: Cousins, 9 games with LV then MIN, had been credited with MIN's 7-2 and paced on its 9 games).
    """
    stints = []
    for pid, g in weekly.sort_values("week")[["player_id", "week", "team"]].groupby("player_id"):
        runs: list = []
        for team, wk in zip(g["team"], g["week"]):
            if runs and runs[-1][0] == team:
                runs[-1][2] = wk
            else:
                runs.append([team, wk, wk])
        start = 1
        for i, (team, _, last) in enumerate(runs):
            stints.append((pid, team, start, week if i == len(runs) - 1 else last))
            start = last + 1
    s = pd.DataFrame(stints, columns=["player_id", "team", "start", "end"]).merge(results, on="team")
    s = s[s["week"].between(s["start"], s["end"])]
    rec = s.groupby("player_id").agg(team_games=("win", "size"), wins=("win", "sum")).reset_index()
    rec["win_pct"] = rec["wins"] / rec["team_games"]
    return rec


def season_to_date(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per player: summed counting stats, games, attempt-weighted CPOE,
    and the team he most recently played for."""
    w = weekly.sort_values("week")
    w = w.assign(_cpoe_x_att=w["passing_cpoe"] * w["attempts"],
                 _cpoe_att=w["attempts"].where(w["passing_cpoe"].notna(), 0))
    g = w.groupby("player_id")
    out = g[COUNTING_COLS + ["_cpoe_x_att", "_cpoe_att"]].sum(min_count=1)
    out["games"] = g["game_id"].nunique()
    last = g[["player_display_name", "position", "team", "headshot_url"]].last()
    out = last.join(out).reset_index()
    out["passing_cpoe"] = out["_cpoe_x_att"] / out["_cpoe_att"].replace(0, np.nan)
    return out.drop(columns=["_cpoe_x_att", "_cpoe_att"])


def project_to_pace(df: pd.DataFrame) -> pd.DataFrame:
    """Scale counting stats and games to a SEASON_GAMES pace by team games played."""
    df = df.copy()
    factor = SEASON_GAMES / df["team_games"]
    for c in COUNTING_COLS + ["games"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") * factor
    return df


def passer_rating(df: pd.DataFrame) -> pd.Series:
    att = pd.to_numeric(df["attempts"], errors="coerce").replace(0, np.nan)
    comp, yds, tds, ints = (pd.to_numeric(df[c], errors="coerce").fillna(0) for c in
                            ("completions", "passing_yards", "passing_tds", "passing_interceptions"))
    parts = [((comp / att) - 0.3) * 5, ((yds / att) - 3.0) * 0.25,
             (tds / att) * 20.0, 2.375 - ((ints / att) * 25.0)]
    return (sum(p.clip(0.0, 2.375) for p in parts) / 6.0 * 100.0).round(1)


# ------------------------
# Board
# ------------------------
def feed_fingerprint(weekly: pd.DataFrame, totals: pd.DataFrame) -> dict:
    """What the freshness check compares between runs: rows, games per week, a hash of season-to-date totals."""
    cols = ["player_id", "games"] + COUNTING_COLS
    t = totals[cols].sort_values("player_id").round(4)
    return {"rows": int(len(weekly)),
            "players": int(totals["player_id"].nunique()),
            "games_by_week": {str(int(k)): int(v) for k, v in weekly.groupby("week")["game_id"].nunique().items()},
            "stats_sha256": hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()}


def build_board(season: int, through_week: int | None = None, log: ExclusionLog | None = None,
                info: dict | None = None, model=None) -> tuple[pd.DataFrame, int]:
    """All eligible QB/RB/WR, scored and ranked. Returns (board, through_week).
    Every player dropped on the way is recorded in `log` (src/checks/exclusions.py), with the rule;
    `info` gets the feed fingerprint for the freshness check. `model` defaults to the shipped
    models/nfl_mvp_{MODEL_TARGET}.joblib; scripts/tier_backtest.py passes leave-one-season-out models."""
    log = log if log is not None else ExclusionLog()
    weekly = load_weekly(season, through_week)
    if weekly.empty:
        return pd.DataFrame(), 0
    week = int(weekly["week"].max())

    # Rows without a player: nflverse has one empty placeholder row a week (no stats); anything else is a feed bug
    no_id = weekly["player_id"].isna()
    empty = weekly[COUNTING_COLS].fillna(0).eq(0).all(axis=1)
    log.drop(weekly[no_id], ~empty[no_id], "empty_feed_row", "weekly row with no player_id and no stats", None,
             configured=True)
    log.drop(weekly[no_id], empty[no_id], "missing_player_id", "weekly row has stats but no player_id", None,
             configured=False)
    weekly = weekly[~no_id]

    # Record and team games by stint, so a traded player isn't given his new team's season (player_records)
    totals = season_to_date(weekly)
    if info is not None:
        info.update(feed_fingerprint(weekly, totals))
    players = totals.merge(player_records(weekly, team_results(season, week), week), on="player_id", how="left")
    players = log.drop(players, players["position"].notna(), "missing_position", "position blank in the feed",
                       None, configured=False)
    players = log.drop(players, players["position"].isin(BOARD_POSITIONS), "position", "BOARD_POSITIONS",
                       "/".join(BOARD_POSITIONS))
    players = log.drop(players, ~players["player_id"].isin(list(EXCLUDE_PLAYERS)), "manual", "EXCLUDE_PLAYERS")
    players = log.drop(players, players["team_games"].notna(), "team_record_join_miss",
                       "no team record from player_records (team/schedule join)", None, configured=False)
    players = log.drop(players, players["team_games"].gt(0), "zero_team_games", "team_games is 0", None,
                       configured=False)
    players = log.drop(players, players["games"] / players["team_games"] >= MIN_TEAM_GAME_SHARE,
                       "min_team_game_share", "MIN_TEAM_GAME_SHARE", MIN_TEAM_GAME_SHARE)
    if players.empty:
        return pd.DataFrame(), week

    scored = add_derived_features(project_to_pace(players))
    model = model if model is not None else load(model_path(MODEL_TARGET))
    X = feature_matrix(scored, FEATURES)
    # model_logit: the same score as log-odds (decision_function), unrounded. The probabilities pile up at 0.99+,
    # so tiers (src/tiers.py) and closeness use the logit; neither is ever shown as a number.
    players = players.assign(model_score=model.predict_proba(X)[:, 1], model_logit=model.decision_function(X))

    # Display stats are actual season-to-date values, not the pace projection.
    actual = add_derived_features(players)
    is_qb = actual["position"] == "QB"
    players["passer_rating"] = passer_rating(actual).where(is_qb)
    players["td_int"] = actual["td_int_ratio"].round(2).where(is_qb)
    players["pass_ypg"] = actual["pass_ypg"].round(1).where(is_qb)
    players["rush_yards"] = actual["rushing_yards"].fillna(0).astype(int)
    players["total_yards"] = actual[["passing_yards", "rushing_yards", "receiving_yards"]].fillna(0).sum(axis=1).astype(int)
    players["total_tds"] = actual[["passing_tds", "rushing_tds", "receiving_tds"]].fillna(0).sum(axis=1).astype(int)
    players["win_pct"] = players["win_pct"].round(3)
    players["games"] = players["games"].astype(int)
    players["team_games"] = players["team_games"].astype(int)

    board = players.rename(columns={"player_display_name": "player_name"})
    board = board.sort_values("model_score", ascending=False).reset_index(drop=True)
    board["rank"] = board.index + 1
    board["player_key"] = [_headshot_key(n, t) for n, t in zip(board["player_name"], board["team"])]
    board["season"] = season
    board["through_week"] = week
    return board, week


def add_movement(top: pd.DataFrame, prev_path: Path, legacy_prev: Path | None = None) -> pd.DataFrame:
    """rank_delta: +up / -down vs last week ("" if NEW); movement: ↑3 / ↓2 / – / NEW.
    Falls back to legacy_prev (the old 10-row snapshot) until the first new one is rolled;
    players outside that old top 10 show NEW for that one week."""
    top = top.copy()
    prev = {}
    src = prev_path if prev_path.exists() else legacy_prev
    if src is not None and src.exists():
        p = pd.read_csv(src)
        prev = dict(zip(p["player_id"].astype(str), p["rank"].astype(int)))
    deltas, moves = [], []
    for pid, rank in zip(top["player_id"].astype(str), top["rank"]):
        if pid not in prev:
            deltas.append(""); moves.append("NEW")
        else:
            d = prev[pid] - int(rank)
            deltas.append(d)
            moves.append(f"↑{d}" if d > 0 else (f"↓{abs(d)}" if d < 0 else "–"))
    top["rank_delta"] = deltas
    top["movement"] = moves
    return top


def roll_prev_snapshot(latest_path: Path, prev_path: Path, week: int) -> bool:
    """The movement baseline is the last board from an EARLIER week, so a
    same-week rerun (manual dispatch, a fix) doesn't reset movement to '–'.
    Returns True if the snapshot was rolled."""
    if not latest_path.exists():
        return False
    latest = pd.read_csv(latest_path)
    if "through_week" in latest.columns and len(latest) and int(latest["through_week"].iloc[0]) < week:
        latest[["player_id", "player_key", "rank", "through_week"]].to_csv(prev_path, index=False)
        return True
    return False


def add_tiers(deep: pd.DataFrame, outdir: Path, week: int) -> pd.DataFrame:
    """tier (rank bands, config.TIER_RANKS), dark_horse (src/tiers.dark_horses) and model_logit, as the board's
    trailing columns. Dark horses compare with this season's weekly boards (board_mvp_wkNN.csv) in outdir; boards
    from before model_logit existed fall back to the log-odds of their 6-decimal model_score."""
    from src.publish.reel_story import load_history
    from src.tiers import assign_tiers, dark_horses
    deep = deep.copy()
    deep["model_logit"] = deep["model_logit"].round(4)
    deep["tier"] = assign_tiers(deep)
    hist = load_history(outdir, week)
    if not hist.empty:
        p = hist["model_score"].clip(upper=1 - 5e-7)
        fallback = np.log(p / (1 - p))
        hist["model_logit"] = hist["model_logit"].fillna(fallback) if "model_logit" in hist.columns else fallback
    deep["dark_horse"] = dark_horses(deep, deep["tier"], hist, week)
    return deep


def write_board_inputs(board: pd.DataFrame, outdir: Path) -> Path:
    """The board players' raw season-to-date model inputs (src/explain.py: the reel's notable_outside reason
    rescores them). Same players and order as board_mvp_latest.csv; actual totals, not the pace projection."""
    from src.explain import INPUT_COLS, INPUTS_FILE
    path = Path(outdir) / INPUTS_FILE
    board.head(BOARD_DEPTH).reindex(columns=INPUT_COLS).to_csv(path, index=False)
    return path


def write_candidates(board: pd.DataFrame, path: Path) -> None:
    pool = board.head(CANDIDATE_POOL)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sport": "NFL", "player_name": pool["player_name"],
                  "team": pool["team"], "player_key": pool["player_key"]}) \
      .drop_duplicates("player_key").to_csv(path, index=False)
    print(f"Headshot candidates -> {path} ({len(pool)} players)")


# ------------------------
# Main
# ------------------------
def write_check_inputs(outdir: Path, board: pd.DataFrame, log: ExclusionLog, info: dict, season: int,
                       week: int, updated_utc: str, replay: bool) -> None:
    """checks/: pool_latest.csv (every eligible player, ranked), exclusions_latest.csv, inputs_latest.json.
    inputs_latest.json keeps the previous run's fingerprint (`previous_run`) for the unchanged-data check."""
    cdir = outdir / CHECKS_DIRNAME
    cdir.mkdir(parents=True, exist_ok=True)
    board[["rank", "player_id", "player_name", "team", "position", "games", "team_games", "model_score"]] \
        .to_csv(cdir / "pool_latest.csv", index=False)
    excl = log.frame()
    excl.to_csv(cdir / "exclusions_latest.csv", index=False)
    path = cdir / "inputs_latest.json"
    previous = None
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        previous = {k: old.get(k) for k in ("through_week", "stats_sha256", "rows", "updated_utc")}
    data = {"season": season, "through_week": week, "updated_utc": updated_utc, "replay": replay,
            **info, "previous_run": previous}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    counts = excl.groupby("reason").size().sort_values(ascending=False) if len(excl) else pd.Series(dtype=int)
    print(f"Exclusions -> {cdir / 'exclusions_latest.csv'}: "
          + (", ".join(f"{r} {n}" for r, n in counts.items()) or "none"))


def run_board_checks(outdir: Path) -> None:
    """Local one-process run: the same checks the workflow runs as its own step. FAIL stops before publishing."""
    from src.checks import run_checks
    report = run_checks.run(outdir)
    print()
    print((outdir / CHECKS_DIRNAME / "checks_latest.md").read_text(encoding="utf-8"))
    if report["status"] == "FAIL":
        raise SystemExit("Board checks FAILED: not publishing. Fix the cause, or --skip-checks for a local replay.")


def run(season: int = CURRENT_YEAR, through_week: int | None = None,
        outdir: Path | None = None, publish: bool = True, reel: bool = True, checks: bool = True) -> Path:
    """Score and write the board. With publish, run the board checks (unless checks=False), then publish."""
    default_out = PREDICTIONS / str(season)
    outdir = Path(outdir or default_out)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Scoring {season} (model: {MODEL_TARGET})...")
    log, info = ExclusionLog(), {}
    board, week = build_board(season, through_week, log, info)
    if board.empty:
        # Fail loudly — never overwrite the last good board with an empty one.
        raise SystemExit(f"ERROR: empty MVP board for {season} through week {week} — "
                         f"no eligible {'/'.join(BOARD_POSITIONS)} found.")

    deep = board.head(BOARD_DEPTH).copy()
    deep["model_score"] = deep["model_score"].round(6)
    deep["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

    latest = outdir / "top10_mvp_latest.csv"
    board_latest = outdir / "board_mvp_latest.csv"
    prev = outdir / ".prev_board_mvp.csv"
    legacy_prev = outdir / ".prev_top10_mvp.csv"
    # Before the first 30-deep board exists, roll from the old top-10 file.
    if roll_prev_snapshot(board_latest if board_latest.exists() else latest, prev, week):
        legacy_prev.unlink(missing_ok=True)
    deep = add_tiers(add_movement(deep, prev, legacy_prev), outdir, week)[BOARD_COLS + TIER_COLS]
    top = deep.head(TOP_N)[BOARD_COLS]          # the legacy Sheet's contract: BOARD_COLS only

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    for df, stem, path in ((top, "top10_mvp", latest), (deep, "board_mvp", board_latest)):
        df.to_csv(path, index=False)
        df.to_csv(outdir / f"{stem}_{ts}.csv", index=False)
        for old in sorted(outdir.glob(f"{stem}_2*.csv"))[:-ARCHIVES_TO_KEEP]:
            old.unlink()

    print(f"\n=== {season} NFL MVP — through Week {week} ===")
    show = ["rank", "movement", "player_name", "team", "position",
            "games", "team_games", "win_pct", "passer_rating", "total_tds", "total_yards"]
    print(top[show].to_string(index=False))
    print(f"\nSaved -> {latest}")
    print(f"Saved -> {board_latest} ({len(deep)} deep)")
    print(f"Saved -> {write_board_inputs(board, outdir)}")
    write_check_inputs(outdir, board, log, info, season, week, deep["updated_utc"].iloc[0],
                       replay=through_week is not None)

    if publish:
        if checks:
            run_board_checks(outdir)
        else:
            print("  [WARN] --skip-checks: board checks skipped (local replays only).")
        publish_stage(outdir, season, deep, reel)
    return latest


def publish_stage(outdir: Path, season: int, deep: pd.DataFrame, reel: bool) -> None:
    """Candidates, chips, graphics, caption and (unless reel=False) the reel, for a checked board."""
    default_out = PREDICTIONS / str(season)
    # A replay/dry run into another folder must not overwrite the live candidates feed.
    candidates = CANDIDATES_CSV if outdir.resolve() == default_out.resolve() else outdir / CANDIDATES_CSV.name
    week = int(deep["through_week"].iloc[0])
    write_candidates(deep, candidates)
    publish_outputs(deep, outdir, season, week)
    if reel:
        # The reel is extra: a failure here must never cost the board, slides or caption.
        # CI passes --no-reel and renders it as its own step, after missing headshots are fetched.
        try:
            from src.publish.render_reel import make_reel
            make_reel(outdir)
        except Exception as e:
            print(f"  [WARN] Reel failed: {e}")


def publish_only(season: int = CURRENT_YEAR, outdir: Path | None = None, reel: bool = True,
                 checks: bool = True) -> None:
    """The workflow's publish step: publish the board `--no-publish` wrote, once its checks passed."""
    outdir = Path(outdir or PREDICTIONS / str(season))
    if checks:
        from src.checks.run_checks import gate
        g = gate(outdir)
        if g.status == "FAIL":
            raise SystemExit("ERROR: not publishing. " + " ".join(m["text"] for m in g.messages))
    saved = pd.read_csv(outdir / "board_mvp_latest.csv", dtype={"player_id": str})
    deep = saved[BOARD_COLS + [c for c in TIER_COLS if c in saved.columns]]
    print(f"Publishing {season} Week {int(deep['through_week'].iloc[0])} ({len(deep)} deep) from {outdir}")
    publish_stage(outdir, season, deep, reel)


def publish_outputs(deep: pd.DataFrame, outdir: Path, season: int, week: int) -> None:
    """Chips + bubble Whys (needs ANTHROPIC_API_KEY) → board and bubble graphics →
    carousel caption (needs key). `deep` is the BOARD_DEPTH board."""
    from src.publish.generate_chips import generate_chips
    from src.publish.render_graphics import render_board, render_bubble_graphic
    from src.publish.generate_captions import generate_caption_file

    gfx = outdir / "graphics"
    chip_df = generate_chips(deep, outdir)
    # The website's NFL page reads the board straight from GitHub, so it carries the chips and Whys too
    whys = dict(zip(chip_df["player_key"], chip_df["Why"]))
    chips = dict(zip(chip_df["player_key"], chip_df["Chip"].fillna("")))
    out = deep.assign(chips=deep["player_key"].map(chips).fillna(""),
                      why_blurb=deep["player_key"].map(whys).fillna(""))
    out[BOARD_COLS + ["chips", "why_blurb"] + [c for c in TIER_COLS if c in out.columns]].to_csv(
        outdir / "board_mvp_latest.csv", index=False)
    render_board(deep, chip_df, gfx, season, week)
    # The bubble slide is secondary: a failure there must not cost the main board's caption.
    try:
        render_bubble_graphic(deep, chip_df, gfx, season, week)
    except Exception as e:
        print(f"  [WARN] Bubble graphic failed: {e}")
    generate_caption_file(deep, chip_df, gfx, season, week)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # ↑/↓ arrows on a cp1252 console
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=CURRENT_YEAR)
    parser.add_argument("--through-week", type=int, default=None,
                        help="replay the board as of this week (default: all played weeks)")
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--no-publish", action="store_true",
                        help="skip candidates, chips, graphic, captions and the reel")
    parser.add_argument("--no-reel", action="store_true",
                        help="skip the weekly reel (CI renders it as a separate step)")
    parser.add_argument("--publish-only", action="store_true",
                        help="publish the board already written (by --no-publish), once its checks passed")
    parser.add_argument("--skip-checks", action="store_true",
                        help="LOCAL REPLAYS ONLY: skip the board checks and the publish gate")
    args = parser.parse_args()
    if args.publish_only:
        publish_only(args.season, args.outdir, reel=not args.no_reel, checks=not args.skip_checks)
    else:
        run(args.season, args.through_week, args.outdir, publish=not args.no_publish, reel=not args.no_reel,
            checks=not args.skip_checks)


if __name__ == "__main__":
    main()
