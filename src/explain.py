"""
Why a player sits where he does on the board, from the model's own scoring: used by the reel's notable_outside
story ("Caleb Williams is still outside our top 10. Here's why.").

The board CSVs carry display stats only, so the scoring step also writes board_inputs_latest.csv (the board players'
raw season-to-date model inputs; predict_current.write_board_inputs). From those:
  - contributions(): each feature's share of his log-odds, coef * (x - mean) / scale (StandardScaler +
    LogisticRegression). Kept for the record; the features overlap heavily (passing yards, attempts, completions,
    EPA), so one feature's contribution isn't a reason on its own.
  - gap_drivers(): counterfactuals against the cutoff player (No. 10). Each one changes ONE thing about him to the
    cutoff's level (or, for availability, to all his team's games at his own rates) and measures how much of the
    log-odds gap it closes. The driver is the one that closes the most, if it's clear (config NOTABLE_MIN_SHARE,
    NOTABLE_MIN_LEAD). A quirk (the gap-closing change is LESS production, or more production lowers his score) is
    never a driver: the reel flags it instead of telling the story.

Found Dec 2026 (Week 14): 100 more passing yards on the same attempts (a better yards per attempt) lowers every QB's
score (passing_yards and td_int_ratio carry negative coefficients, collinearity with attempts/EPA), and one fewer INT
lowers it for a few QBs. Realistic production (yards with the attempts they take, TDs, rushing, receiving, EPA) never
does. Caleb Williams, No. 11: his TD rate matches No. 10's; all 13 games at his own rates would put him inside the
top 10, so the honest reason is the 3 missed games (the 17-game pace counts them as zeros).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from config import FEATURES, MODEL_TARGET, NOTABLE_MIN_LEAD, NOTABLE_MIN_SHARE, SEASON_GAMES, model_path
from src.features import add_derived_features, feature_matrix

INPUTS_FILE = "board_inputs_latest.csv"
# Season-to-date counting stats the model reads (the same list as predict_current.COUNTING_COLS)
COUNTING = ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions",
            "passing_epa", "rushing_yards", "rushing_tds", "rushing_epa",
            "receiving_yards", "receiving_tds", "receiving_epa"]
INPUT_COLS = ["player_id", "player_name", "team", "position", "games", "team_games", "win_pct", "passing_cpoe"] + COUNTING
TD_COLS = ["passing_tds", "rushing_tds", "receiving_tds"]
YARD_COLS = ["passing_yards", "rushing_yards", "receiving_yards"]
EPA_COLS = ["passing_epa", "rushing_epa", "receiving_epa"]


def load_inputs(outdir: Path) -> Optional[pd.DataFrame]:
    path = Path(outdir) / INPUTS_FILE
    return pd.read_csv(path, dtype={"player_id": str}) if path.exists() else None


def load_model(model=None):
    if model is not None:
        return model
    from joblib import load
    return load(model_path(MODEL_TARGET))


def _num(r: pd.Series, c: str) -> float:
    v = pd.to_numeric(r.get(c), errors="coerce")
    return 0.0 if pd.isna(v) else float(v)


def _X(rows: pd.DataFrame) -> pd.DataFrame:
    """The model matrix for raw season-to-date rows: projected to a SEASON_GAMES pace by team games, as on the
    board (predict_current.project_to_pace), then the derived features."""
    df = rows.copy()
    factor = SEASON_GAMES / pd.to_numeric(df["team_games"], errors="coerce")
    for c in COUNTING + ["games"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") * factor
    return feature_matrix(add_derived_features(df), FEATURES)


def logit(row: pd.Series, model) -> float:
    return float(model.decision_function(_X(row.to_frame().T))[0])


def contributions(row: pd.Series, model) -> pd.Series:
    """Each feature's term in his log-odds: coef * (x - mean) / scale. Sums to the logit minus the intercept."""
    scale, clf = model.steps[0][1], model.steps[-1][1]
    x = _X(row.to_frame().T).values[0]
    return pd.Series((x - scale.mean_) / scale.scale_ * clf.coef_[0], index=FEATURES)


# ── Counterfactuals: (name, label, fn(row, cutoff) -> (changed row, more_production) or None) ──────────────────
def _scaled(row: pd.Series, cols: List[str], factor: float) -> pd.Series:
    r = row.copy()
    for c in cols:
        r[c] = _num(r, c) * factor
    return r


def _per_game(r: pd.Series, cols: List[str]) -> float:
    g = _num(r, "games")
    return sum(_num(r, c) for c in cols) / g if g else 0.0


def cf_availability(row, cut):
    g, tg = _num(row, "games"), _num(row, "team_games")
    if not g or g >= tg:
        return None
    r = _scaled(row, COUNTING, tg / g)
    r["games"] = tg
    return r, True


def cf_rate(cols: List[str], extra: List[str] = ()) -> Callable:
    """His per-game total of `cols` at the cutoff's rate (extra columns, e.g. attempts with yards, scale along)."""
    def fn(row, cut):
        mine, theirs = _per_game(row, cols), _per_game(cut, cols)
        if mine <= 0 or theirs <= 0 or abs(theirs / mine - 1) < 0.01:
            return None
        f = theirs / mine
        return _scaled(row, list(cols) + list(extra), f), f > 1
    return fn


def cf_turnovers(row, cut):
    att, catt = _num(row, "attempts"), _num(cut, "attempts")
    if att <= 0 or catt <= 0:
        return None
    mine, theirs = _num(row, "passing_interceptions") / att, _num(cut, "passing_interceptions") / catt
    if abs(theirs - mine) < 1e-4:
        return None
    r = row.copy()
    r["passing_interceptions"] = theirs * att
    return r, theirs < mine                   # fewer interceptions is the better production


def cf_team(row, cut):
    a, b = _num(row, "win_pct"), _num(cut, "win_pct")
    if abs(a - b) < 1e-3:
        return None
    r = row.copy()
    r["win_pct"] = b
    return r, b > a


COUNTERFACTUALS = [
    ("availability", "games played", cf_availability),
    ("touchdowns", "touchdown rate", cf_rate(TD_COLS)),
    ("yardage", "yards a game", cf_rate(YARD_COLS, ["attempts", "completions"])),
    ("turnovers", "interception rate", cf_turnovers),
    ("efficiency", "EPA a game", cf_rate(EPA_COLS)),
    ("team", "team record", cf_team),
]


def gap_drivers(row: pd.Series, cutoff: pd.Series, model=None) -> dict:
    """Why `row` scores below `cutoff`. Returns {gap, base, cutoff_logit, contributions, contribution_gap, options
    [{name, label, closes (share of the gap), better (more production), logit}], driver, status, why}. status:
    'clear' (the driver closes >= NOTABLE_MIN_SHARE of the gap and >= NOTABLE_MIN_LEAD x the runner-up), 'unclear',
    'quirk' (the change that closes the most is less production) or 'ahead' (he doesn't score below the cutoff)."""
    model = load_model(model)
    base, top = logit(row, model), logit(cutoff, model)
    gap = top - base
    c_me, c_cut = contributions(row, model), contributions(cutoff, model)
    out = {"gap": gap, "base": base, "cutoff_logit": top, "contributions": c_me.round(3).to_dict(),
           "contribution_gap": (c_me - c_cut).round(3).sort_values().to_dict(), "options": [], "driver": None}
    if gap <= 0:
        return {**out, "status": "ahead", "why": "he doesn't score below the cutoff"}
    for name, label, fn in COUNTERFACTUALS:
        res = fn(row, cutoff)
        if res is None:
            continue
        changed, better = res
        lg = logit(changed, model)
        out["options"].append({"name": name, "label": label, "closes": (lg - base) / gap, "better": bool(better),
                               "logit": lg, "passes_cutoff": lg > top})
    opts = sorted(out["options"], key=lambda o: -o["closes"])
    out["options"] = opts
    # More production that lowers his score: recorded; a quirk if it's what would close the gap
    out["quirks"] = [o["name"] for o in opts if o["better"] and o["closes"] < -0.1]
    if not opts or opts[0]["closes"] <= 0:
        return {**out, "status": "unclear", "why": "no single change closes any of the gap"}
    best = opts[0]
    if not best["better"]:
        return {**out, "status": "quirk", "driver": best["name"],
                "why": f"the change that closes most of the gap is LESS production ({best['label']} at the cutoff's "
                       f"level closes {best['closes']:.0%}): a model quirk, not a reason"}
    second = opts[1]["closes"] if len(opts) > 1 else 0.0
    if best["closes"] < NOTABLE_MIN_SHARE or (second > 0 and best["closes"] < NOTABLE_MIN_LEAD * second):
        return {**out, "status": "unclear", "driver": best["name"],
                "why": f"no clear reason: {best['label']} closes {best['closes']:.0%} of the gap"
                       + (f", {opts[1]['label']} {second:.0%}" if len(opts) > 1 else "")}
    return {**out, "status": "clear", "driver": best["name"],
            "why": f"{best['label']} closes {best['closes']:.0%} of the gap" + (f" (next: {opts[1]['label']} "
                   f"{second:.0%})" if len(opts) > 1 else "")}


def reason_text(row: pd.Series, cutoff: pd.Series, d: dict) -> tuple:
    """(the reason in plain words for the script's STORY NOTE, a line on what NOT to give as the reason, Proof cards)."""
    name, team = str(row["player_name"]), str(row["team"])
    g, tg = int(_num(row, "games")), int(_num(row, "team_games"))
    cut_name = str(cutoff["player_name"])
    best = d["options"][0]
    td_me, td_cut = _per_game(row, TD_COLS), _per_game(cutoff, TD_COLS)
    yd_me, yd_cut = _per_game(row, YARD_COLS), _per_game(cutoff, YARD_COLS)
    tds = int(sum(_num(row, c) for c in TD_COLS))
    if d["driver"] == "availability":
        where = "inside our top 10" if best["passes_cutoff"] else "much closer to our top 10"
        reason = (f"he's played {g} of {team}'s {tg} games, and our board projects every player to a 17-game pace by "
                  f"his team's games, so the {tg - g} missed games count as zeros. At his own per-game rates over all "
                  f"{tg} games he'd be {where}.")
        avoid = (f"Don't give a season total (his {tds} touchdowns, his yards) as the reason: the totals are lower "
                 f"because of the missed games" + (f", and his touchdown rate ({td_me:.1f} a game) is the same as "
                 f"No. 10 {cut_name}'s ({td_cut:.1f})." if td_cut and abs(td_me / td_cut - 1) < 0.05 else "."))
        cards = [("Games played", f"{g} of {tg}"), ("Total TDs a game", f"{td_me:.1f}"), ("Total yards a game", f"{yd_me:.0f}")]
        return reason, avoid, cards
    epa_me, epa_cut = _per_game(row, EPA_COLS), _per_game(cutoff, EPA_COLS)

    def record(r):
        tg_, w = int(_num(r, "team_games")), _num(r, "win_pct")
        wins = int(round(w * tg_))
        return f"{wins}-{tg_ - wins}"

    games_card = ("Games played", f"{g} of {tg}")
    by = {
        "touchdowns": (f"his touchdown rate: {td_me:.1f} a game, against {td_cut:.1f} for No. 10 {cut_name}.",
                       [("Total TDs a game", f"{td_me:.1f} vs {td_cut:.1f}"), ("Total TDs", f"{tds}"), games_card]),
        "yardage": (f"his yards a game: {yd_me:.0f}, against {yd_cut:.0f} for No. 10 {cut_name}.",
                    [("Total yards a game", f"{yd_me:.0f} vs {yd_cut:.0f}"), ("Total TDs", f"{tds}"), games_card]),
        "turnovers": (f"his interceptions: {int(_num(row, 'passing_interceptions'))} on {int(_num(row, 'attempts'))} "
                      f"attempts, more often than No. 10 {cut_name} ({int(_num(cutoff, 'passing_interceptions'))} on "
                      f"{int(_num(cutoff, 'attempts'))}).",
                      [("Interceptions", f"{int(_num(row, 'passing_interceptions'))}"), ("Total TDs", f"{tds}"), games_card]),
        "efficiency": (f"how much each of his plays adds: our model's expected-points measure has him at {epa_me:.1f} "
                       f"a game, against {epa_cut:.1f} for No. 10 {cut_name}. Say it in plain words (how much his "
                       "plays add, play by play), never 'EPA'.",
                       [("Points added a game", f"{epa_me:.1f} vs {epa_cut:.1f}"), ("Total TDs", f"{tds}"),
                        ("Total yards a game", f"{yd_me:.0f}")]),
        "team": (f"his team's record: {team} is {record(row)}, against {record(cutoff)} for No. 10 {cut_name}'s team.",
                 [(f"{team} record", record(row)), ("Total TDs", f"{tds}"), games_card]),
    }
    reason, cards = by.get(d["driver"], ("", [games_card]))
    return reason, "", cards


def notable_names(season: int, hand: List[str], votes_csv: Path, winners_csv: Path, top: int) -> Dict[str, str]:
    """{player name: why he's notable}: last season's MVP and top `top` vote-getters, then the hand list
    (config.NOTABLE_PLAYERS). Order: last season's winner first, then the voting order, then the hand list."""
    out: Dict[str, str] = {}
    last = season - 1
    if Path(winners_csv).exists():
        w = pd.read_csv(winners_csv)
        for n in w[w["season"] == last]["player_name"]:
            out[str(n)] = f"the {last} MVP"
    if Path(votes_csv).exists():
        v = pd.read_csv(votes_csv)
        for _, r in v[(v["season"] == last) & (v["vote_rank"] <= top)].sort_values("vote_rank").iterrows():
            out.setdefault(str(r["player_name"]), f"No. {int(r['vote_rank'])} in the {last} MVP voting")
    for n in hand:
        out.setdefault(str(n), "a player fans expect in the MVP conversation")
    return out
