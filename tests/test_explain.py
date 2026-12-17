"""src/explain.py: score contributions and gap counterfactuals (notable_outside). Run: python -m pytest tests/"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from config import FEATURES
from src.explain import COUNTING, contributions, gap_drivers, logit, notable_names, reason_text


def qb(**kw):
    base = {"player_id": "x", "player_name": "Test Passer", "team": "CHI", "position": "QB", "games": 13,
            "team_games": 13, "win_pct": 0.7, "passing_cpoe": 2.0, "attempts": 400, "completions": 270,
            "passing_yards": 3100, "passing_tds": 22, "passing_interceptions": 8, "passing_epa": 50.0,
            "rushing_yards": 150, "rushing_tds": 2, "rushing_epa": 2.0, "receiving_yards": 0, "receiving_tds": 0,
            "receiving_epa": 0.0}
    base.update(kw)
    return pd.Series(base)


def at_rate(r: pd.Series, games: int) -> pd.Series:
    """The same player at the same per-game rates over fewer games."""
    out = r.copy()
    for c in COUNTING:
        out[c] = r[c] * games / r["games"]
    out["games"] = games
    return out


def test_missed_games_is_the_clear_reason():
    # Same per-game rates as the cutoff, three games fewer: availability closes the whole gap
    cutoff = qb(player_name="Cutoff Passer")
    me = at_rate(qb(), 10)
    d = gap_drivers(me, cutoff)
    assert d["status"] == "clear" and d["driver"] == "availability", d["why"]
    assert d["options"][0]["closes"] >= 0.95 and d["options"][0]["passes_cutoff"] is False
    reason, avoid, cards = reason_text(me, cutoff, d)
    assert "10 of CHI's 13 games" in reason and "count as zeros" in reason
    assert "touchdown rate" in avoid and cards[0] == ("Games played", "10 of 13")


def test_contributions_sum_to_the_logit():
    from src.explain import load_model
    m = load_model()
    r = qb()
    assert abs(contributions(r, m).sum() + m.steps[-1][1].intercept_[0] - logit(r, m)) < 1e-6


def _fake(coefs: dict):
    """A stand-in pipeline: logit = sum(coef * feature) (no scaling)."""
    w = np.array([coefs.get(f, 0.0) for f in FEATURES])
    return SimpleNamespace(
        steps=[("scale", SimpleNamespace(mean_=np.zeros(len(FEATURES)), scale_=np.ones(len(FEATURES)))),
               ("clf", SimpleNamespace(coef_=np.array([w])))],
        decision_function=lambda X: X.values @ w)


def test_more_production_lowering_the_score_is_a_quirk():
    # A model that punishes yards: the only thing that closes the gap is LESS yardage -> quirk, never a story
    m = _fake({"passing_yards": -0.01})
    d = gap_drivers(qb(passing_yards=3400, attempts=430, completions=290), qb(player_name="Cutoff"), m)
    assert d["status"] == "quirk" and d["driver"] == "yardage", d


def test_no_single_reason_is_unclear():
    # Two equal reasons (TD rate and team record), neither leads by NOTABLE_MIN_LEAD. The TD counterfactual scales
    # his 19 total TDs to the cutoff's 24 (passing 17 -> 21.47), projected x17/13 by the pace step.
    td_close = 0.1 * (17 * 24 / 19 - 17) * 17 / 13
    m = _fake({"passing_tds": 0.1, "win_pct": td_close / 0.1})
    d = gap_drivers(qb(passing_tds=17, win_pct=0.6), qb(player_name="Cutoff", passing_tds=22, win_pct=0.7), m)
    shares = sorted(o["closes"] for o in d["options"])[-2:]
    assert abs(shares[0] - shares[1]) < 1e-6
    assert d["status"] == "unclear", d["why"]


def test_ahead_of_the_cutoff():
    assert gap_drivers(qb(passing_tds=30), qb(player_name="Cutoff"))["status"] == "ahead"


def test_notable_names_from_history_and_hand_list(tmp_path):
    v = tmp_path / "votes.csv"
    w = tmp_path / "winners.csv"
    pd.DataFrame({"season": [2025] * 3, "vote_rank": [1, 2, 6], "player_name": ["A One", "B Two", "F Six"]}).to_csv(v, index=False)
    pd.DataFrame({"season": [2025], "player_name": ["A One"]}).to_csv(w, index=False)
    n = notable_names(2026, ["Caleb Williams", "B Two"], v, w, 5)
    assert list(n) == ["A One", "B Two", "Caleb Williams"]
    assert n["A One"] == "the 2025 MVP" and n["B Two"] == "No. 2 in the 2025 MVP voting"
