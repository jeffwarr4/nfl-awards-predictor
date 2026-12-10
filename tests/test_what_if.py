"""What-if scenarios, two-way questions and the tier-era fallback questions. Run: python -m pytest tests/"""

import pandas as pd
import pytest

from src.publish import what_if as wi
from src.publish.reel_script import fallback_question, two_way
from src.publish.reel_story import Story


def test_parse_scenario():
    sc = wi.parse_scenario("player=Jahmyr Gibbs, miss_games=2, team_record=1-1")
    assert (sc["player"], sc["miss_games"], sc["team_wins"], sc["team_losses"]) == ("Jahmyr Gibbs", 2, 1, 1)
    for bad in ("player=Gibbs", "player=Gibbs,ankle=bad", "player=Gibbs,miss_games=2,team_record=2-1",
                "player=Gibbs,miss_games=-1", "nonsense"):
        with pytest.raises(ValueError):
            wi.parse_scenario(bad)


def pool():
    return pd.DataFrame({"player_name": ["Jahmyr Gibbs", "Joe Burrow"], "games": [12.0, 12.0],
                         "team_games": [12.0, 12.0], "win_pct": [0.75, 0.667],
                         "rushing_yards": [1337.0, 100.0], "passing_yards": [0.0, 3500.0]})


def test_missed_games_count_as_zeros_against_the_pace():
    b = wi.apply(pool(), wi.parse_scenario("player=Jahmyr Gibbs,miss_games=2"))
    g = b.iloc[0]
    assert (g["games"], g["team_games"], g["rushing_yards"]) == (12.0, 14.0, 1337.0)   # totals unchanged
    assert g["win_pct"] == pytest.approx(0.75)                                         # win rate held
    assert b.iloc[1]["team_games"] == 12.0                                             # nobody else changes


def test_team_record_for_the_missed_games():
    b = wi.apply(pool(), wi.parse_scenario("player=Jahmyr Gibbs,miss_games=2,team_record=0-2"))
    assert b.iloc[0]["win_pct"] == pytest.approx(9 / 14)


def test_record_change_with_him_playing():
    b = wi.apply(pool(), wi.parse_scenario("player=Jahmyr Gibbs,miss_games=0,team_record=2-0"))
    g = b.iloc[0]
    assert (g["games"], g["team_games"]) == (14.0, 14.0)
    assert g["rushing_yards"] == pytest.approx(1337 * 14 / 12)                       # his pace holds
    assert g["win_pct"] == pytest.approx(11 / 14)


def test_unknown_player():
    with pytest.raises(ValueError):
        wi.apply(pool(), wi.parse_scenario("player=Nobody,miss_games=1"))


@pytest.mark.parametrize("q,ok", [
    ("Purdy or Gibbs: who finishes No. 1?", True),
    ("Can Gibbs stay a Front Runner?", True),
    ("Is Purdy your MVP right now?", True),
    ("Can anyone catch Brock Purdy?", False),
    ("Who stops him?", False),
    ("What happens next?", False),
])
def test_two_way(q, ok):
    assert two_way(q) is ok


def row(name, rank, team="SF"):
    return pd.Series({"player_name": name, "rank": rank, "team": team, "player_id": name, "player_key": name})


@pytest.mark.parametrize("story", [
    Story("tier_change", row("Jahmyr Gibbs", 3), 7, 3, "Joins the Front Runners", "", extra={"direction": "join"}),
    Story("tier_change", row("Jared Goff", 7), 4, 7, "Out of the Front Runners", "", extra={"direction": "leave"}),
    Story("dark_horse", row("Caleb Williams", 8), 11, 8, "Rising fastest outside the Front Runners", ""),
    Story("case_for", row("Brock Purdy", 1), 1, 1, "The case for Purdy", ""),
    Story("case_for", row("Josh Allen", 4), 4, 4, "The case for Allen", ""),
    Story("head_to_head", row("Brock Purdy", 1), 1, 1, "Purdy vs Gibbs", "", rival=row("Jahmyr Gibbs", 2, "DET")),
    Story("what_if", row("Jahmyr Gibbs", 2), 2, 4, "What if Gibbs misses 2?", ""),
])
def test_fallback_questions_are_two_way(story):
    assert two_way(fallback_question(story)), fallback_question(story)
