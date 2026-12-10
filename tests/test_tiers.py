"""Rank-band tiers and dark horses. Run from the repo root: python -m pytest tests/"""

import pandas as pd

from src.tiers import assign_tiers, at_least, dark_horses, tier_of

BANDS = {"front_runner": (1, 5), "conversation": (6, 10), "bubble": (11, 15)}


def test_tier_of_rank_bands():
    assert [tier_of(r, BANDS) for r in (1, 5, 6, 10, 11, 15, 16, 30)] == \
        ["front_runner", "front_runner", "conversation", "conversation", "bubble", "bubble", "", ""]


def test_assign_tiers_from_rank():
    board = pd.DataFrame({"rank": [3, 1, 12, 7, 20]})
    assert list(assign_tiers(board, BANDS)) == ["front_runner", "front_runner", "bubble", "conversation", ""]


def test_at_least():
    assert at_least("front_runner", "conversation") and at_least("conversation", "conversation")
    assert not at_least("bubble", "conversation") and not at_least("", "bubble")


def board():
    return pd.DataFrame({"player_id": ["a", "b", "c", "d"], "player_name": ["A A", "B B", "C C", "D D"],
                         "rank": [1, 6, 7, 8], "model_logit": [9.0, 7.0, 6.8, 6.5]})


def history(week, logits):
    return pd.DataFrame({"week": week, "player_id": list(logits), "model_logit": list(logits.values())})


def tiers():
    return assign_tiers(board(), BANDS)


def test_dark_horse_is_biggest_riser_in_conversation():
    h = history(10, {"a": 5.0, "b": 6.5, "c": 4.0, "d": 6.0})     # c rose 2.8; a rose more but is a front-runner
    flag = dark_horses(board(), tiers(), h, 13, overrides=(), weeks=3, min_rise=1.0)
    assert list(flag) == [False, False, True, False]


def test_dark_horse_needs_min_rise_and_history():
    h = history(10, {"b": 6.5, "c": 6.3, "d": 6.0})                 # rises of 0.5 at most
    assert not dark_horses(board(), tiers(), h, 13, overrides=(), weeks=3, min_rise=1.0).any()
    assert not dark_horses(board(), tiers(), pd.DataFrame(), 13, overrides=(), weeks=3, min_rise=1.0).any()


def test_dark_horse_override_adds_one():
    h = history(10, {"c": 4.0})
    flag = dark_horses(board(), tiers(), h, 13, overrides=("D D",), weeks=3, min_rise=1.0)
    assert list(flag) == [False, False, True, True]
