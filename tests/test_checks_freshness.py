"""Freshness check. Run from the repo root: python -m pytest tests/"""

from datetime import date

import pandas as pd

from src.checks.freshness import check, expected_week, replay_as_of


def schedule():
    """Weeks 10-12: Thu + Sun + Mon games; week 12 also has a game that's still to come."""
    rows = []
    for wk, thu, sun, mon in ((10, "2026-11-12", "2026-11-15", "2026-11-16"),
                              (11, "2026-11-19", "2026-11-22", "2026-11-23"),
                              (12, "2026-11-26", "2026-11-29", "2026-11-30")):
        for i, d in enumerate((thu, sun, sun, mon)):
            rows.append({"game_id": f"2026_{wk}_G{i}", "game_type": "REG", "week": wk, "gameday": d})
    return pd.DataFrame(rows)


def inputs(week=11, games=None, sha="abc", previous=None):
    return {"through_week": week, "games_by_week": games or {"10": 4, "11": 4},
            "stats_sha256": sha, "previous_run": previous}


def levels(res, level):
    return [m["text"] for m in res.messages if m["level"] == level]


def test_lag_boundary():
    s = schedule()
    assert expected_week(s, date(2026, 11, 24), 1) == 11      # Tuesday after MNF
    assert expected_week(s, date(2026, 11, 23), 1) == 10      # Monday: week 11 not a full day old
    assert expected_week(s, date(2026, 11, 23), 0) == 11
    assert expected_week(s, date(2026, 9, 1), 1) is None
    assert replay_as_of(s, 11) == date(2026, 11, 24)


def test_current_week_passes():
    assert check(inputs(), schedule(), date(2026, 11, 24), 1).status == "PASS"


def test_stale_week_fails_and_names_week():
    res = check(inputs(week=10, games={"10": 4}), schedule(), date(2026, 11, 24), 1)
    assert res.status == "FAIL"
    assert "stops at Week 10" in levels(res, "FAIL")[0] and "Week 11" in levels(res, "FAIL")[0]


def test_partial_week_fails():
    res = check(inputs(games={"10": 4, "11": 3}), schedule(), date(2026, 11, 24), 1)
    assert res.status == "FAIL" and "3 of Week 11's 4 games" in levels(res, "FAIL")[0]


def test_skipped_game_is_not_expected():
    res = check(inputs(games={"10": 4, "11": 3}), schedule(), date(2026, 11, 24), 1, skip_games=("2026_11_G3",))
    assert res.status == "PASS"


def test_feed_ahead_mid_week_is_fine():
    # Thanksgiving: the feed has week 12's Thursday game; the target is still week 11
    res = check(inputs(week=12, games={"11": 4, "12": 1}), schedule(), date(2026, 11, 27), 1)
    assert res.status == "PASS"


def test_unchanged_stats_after_the_week_advanced_fails():
    prev = {"through_week": 10, "stats_sha256": "abc", "updated_utc": "2026-11-17 15:19"}
    res = check(inputs(week=10, games={"10": 4}, previous=prev), schedule(), date(2026, 11, 24), 1)
    fails = levels(res, "FAIL")
    assert res.status == "FAIL" and len(fails) == 2
    assert "unchanged since the last run (Week 10" in fails[1]


def test_unchanged_stats_on_a_same_week_rerun_is_info():
    prev = {"through_week": 11, "stats_sha256": "abc", "updated_utc": "2026-11-24 15:19"}
    res = check(inputs(previous=prev), schedule(), date(2026, 11, 24), 1)
    assert res.status == "PASS" and "same-week rerun" in levels(res, "INFO")[0]


def test_changed_stats_pass():
    prev = {"through_week": 10, "stats_sha256": "old", "updated_utc": "2026-11-17 15:19"}
    assert check(inputs(previous=prev), schedule(), date(2026, 11, 24), 1).status == "PASS"


def test_crosscheck_warns_when_source_is_ahead_for_most_leaders():
    games = [("A", 11, 10), ("B", 11, 10), ("C", 10, 10)]
    res = check(inputs(), schedule(), date(2026, 11, 24), 1, leader_games=games, crosscheck_games=1)
    assert res.status == "WARN" and "2 of 3 leaders" in levels(res, "WARN")[0]
    res = check(inputs(), schedule(), date(2026, 11, 24), 1, leader_games=games[1:], crosscheck_games=1)
    assert res.status == "PASS"   # 1 of 2 is not most
