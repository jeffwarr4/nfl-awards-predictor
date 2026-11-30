"""Exclusion log + check. Run from the repo root: python -m pytest tests/"""

import pandas as pd

from src.checks.exclusions import ExclusionLog, check


def players():
    return pd.DataFrame({
        "player_id": ["q1", "q2", "r1", "d1", "w1"],
        "player_display_name": ["Quinn One", "Quinn Two", "Ray One", "Dee One", "Wes One"],
        "team": ["AAA", "BBB", "CCC", "DDD", "EEE"],
        "position": ["QB", "QB", "RB", "LB", "WR"],
        "games": [10, 3, 9, 10, 10], "team_games": [10, 10, 10, 10, None],
    })


def build():
    log = ExclusionLog()
    p = players()
    p = log.drop(p, p["position"].isin(["QB", "RB", "WR"]), "position", "BOARD_POSITIONS", "QB/RB/WR")
    p = log.drop(p, p["team_games"].notna(), "team_record_join_miss", "player_records join", configured=False)
    p = log.drop(p, p["games"] / p["team_games"] >= 0.6, "min_team_game_share", "MIN_TEAM_GAME_SHARE", 0.6)
    pool = p.rename(columns={"player_display_name": "player_name"}).assign(rank=range(1, len(p) + 1))
    return log.frame(), pool


def prev(ids):
    return pd.DataFrame({"player_id": ids, "player_key": [f"key_{i}" for i in ids],
                         "rank": range(1, len(ids) + 1), "through_week": 9})


def test_log_records_every_drop_with_rule():
    excl, pool = build()
    assert list(pool["player_id"]) == ["q1", "r1"]
    by = dict(zip(excl["player_id"], excl["reason"]))
    assert by == {"d1": "position", "w1": "team_record_join_miss", "q2": "min_team_game_share"}
    row = excl.set_index("player_id").loc["q2"]
    assert row["rule"] == "MIN_TEAM_GAME_SHARE" and row["threshold"] == "0.6" and bool(row["configured"])
    assert not bool(excl.set_index("player_id").loc["w1", "configured"])


def test_unconfigured_is_warn_when_not_on_last_board():
    excl, pool = build()
    res = check(excl, pool, prev(["q1", "r1"]))
    assert res.status == "WARN"
    assert any("Wes One" in m["text"] and "team_record_join_miss" in m["text"] for m in res.messages)
    assert res.details["counts"] == {"min_team_game_share": 1, "position": 1, "team_record_join_miss": 1}


def test_unconfigured_drop_of_last_weeks_player_fails_and_names_him():
    excl, pool = build()
    res = check(excl, pool, prev(["w1", "q1"]))
    assert res.status == "FAIL"
    fail = [m["text"] for m in res.messages if m["level"] == "FAIL"]
    assert len(fail) == 1 and "No. 1 Wes One (EEE)" in fail[0]
    assert not any(m["level"] == "WARN" and "Wes One" in m["text"] for m in res.messages)   # not listed twice


def test_configured_drop_of_last_weeks_player_is_info():
    excl, pool = build()
    res = check(excl, pool, prev(["q2"]))
    assert any(m["level"] == "INFO" and "Quinn Two" in m["text"] for m in res.messages)
    assert res.status == "WARN"   # only Wes One's unconfigured drop


def test_last_weeks_player_missing_from_feed_fails():
    excl, pool = build()
    res = check(excl, pool, prev(["gone"]))
    assert res.status == "FAIL"
    assert any("key_gone" in m["text"] and "not_in_feed" in m["text"] for m in res.messages)


def test_no_previous_board_and_clean_log_passes():
    log = ExclusionLog()
    p = players().iloc[:1]
    p = log.drop(p, p["position"].eq("QB"), "position", "BOARD_POSITIONS")
    res = check(log.frame(), p.rename(columns={"player_display_name": "player_name"}).assign(rank=1), None)
    assert res.status == "PASS" and res.details["counts"] == {}


def test_csv_round_trip_keeps_configured_flag(tmp_path):
    excl, pool = build()
    excl.to_csv(tmp_path / "e.csv", index=False)
    back = pd.read_csv(tmp_path / "e.csv", dtype={"player_id": str})
    assert check(back, pool, prev(["w1"])).status == "FAIL"
