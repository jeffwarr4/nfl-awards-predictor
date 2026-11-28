"""Coverage check: matching, statuses, and a source outage. Run from the repo root: python -m pytest tests/"""

import json

import pandas as pd
import pytest

from src.checks import coverage
from src.checks.coverage import SourceError, check, norm_name, parse_athletes

STATS = {"passing_yards": ("Passing yards", ("passing.passingYards",), ("passing.passingYards",))}
TEAM_MAP = {"LAR": "LA", "WSH": "WAS"}


def pool():
    return pd.DataFrame({
        "rank": [1, 2, 3, 20, 40],
        "player_id": ["p1", "p2", "p3", "p4", "p5"],
        "player_name": ["Brock Purdy", "Amon-Ra St. Brown", "Matthew Stafford", "Jayden Daniels", "Ken Walker III"],
        "team": ["SF", "DET", "LA", "WAS", "SEA"], "position": ["QB", "WR", "QB", "QB", "RB"],
        "games": [10, 10, 10, 9, 10],
    })


def excl():
    return pd.DataFrame({
        "player_id": ["x1", "x2"], "player_name": ["Trey McBride", "Joe Burrow"], "team": ["ARI", "CIN"],
        "position": ["TE", "QB"], "games": [10, 10], "team_games": [10, None],
        "reason": ["position", "team_record_join_miss"], "rule": ["BOARD_POSITIONS", "player_records join"],
        "threshold": ["QB/RB/WR", ""], "configured": [True, False],
    })


def leaders(*rows):
    return {"passing_yards": pd.DataFrame([{"name": n, "team": t, "value": v, "games": g, "source_id": n}
                                           for n, t, v, g in rows])}


def run(*rows, errors=(), aliases=None):
    return check(leaders(*rows), list(errors), pool(), excl(), STATS, TEAM_MAP, aliases or {}, 15)


def statuses(res):
    return [(r["leader"], r["status"]) for r in res.details["leaders"]]


def test_norm_name():
    assert norm_name("Amon-Ra St. Brown") == norm_name("Amon Ra St Brown") == "amon ra st brown"
    assert norm_name("Ken Walker III") == "ken walker"
    assert norm_name("Ja'Marr Chase") == "jamarr chase"
    assert norm_name("Jérôme Doe Jr.") == "jerome doe"


def test_name_and_team_ok_with_team_code_map():
    res = run(("Brock Purdy", "SF", 3000, 10), ("Matthew Stafford", "LAR", 2900, 10))
    assert statuses(res) == [("Brock Purdy", "OK"), ("Matthew Stafford", "OK")]
    assert res.status == "PASS"


def test_normalized_name_and_traded_player():
    # ESPN spells it without the period, and lists him on his new team
    res = run(("Amon-Ra St Brown", "MIN", 1200, 10), ("Ken Walker", "SEA", 1100, 10))
    assert statuses(res) == [("Amon-Ra St Brown", "OK"), ("Ken Walker", "WARN")]   # Walker is rank 40


def test_rank_below_threshold_warns_but_does_not_fail():
    res = run(("Jayden Daniels", "WSH", 2800, 9))
    assert res.status == "WARN" and "rank 20 (below 15)" in res.details["leaders"][0]["note"]


def test_per_stat_threshold_and_presence_only():
    ld = leaders(("Ken Walker", "SEA", 1100, 10))                      # rank 40
    res = check(ld, [], pool(), excl(), STATS, TEAM_MAP, {}, {"passing_yards": 30})
    assert statuses(res) == [("Ken Walker", "WARN")]
    res = check(ld, [], pool(), excl(), STATS, TEAM_MAP, {}, {"passing_yards": None})
    assert statuses(res) == [("Ken Walker", "OK")] and res.status == "PASS"
    res = check(leaders(("Joe Burrow", "CIN", 3100, 10)), [], pool(), excl(), STATS, TEAM_MAP, {},
                {"passing_yards": None})
    assert res.status == "FAIL"                                         # presence-only still FAILs a join miss


def test_configured_exclusion_is_rule():
    res = run(("Trey McBride", "ARI", 900, 10))
    assert statuses(res) == [("Trey McBride", "RULE")] and res.status == "PASS"


def test_unconfigured_exclusion_fails_and_names_player():
    res = run(("Joe Burrow", "CIN", 3100, 10))
    assert res.status == "FAIL"
    assert any("Joe Burrow" in m["text"] and "team_record_join_miss" in m["text"]
               for m in res.messages if m["level"] == "FAIL")


def test_absent_from_feed_fails():
    res = run(("Nobody Here", "NYJ", 3000, 10))
    assert res.status == "FAIL" and "not in the model's feed" in res.details["leaders"][0]["note"]


def test_last_name_team_match_is_uncertain_warn():
    res = run(("Bryce Purdy", "SF", 3000, 10))
    assert statuses(res) == [("Bryce Purdy", "WARN")]
    assert "last name + team only" in res.details["leaders"][0]["note"]


def test_alias():
    res = run(("Hollywood Purdy", "XXX", 3000, 10), aliases={"Hollywood Purdy": "Brock Purdy"})
    assert statuses(res) == [("Hollywood Purdy", "OK")]


def test_source_down_warns_and_carries_on():
    res = check({}, ["Passing yards: HTTP 503"], pool(), excl(), STATS, TEAM_MAP, {}, 15)
    assert res.status == "WARN" and "unavailable" in res.messages[0]["text"]


def espn_payload():
    return {"categories": [{"name": "general", "names": ["gamesPlayed"]},
                           {"name": "passing", "names": ["passingYards"]}],
            "athletes": [{"athlete": {"id": 1, "displayName": "Brock Purdy", "teamShortName": "SF",
                                      "position": {"abbreviation": "QB"}},
                          "categories": [{"name": "general", "totals": ["10"]},
                                         {"name": "passing", "totals": ["3,012"]}]}]}


def test_parse_athletes():
    df = parse_athletes(espn_payload())
    assert df.iloc[0]["name"] == "Brock Purdy" and df.iloc[0]["passing.passingYards"] == 3012
    assert df.iloc[0]["games"] == 10


def test_changed_format_is_source_error():
    with pytest.raises(SourceError):
        parse_athletes({"athletes": []})


def test_fetch_leaders_outage_and_cache(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(url, cache_file, *a):
        calls.append(url)
        if "fail" in url:
            raise SourceError("request failed (ConnectTimeout)")
        return espn_payload()

    monkeypatch.setattr(coverage, "fetch_json", fake_fetch)
    frames, errors = coverage.fetch_leaders(2026, STATS, "https://x/{season}/{limit}/{sort}", 50, 5,
                                            tmp_path, "ua", 1, 0)
    assert frames["passing_yards"].iloc[0]["value"] == 3012 and errors == []
    frames, errors = coverage.fetch_leaders(2026, STATS, "https://fail/{season}/{limit}/{sort}", 50, 5,
                                            tmp_path, "ua", 1, 0)
    assert frames == {} and errors == ["Passing yards: request failed (ConnectTimeout)"]


def test_fetch_json_uses_cache(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"cached": True}))
    assert coverage.fetch_json("http://unused.invalid", f, "ua", 1, 0) == {"cached": True}
