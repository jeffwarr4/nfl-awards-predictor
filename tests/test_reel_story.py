"""Story picker rules. Run from the repo root: python -m pytest tests/"""

import pandas as pd

from src.publish.reel_story import (
    case_stats, head_to_head_pair, pair_stats, pick_story, season_lows,
)


def board(order, logits=None, dark=None):
    """Board in rank order from a list of player ids (rank = position + 1)."""
    b = pd.DataFrame({"player_id": order, "player_key": order, "rank": range(1, len(order) + 1),
                      "player_name": [f"Player {p}" for p in order]})
    if logits is not None:
        b["model_logit"] = logits
    if dark is not None:
        b["dark_horse"] = [p == dark for p in order]
    return b


def ranks(order):
    return {p: i + 1 for i, p in enumerate(order)}


BASE = [f"p{i}" for i in range(1, 16)]          # p1..p15, last week's order


def test_first_board_is_case_for_no1():
    s = pick_story(board(BASE), {})
    assert s.story_type == "case_for" and s.prev_rank is None and s.cur_rank == 1


def test_everyone_new_is_case_for():
    s = pick_story(board(BASE), {"x1": 1, "x2": 2})
    assert s.story_type == "case_for"


# ── Tier changes and No. 1 ──
def test_joining_the_front_runners_is_the_story():
    # p9 jumps 9 -> 3 (into the Front Runners); p12 enters the top 10; p2 falls 2 -> 8 (out of them)
    now = ["p1", "p3", "p9", "p4", "p5", "p6", "p7", "p2", "p12", "p8", "p10", "p11", "p13", "p14", "p15"]
    s = pick_story(board(now), ranks(BASE))
    assert (s.story_type, s.player["player_id"], s.prev_rank, s.cur_rank) == ("tier_change", "p9", 9, 3)
    assert s.extra["direction"] == "join" and s.hook == "Joins the Front Runners"


def test_leaving_the_front_runners():
    now = ["p1", "p2", "p3", "p5", "p6", "p7", "p8", "p4", "p9", "p10"] + BASE[10:]  # p4: 4 -> 8; p6 joins at 5
    s = pick_story(board(now), ranks(BASE))
    assert s.story_type == "tier_change" and s.extra["direction"] == "join"           # joining beats leaving
    now = ["p1", "p2", "p3", "p5", "p4"] + BASE[5:]                                   # nobody joins...
    assert pick_story(board(now), ranks(BASE)).story_type != "tier_change"            # ...and nobody left


def test_leaving_when_nobody_joins():
    now = ["p1", "p2", "p3", "p5", "new", "p6", "p4"] + BASE[6:14]   # p4 4 -> 7; "new" joins from off the board
    s = pick_story(board(now), ranks(BASE))
    assert s.story_type == "tier_change" and s.player["player_id"] == "new"
    now = ["p1", "p2", "p3", "p5", "p6", "p7", "p4"] + BASE[7:]      # p6 joins (6 -> 5) and p4 leaves
    s = pick_story(board(now), ranks(BASE))
    assert s.extra["direction"] == "join" and s.player["player_id"] == "p6"


def test_new_no1():
    now = ["p3", "p1", "p2"] + BASE[3:]
    s = pick_story(board(now), ranks(BASE))
    assert (s.story_type, s.player["player_id"], s.prev_rank, s.cur_rank) == ("new_no1", "p3", 3, 1)


def test_back_to_no1():
    now = ["p3", "p1", "p2"] + BASE[3:]
    s = pick_story(board(now), ranks(BASE), past_no1=frozenset({"p3"}))
    assert (s.story_type, s.hook, s.prev_rank) == ("back_to_no1", "Back on top", 3)


def test_new_no1_from_off_the_board_is_a_tier_change():
    now = ["new"] + BASE[:14]
    s = pick_story(board(now), ranks(BASE))
    assert s.story_type == "tier_change" and s.prev_rank is None


def test_rank_history():
    from src.publish.reel_story import rank_history
    h = pd.DataFrame({"week": [6, 6, 7], "player_id": ["p1", "p2", "p2"], "rank": [1, 2, 1]})
    assert rank_history(h, "p1") == "Week 6: No. 1, Week 7: not on the board"
    assert rank_history(pd.DataFrame(columns=["week", "player_id", "rank"]), "p1") == ""


# ── Movers ──
def test_climber_within_the_front_runners():
    now = ["p1", "p5", "p2", "p3", "p4"] + BASE[5:]                  # p5: 5 -> 2
    s = pick_story(board(now), ranks(BASE))
    assert (s.story_type, s.player["player_id"], s.hook) == ("top5_climber", "p5", "Up 3 spots")


def test_climb_of_one_is_not_enough():
    now = ["p1", "p3", "p2"] + BASE[3:]          # p3 up 1
    s = pick_story(board(now), ranks(BASE))
    assert s.story_type == "case_for"


def test_bubble_breakthrough_into_the_conversation():
    now = BASE[:9] + ["p14", "p10", "p11", "p12", "p13", "p15"]   # p14: 14 -> 10
    s = pick_story(board(now), ranks(BASE))
    assert (s.story_type, s.prev_rank, s.cur_rank, s.hook) == ("bubble_breakthrough", 14, 10, "Into the conversation")


def test_drop_within_the_front_runners():
    now = ["p1", "p3", "p4", "p5", "p2"] + BASE[5:]                  # p2: 2 -> 5
    s = pick_story(board(now), ranks(BASE))
    assert (s.story_type, s.player["player_id"], s.hook) == ("top5_drop", "p2", "Down 3. What happened?")


def test_late_season_ignores_small_moves():
    now = BASE[:9] + ["p11", "p10"] + BASE[11:]                      # p11: 11 -> 10 (Week 12 CMC)
    assert pick_story(board(now), ranks(BASE), week=11).story_type == "bubble_breakthrough"
    assert pick_story(board(now), ranks(BASE), week=12).story_type == "case_for"


def test_quiet_week_is_case_for_no1():
    s = pick_story(board(BASE), ranks(BASE))
    assert s.story_type == "case_for" and s.player["player_id"] == "p1"


# ── Dark horse, case for, head-to-head, rotation ──
def test_dark_horse_beats_case_for():
    s = pick_story(board(BASE, dark="p8"), ranks(BASE))
    assert (s.story_type, s.player["player_id"], s.hook) == ("dark_horse", "p8", "Rising fastest outside the Front Runners")


def test_case_for_skips_last_weeks_player():
    s = pick_story(board(BASE), ranks(BASE), recent=[{"story_type": "dark_horse", "player_key": "p1"}])
    assert s.story_type == "case_for" and s.player["player_id"] == "p2"


def test_rotation_moves_on_to_head_to_head():
    logits = [9.8, 8.0, 6.4, 6.1, 5.1] + [4 - i * 0.1 for i in range(10)]
    s = pick_story(board(BASE, logits), ranks(BASE), recent=[{"story_type": "case_for", "player_key": "p1"}])
    assert s.story_type == "head_to_head"
    assert (s.player["player_id"], s.rival["player_id"], s.hook) == ("p1", "p2", "p1 vs p2")


def test_tier_change_may_repeat():
    now = ["p1", "p3", "p9", "p4", "p5", "p6", "p7", "p2", "p8", "p10"] + BASE[10:]
    s = pick_story(board(now), ranks(BASE), recent=[{"story_type": "tier_change", "player_key": "x"}])
    assert s.story_type == "tier_change"


def test_head_to_head_pair_prefers_the_race_for_no1():
    b = board(BASE[:5], [9.8, 8.0, 6.4, 6.1, 5.1])        # gaps 1.8 and 1.6: the No. 1 race
    a, c, _ = head_to_head_pair(b)
    assert (a["player_id"], c["player_id"]) == ("p1", "p2")
    b = board(BASE[:5], [8.9, 8.33, 8.29, 6.5, 6.0])      # 2026 Week 12: gaps 0.57 and 0.04 -> No. 2 vs No. 3
    a, c, why = head_to_head_pair(b)
    assert (a["player_id"], c["player_id"]) == ("p2", "p3") and "No. 2 and No. 3" in why
    assert head_to_head_pair(board(BASE[:5])) is None      # no logits


def full_rows():
    return pd.DataFrame({
        "player_id": ["qb", "rb", "qb2"], "player_key": ["qb", "rb", "qb2"], "rank": [1, 2, 3],
        "player_name": ["A Qb", "B Rb", "C Qb"], "position": ["QB", "RB", "QB"], "games": [12, 12, 12],
        "passer_rating": [120.0, None, 100.0], "td_int": [5.4, None, 3.0], "pass_ypg": [266.0, None, 280.0],
        "total_yards": [3164, 1879, 3500], "total_tds": [29, 19, 30], "rush_yards": [232, 1337, 100]})


def test_pair_stats_qb_vs_rb_uses_shared_stats():
    b = full_rows()
    out = pair_stats(b.iloc[0], b.iloc[1], b)
    assert {o["stat"] for o in out} <= {"total_ypg", "total_td_pg", "rush_ypg"}
    assert {o["leader"] for o in out} == {"a", "b"}


def test_pair_stats_same_position_one_each():
    b = full_rows()
    out = pair_stats(b.iloc[0], b.iloc[2], b)
    assert [o["leader"] for o in out] == ["a", "b"]


def test_case_stats_against_the_profile():
    prof = pd.DataFrame({"position": ["QB"], "phase": [2], "passer_rating": [107.2], "td_int": [4.4],
                         "pass_ypg": [277.1], "total_ypg": [298.5], "total_td_pg": [2.5], "rush_ypg": [14.5]})
    out = case_stats(full_rows().iloc[0], prof, 13)
    assert [o["stat"] for o in out] == ["passer_rating", "td_int"]          # QB priority, both ahead of the profile
    assert case_stats(full_rows().iloc[1], prof, 13) == []                 # no RB profile row


# ── Hooks ──
def test_climber_hook_uses_season_path():
    now = ["p1", "p5", "p2", "p3", "p4"] + BASE[5:]
    s = pick_story(board(now), ranks(BASE), lows={"p5": (30, 3)})
    assert s.hook == "No. 30 → No. 2 in 3 weeks"


def test_path_hook_needs_a_bigger_path_and_two_weeks():
    now = ["p1", "p5", "p2", "p3", "p4"] + BASE[5:]
    assert pick_story(board(now), ranks(BASE), lows={"p5": (5, 1)}).hook == "Up 3 spots"     # same as last week
    assert pick_story(board(now), ranks(BASE), lows={"p5": (20, 1)}).hook == "Up 3 spots"    # only 1 week ago


def test_drop_hook_never_uses_the_path():
    now = ["p1", "p3", "p4", "p5", "p2"] + BASE[5:]
    s = pick_story(board(now), ranks(BASE), lows={"p2": (25, 3)})
    assert s.hook == "Down 3. What happened?"


def test_season_lows():
    h = pd.DataFrame({"week": [2, 3, 4, 2, 3], "player_id": ["a", "a", "a", "b", "b"], "rank": [30, 11, 7, 5, 5]})
    assert season_lows(h, 5) == {"a": (30, 3), "b": (5, 2)}      # a tie keeps the latest week
    assert season_lows(pd.DataFrame(columns=["week", "player_id", "rank"]), 5) == {}


def test_comparison_row():
    from src.publish.reel_story import comparison_row
    h = pd.DataFrame({"week": [1, 2, 3, 4, 2, 4], "player_id": ["a", "a", "a", "a", "b", "b"],
                      "rank": [40, 30, 11, 7, 9, 8]})
    assert int(comparison_row(h, "a", 5)["week"]) == 2                    # earliest within 3 weeks back
    assert int(comparison_row(h, "a", 5, prefer_week=1)["week"]) == 1     # the path hook's week wins
    assert int(comparison_row(h, "b", 5)["week"]) == 2
    assert comparison_row(h, "c", 5) is None
    assert comparison_row(pd.DataFrame(), "a", 5) is None


def test_comparison_row_covers_the_hooks_move():
    from src.publish.reel_story import comparison_row
    # 2027 NHL Week 8: Kaprizov No. 7, 5, 15, then 3. "No. 15 -> No. 3" is compared with Week 7, not Week 5.
    h = pd.DataFrame({"week": [5, 6, 7], "player_id": ["k", "k", "k"], "rank": [7, 5, 15]})
    assert int(comparison_row(h, "k", 8, prev_rank=15, cur_rank=3)["week"]) == 7
    # a drop (No. 2 -> No. 9): the earliest board where he was No. 2 or better
    h = pd.DataFrame({"week": [5, 6, 7], "player_id": ["k", "k", "k"], "rank": [4, 1, 2]})
    assert int(comparison_row(h, "k", 8, prev_rank=2, cur_rank=9)["week"]) == 6


# ── Story menu, positional_outlier, notable_outside (Dec 2026) ──
from src.publish.reel_story import positional_outliers, rotate, story_menu  # noqa: E402

WK14 = "predictions/2026/board_mvp_wk{:02d}.csv"


def _real(week):
    return pd.read_csv(WK14.format(week), dtype={"player_id": str})


def _wk14_menu(recent=(), notables=()):
    b14, b13 = _real(14), _real(13)
    prev = dict(zip(b13["player_id"], b13["rank"]))
    return story_menu(b14, prev, week=14, recent=recent, notables=notables)


def test_week14_outliers_wr_before_rb():
    out = positional_outliers(_real(14))
    assert [(r["player_name"], o["scope"]) for r, o in out] == [("Jaxon Smith-Njigba", "top10"),
                                                                 ("Jahmyr Gibbs", "front_runners")]
    o = out[0][1]
    assert o["others"] == {"QB": 6, "RB": 3} and o["pill"] == "ONLY WR IN OUR TOP 10"
    assert out[1][1]["only_non_qb"]


def test_week14_menu_ranking():
    caleb = {"player_id": "00-0039918", "why_notable": "a player fans expect", "driver": "availability"}
    menu = _wk14_menu(notables=[caleb])
    kinds = [(s.story_type, s.player["player_name"]) for s in menu]
    assert kinds[:3] == [("tier_change", "Jared Goff"), ("positional_outlier", "Jaxon Smith-Njigba"),
                         ("notable_outside", "Caleb Williams")]
    weights = [__import__("config").REEL_STORY_WEIGHTS[s.story_type] for s in menu]
    assert weights == sorted(weights, reverse=True)
    jsn = menu[1]
    assert jsn.extra["pill"] == "ONLY WR IN OUR TOP 10" and jsn.hook == "1,591 yards and 14 TDs"


def test_outlier_cooldown_and_rotation():
    jsn = {"week": 14, "story_type": "positional_outlier", "player_key": "jaxon_smith_njigba_sea"}
    menu = _wk14_menu(recent=[jsn])
    outliers = [s for s in menu if s.story_type == "positional_outlier"]
    assert [s.player["player_name"] for s in outliers] == ["Jahmyr Gibbs"]     # JSN cooled down; next outlier
    # A stale entry (4+ weeks back) doesn't cool him down
    menu = story_menu(_real(14), dict(zip(_real(13)["player_id"], _real(13)["rank"])), week=18,
                      recent=[{**jsn, "week": 14}])
    assert any(s.player["player_name"] == "Jaxon Smith-Njigba" for s in menu if s.story_type == "positional_outlier")


def test_notable_inside_the_top_10_is_ignored():
    jsn = {"player_id": "00-0038543", "why_notable": "x", "driver": "availability"}   # No. 7
    assert not any(s.story_type == "notable_outside" for s in _wk14_menu(notables=[jsn]))


def test_rotation_skips_last_weeks_type_but_not_tier_change():
    menu = _wk14_menu()
    assert rotate(menu, [{"story_type": "tier_change"}]).story_type == "tier_change"
    no_tier = [s for s in menu if s.story_type != "tier_change"]
    assert rotate(no_tier, [{"story_type": "positional_outlier"}]).story_type != "positional_outlier"
