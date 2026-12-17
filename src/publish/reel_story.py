"""
Pick the one story the weekly reel tells, from this week's board and last week's ranks.

Dec 2026 repositioning: the board shows whose numbers look like past MVP vote-getters, in tiers (Front Runners
No. 1-5, In the Conversation 6-10, On the Bubble 11-15; config.TIER_RANKS). Never a prediction. story_menu() lists
every candidate this week ranked by config.REEL_STORY_WEIGHTS (in this order by default):
  1. tier_change          a player joins or leaves the Front Runners (joining beats leaving, then the better rank)
  2. new_no1              the No. 1 changed (back_to_no1 if he was No. 1 earlier this season)
  3. positional_outlier   the only player at his position in the top 10 or the Front Runners, or the only non-QB in
                          the Front Runners (REEL_OUTLIER_POSITIONS order, then rank; not the same player again within
                          REEL_OUTLIER_COOLDOWN_WEEKS)
  4. notable_outside      a notable player outside the top 10 with a clear reason from the model's scoring (computed
                          by render_reel with src/explain.py and passed in; unclear or quirky reasons never get here)
  5. movers               top5_climber (a climb of REEL_MIN_CLIMB+ within the Front Runners), bubble_breakthrough
                          (11+ into the top 10: "into the conversation"), top5_drop (a drop of REEL_MIN_DROP+ within
                          the Front Runners). From REEL_LATE_SEASON_WEEK on, a move under REEL_LATE_MIN_MOVE spots
                          doesn't count (late-season boards barely move; 2026 Week 12's CMC 11 -> 10).
  6. dark_horse           this week's dark horse (src/tiers.py: the biggest 3-week rise among No. 6-10)
  7. case_for             a Front Runner whose numbers look like past front-runners' (No. 1 unless he led last week's
                          reel): two of his per-game stats against the median past top-3 finisher at this point
  8. head_to_head         the closest race among the Front Runners, by the model's log-odds gap (internal only; never
                          shown): No. 1 vs No. 2 unless No. 2 vs No. 3 is under REEL_H2H_GAP_RATIO of that gap
Rotation: a story type isn't used two weeks running (recent[0]) unless it's a tier change or a new No. 1; when every
candidate repeats, the first one is used. The first board of a season (no previous ranks) is case_for No. 1.

Movement is within the saved top 30 (BOARD_DEPTH): a player who wasn't on last week's board has no previous rank.
pick_story is pure: board rows + {player_id: previous rank} in, Story out.

Hooks are short and lead with the number when there is one. A climber whose path this season is bigger than last
week's move gets the path hook ("No. 30 → No. 3 in 3 weeks"; the renderer draws "→").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from config import (
    REEL_H2H_GAP_RATIO, REEL_LATE_MIN_MOVE, REEL_LATE_SEASON_WEEK, REEL_LOOKBACK_WEEKS, REEL_MIN_CLIMB, REEL_MIN_DROP,
    REEL_OUTLIER_COOLDOWN_WEEKS, REEL_OUTLIER_POSITIONS, REEL_STORY_WEIGHTS, TIER_RANKS, TOP_N,
)

FR_TOP = TIER_RANKS["front_runner"][1]                       # 5
UNROTATED = ("tier_change", "new_no1", "back_to_no1")       # may repeat week to week


@dataclass
class Story:
    story_type: str
    player: pd.Series             # the featured board row
    prev_rank: Optional[int]      # None when he wasn't on last week's board (or there was none)
    cur_rank: int
    hook: str
    reason: str                   # one line on why this rule fired (printed, saved in reel_meta.json)
    labels: tuple = ("LAST WEEK", "THIS WEEK")   # over the rank, before and after it moves
    rival: Optional[pd.Series] = None             # head_to_head: the other player
    extra: dict = field(default_factory=dict)     # tier_change direction, case_for / head_to_head stats, what_if


def load_prev_ranks(prev_path: Path) -> Dict[str, int]:
    """{player_id: rank} from .prev_board_mvp.csv; empty when there is no previous board."""
    if not Path(prev_path).exists():
        return {}
    p = pd.read_csv(prev_path, dtype={"player_id": str})
    return dict(zip(p["player_id"].astype(str), p["rank"].astype(int)))


PATH_STORIES = ("new_no1", "top5_climber", "bubble_breakthrough")   # climbs, where a longer path is the better hook


def _hook(story_type: str, prev: Optional[int], cur: int, low: Optional[Tuple[int, int]] = None) -> str:
    """low: (his worst rank on an earlier weekly board, how many weeks ago). Used for a climb when it's further
    back than last week's rank and at least 2 weeks ago."""
    if story_type in PATH_STORIES and low and prev and low[0] > prev and low[1] >= 2:
        return f"No. {low[0]} → No. {cur} in {low[1]} weeks"
    if story_type == "new_no1":
        return "New No. 1"
    if story_type == "back_to_no1":
        return "Back on top"
    if story_type == "top5_climber":
        return f"Up {prev - cur} spots"
    if story_type == "bubble_breakthrough":
        return "Into the conversation"
    if story_type == "top5_drop":
        return f"Down {cur - prev}. What happened?"
    if story_type == "tier_join":
        return "Joins the Front Runners"
    if story_type == "tier_leave":
        return "Out of the Front Runners"
    if story_type == "dark_horse":
        return "Rising fastest outside the Front Runners"
    if story_type == "notable_outside":
        return "Still outside our top 10"
    return "The case for him"


def _story(story_type: str, row: pd.Series, prev: Optional[int], reason: str,
           lows: Optional[Dict[str, Tuple[int, int]]] = None, **extra) -> Story:
    cur = int(row["rank"])
    low = (lows or {}).get(str(row["player_id"]))
    if story_type in ("tier_join", "tier_leave"):
        return Story("tier_change", row, prev, cur, _hook(story_type, prev, cur, low), reason,
                     extra={"direction": "join" if story_type == "tier_join" else "leave", **extra})
    return Story(story_type, row, prev, cur, _hook(story_type, prev, cur, low), reason, extra=dict(extra))


def _last(name) -> str:
    parts = str(name).split()
    return parts[-2] if len(parts) > 2 and parts[-1].rstrip(".").upper() in ("JR", "SR", "II", "III", "IV") else parts[-1]


def head_to_head_pair(board: pd.DataFrame) -> Optional[Tuple[pd.Series, pd.Series, str]]:
    """(higher-ranked, lower-ranked, why) for the closest race among the Front Runners, or None. Uses the model's
    log-odds gaps internally (never shown): No. 1 vs No. 2 unless No. 2 vs No. 3 is under REEL_H2H_GAP_RATIO of it."""
    if "model_logit" not in board.columns:
        return None
    fr = board[board["rank"] <= FR_TOP].sort_values("rank").reset_index(drop=True)
    if len(fr) < 2 or fr["model_logit"].isna().any():
        return None
    g12 = float(fr.at[0, "model_logit"] - fr.at[1, "model_logit"])
    if len(fr) >= 3:
        g23 = float(fr.at[1, "model_logit"] - fr.at[2, "model_logit"])
        if g23 < REEL_H2H_GAP_RATIO * g12:
            return fr.iloc[1], fr.iloc[2], "No. 2 and No. 3 are the closest race on our board, much closer than the race for No. 1"
    return fr.iloc[0], fr.iloc[1], "the race for No. 1 is the closest race at the top of our board"


# Per-game stats the reel compares, and which positions have them (a QB vs a non-QB uses only the shared ones)
COMPARE_STATS = {
    "passer_rating": ("Passer rating", ("QB",)),
    "td_int": ("TD to INT ratio", ("QB",)),
    "pass_ypg": ("Pass yards per game", ("QB",)),
    "total_ypg": ("Total yards per game", ("QB", "RB", "WR")),
    "total_td_pg": ("Total TDs per game", ("QB", "RB", "WR")),
    "rush_ypg": ("Rush yards per game", ("QB", "RB")),
}


def per_game_row(p: pd.Series) -> dict:
    """The COMPARE_STATS values for one board row (NaN when his position doesn't have it)."""
    g = float(p["games"]) if pd.notna(p.get("games")) and float(p["games"]) > 0 else float("nan")
    out = {"passer_rating": p.get("passer_rating"), "td_int": p.get("td_int"), "pass_ypg": p.get("pass_ypg"),
           "total_ypg": float(p["total_yards"]) / g, "total_td_pg": float(p["total_tds"]) / g,
           "rush_ypg": float(p["rush_yards"]) / g}
    pos = str(p.get("position", ""))
    return {k: (float(v) if pd.notna(v) and pos in COMPARE_STATS[k][1] else float("nan")) for k, v in out.items()}


def pair_stats(a: pd.Series, b: pd.Series, board: pd.DataFrame) -> List[dict]:
    """Two stats that separate a and b: the one that most favors a and the one that most favors b (differences scaled
    by each stat's spread over the board), else the two biggest differences. [{stat, label, a, b, leader}]."""
    pa, pb = per_game_row(a), per_game_row(b)
    rows = [per_game_row(r) for _, r in board.iterrows()]
    cands = []
    for k, (label, _) in COMPARE_STATS.items():
        if pd.isna(pa[k]) or pd.isna(pb[k]):
            continue
        sd = pd.Series([r[k] for r in rows]).std()
        if not sd or pd.isna(sd):
            continue
        cands.append({"stat": k, "label": label, "a": pa[k], "b": pb[k], "z": (pa[k] - pb[k]) / sd})
    for c in cands:
        c["leader"] = "a" if c["z"] > 0 else "b"
    fav_a = sorted([c for c in cands if c["z"] > 0], key=lambda c: -c["z"])
    fav_b = sorted([c for c in cands if c["z"] < 0], key=lambda c: c["z"])
    if fav_a and fav_b:
        return [fav_a[0], fav_b[0]]
    return sorted(cands, key=lambda c: -abs(c["z"]))[:2]


# The stats that make an MVP case, most telling first, by position (case_for picks the first two he beats)
CASE_PRIORITY = {
    "QB": ("passer_rating", "td_int", "pass_ypg", "total_td_pg", "total_ypg", "rush_ypg"),
    "RB": ("total_ypg", "total_td_pg", "rush_ypg"),
    "WR": ("total_ypg", "total_td_pg"),
}


def case_stats(p: pd.Series, profile: pd.DataFrame, week: int) -> List[dict]:
    """Two of his per-game stats next to the median past top-3 vote finisher at this point of the season, same
    position (data/processed/frontrunner_profile.csv from scripts/tier_backtest.py): the first two in his position's
    CASE_PRIORITY where he's ahead, filled with the closest ones where he isn't. [{stat, label, his, past, ratio}];
    empty when there's no profile for his position."""
    phase = 0 if week <= 6 else 1 if week <= 12 else 2
    ref = profile[(profile["position"] == p.get("position")) & (profile["phase"] == phase)]
    if ref.empty:
        return []
    ref = ref.iloc[0]
    mine = per_game_row(p)
    out = []
    for k in CASE_PRIORITY.get(str(p.get("position")), ()):
        if k in ref and pd.notna(ref[k]) and pd.notna(mine[k]) and float(ref[k]) > 0:
            out.append({"stat": k, "label": COMPARE_STATS[k][0], "his": mine[k], "past": float(ref[k]),
                        "ratio": mine[k] / float(ref[k])})
    ahead = [c for c in out if c["ratio"] >= 1]
    behind = sorted([c for c in out if c["ratio"] < 1], key=lambda c: -c["ratio"])
    return (ahead + behind)[:2]


def load_history(outdir: Path, before_week: int) -> pd.DataFrame:
    """Every row of the season's weekly boards (board_mvp_wkNN.csv, written by scripts/snapshot_board.py) for weeks
    before before_week (through_week renamed to week): week, player_id, player_name, rank and the stats, for the then-vs-now comparison. Empty when
    there are none (e.g. a replay folder)."""
    frames = []
    for f in sorted(Path(outdir).glob("board_mvp_wk*.csv")):
        d = pd.read_csv(f, dtype={"player_id": str})
        if len(d) and int(d["through_week"].iloc[0]) < before_week:
            frames.append(d.rename(columns={"through_week": "week"}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["week", "player_id", "player_name", "rank"])


def rank_history(history: pd.DataFrame, player_id: str) -> str:
    """'Week 6: No. 1, Week 7: No. 3, ...' for one player, or '' with no history."""
    if history.empty:
        return ""
    weeks = sorted(history["week"].unique())
    mine = dict(zip(*history[history["player_id"].astype(str) == str(player_id)][["week", "rank"]].values.T)) \
        if (history["player_id"].astype(str) == str(player_id)).any() else {}
    return ", ".join(f"Week {int(w)}: " + (f"No. {int(mine[w])}" if w in mine else "not on the board") for w in weeks)


def season_lows(history: pd.DataFrame, week: int) -> Dict[str, Tuple[int, int]]:
    """{player_id: (worst rank on an earlier weekly board, weeks before `week`)}; the latest week on a tie.
    Only boards he was on count (30 deep), so "off the board" never reads as a rank."""
    if history.empty:
        return {}
    h = history.assign(player_id=history["player_id"].astype(str)).sort_values(["rank", "week"])
    worst = h.groupby("player_id").tail(1)
    return {k: (int(r), int(week) - int(w)) for k, r, w in zip(worst["player_id"], worst["rank"], worst["week"])}


def comparison_row(history: pd.DataFrame, player_id: str, week: int, lookback: int = REEL_LOOKBACK_WEEKS,
                   prefer_week: Optional[int] = None, prev_rank: Optional[int] = None,
                   cur_rank: Optional[int] = None) -> Optional[pd.Series]:
    """His row on an earlier weekly board to compare with this week ("then vs now"), or None.
    prefer_week (the week of a path hook, "No. 30 → No. 3 in 3 weeks") wins when he's on that board; otherwise
    the earliest board he's on within `lookback` weeks where he was at least as far from this week's rank as he
    was last week (prev_rank -> cur_rank), so the window covers the whole move the hook names. (2027 NHL Week 8:
    Kaprizov was No. 7, 5, 15, then 3; comparing with Week 5, when he was No. 7, explained a different move than
    the hook's "No. 15 -> No. 3".) The comparison explains the move: what changed, his numbers or his team's."""
    if history.empty:
        return None
    mine = history[history["player_id"].astype(str) == str(player_id)]
    if prefer_week is not None and (mine["week"] == prefer_week).any():
        return mine[mine["week"] == prefer_week].iloc[0]
    recent = mine[mine["week"] >= week - lookback].sort_values("week")
    if prev_rank and cur_rank and prev_rank != cur_rank:
        recent = recent[recent["rank"] >= prev_rank] if cur_rank < prev_rank else recent[recent["rank"] <= prev_rank]
    return None if recent.empty else recent.iloc[0]


POS_WORD = {"WR": "receiver", "RB": "running back", "QB": "quarterback"}
POS_RX = {"WR": r"\b(?:wide )?receivers?\b|\bwideouts?\b|\bWRs?\b", "RB": r"\brunning backs?\b|\bRBs?\b"}


def positional_outliers(b: pd.DataFrame) -> List[Tuple[pd.Series, dict]]:
    """(row, outlier facts) for each player who is the only one at his position in the top 10 or the Front Runners,
    or the only non-QB among the Front Runners; REEL_OUTLIER_POSITIONS order (rarer first), then rank. One entry per
    player (the wider scope, the top 10, first)."""
    if "position" not in b.columns:
        return []
    out, seen = [], set()
    for scope, n, text in (("top10", TOP_N, f"in our top {TOP_N}"), ("front_runners", FR_TOP, "among our Front Runners")):
        group = b[b["rank"] <= n]
        if len(group) < n:
            continue
        counts = group["position"].value_counts()
        for _, r in group.iterrows():
            pos = str(r["position"])
            if pos == "QB" or pos not in REEL_OUTLIER_POSITIONS or counts.get(pos, 0) != 1 or r["player_id"] in seen:
                continue
            others = {p: int(c) for p, c in counts.items() if p != pos}
            only_non_qb = set(others) == {"QB"}
            seen.add(r["player_id"])
            out.append((r, {"scope": scope, "scope_text": text, "position": pos, "word": POS_WORD.get(pos, pos),
                            "words": POS_RX.get(pos, rf"\b{pos}\b"), "others": others, "only_non_qb": only_non_qb,
                            "pill": f"ONLY {pos} IN OUR TOP {TOP_N}" if scope == "top10" else f"ONLY {pos} FRONT RUNNER"}))
    order = {p: i for i, p in enumerate(REEL_OUTLIER_POSITIONS)}
    return sorted(out, key=lambda x: (order.get(x[1]["position"], 99), int(x[0]["rank"])))


def story_menu(board: pd.DataFrame, prev_ranks: Dict[str, int], past_no1: frozenset = frozenset(),
               lows: Optional[Dict[str, Tuple[int, int]]] = None, week: Optional[int] = None,
               recent: Sequence[dict] = (), notables: Sequence[dict] = ()) -> List[Story]:
    """Every candidate story this week, ranked by REEL_STORY_WEIGHTS (stable: within a weight, the order below).
    past_no1: player_ids who were No. 1 on any earlier week's board this season. A No. 1 who held the spot before
    is "back_to_no1", not "new_no1" (2026 Week 10: Purdy was No. 1 in Week 6, then 3, 2, 2). lows: season_lows(),
    for the path hook. week: this board's week (the late-season mover rule). recent: the last weeks' stories, newest
    first ([{week, story_type, player_key}], reel_meta.json's story_history), for the rotation and cooldown rules.
    notables: notable players outside the top 10 whose reason is clear ([{player_id, why_notable, reason, avoid,
    cards, driver}], from render_reel.notable_candidates), best first."""
    b = board.sort_values("rank").reset_index(drop=True).copy()
    b["player_id"] = b["player_id"].astype(str)
    b["prev_rank"] = b["player_id"].map(prev_ranks)
    no1 = b.iloc[0]
    last = recent[0] if recent else {}

    def prev_of(row) -> Optional[int]:
        return None if pd.isna(row["prev_rank"]) else int(row["prev_rank"])

    def is_dark(row) -> bool:
        return str(row.get("dark_horse", "")).strip().lower() in ("true", "1")

    candidates: List[Story] = []
    first_board = not prev_ranks or b["prev_rank"].isna().all()
    if not first_board:
        # 1. Tier change: joining the Front Runners beats leaving; then the better rank
        joined = b[(b["rank"] <= FR_TOP) & (b["prev_rank"].isna() | (b["prev_rank"] > FR_TOP))]
        left = b[(b["rank"] > FR_TOP) & (b["prev_rank"] <= FR_TOP)]
        if not joined.empty:
            r = joined.iloc[0]
            was = f"No. {prev_of(r)}" if prev_of(r) else "off our top 30"
            candidates.append(_story("tier_join", r, prev_of(r),
                                     f"{r['player_name']} joined the Front Runners (No. {int(r['rank'])}, was {was} last week)", lows))
        elif not left.empty:
            r = left.iloc[0]
            candidates.append(_story("tier_leave", r, prev_of(r),
                                     f"{r['player_name']} left the Front Runners (No. {prev_of(r)} -> No. {int(r['rank'])})", lows))

        # 2. New No. 1, or back at No. 1 if he held it earlier this season
        prev_no1 = min(prev_ranks, key=prev_ranks.get)
        if prev_no1 != no1["player_id"]:
            p = prev_of(no1)
            was = f"No. {p}" if p else "off our top 30"
            if no1["player_id"] in past_no1:
                candidates.append(_story("back_to_no1", no1, p,
                                         f"{no1['player_name']} is back at No. 1 (was {was} last week; No. 1 earlier this season)", lows))
            else:
                candidates.append(_story("new_no1", no1, p, f"{no1['player_name']} took over No. 1 (was {was} last week)", lows))

        # 3. Movers (within the Front Runners, or into the conversation); late in the season only real moves count
        known = b[b["prev_rank"].notna()].copy()
        known["delta"] = known["prev_rank"] - known["rank"]     # + = climbed
        if week is not None and int(week) >= REEL_LATE_SEASON_WEEK:
            known = known[known["delta"].abs() >= REEL_LATE_MIN_MOVE]
        climbers = known[(known["rank"] <= FR_TOP) & (known["prev_rank"] <= FR_TOP) & (known["delta"] >= REEL_MIN_CLIMB)]
        if not climbers.empty:
            r = climbers.sort_values(["delta", "rank"], ascending=[False, True]).iloc[0]
            candidates.append(_story("top5_climber", r, prev_of(r),
                                     f"{r['player_name']} climbed {int(r['delta'])} spots among the Front Runners", lows))
        risers = known[(known["prev_rank"] > TOP_N) & (known["rank"] <= TOP_N)]
        if not risers.empty:
            r = risers.sort_values(["delta", "rank"], ascending=[False, True]).iloc[0]
            candidates.append(_story("bubble_breakthrough", r, prev_of(r),
                                     f"{r['player_name']} moved from No. {prev_of(r)} into the conversation (top {TOP_N})", lows))
        drops = known[(known["prev_rank"] <= FR_TOP) & (known["rank"] <= FR_TOP) & (known["delta"] <= -REEL_MIN_DROP)]
        if not drops.empty:
            r = drops.sort_values(["delta", "rank"], ascending=[True, True]).iloc[0]
            candidates.append(_story("top5_drop", r, prev_of(r),
                                     f"{r['player_name']} fell {-int(r['delta'])} spots among the Front Runners", lows))

    # Positional outlier: not a player who was one within the cooldown
    cooled = {str(h.get("player_key")) for h in recent
              if h.get("story_type") == "positional_outlier"
              and (week is None or h.get("week") is None or int(week) - int(h["week"]) < REEL_OUTLIER_COOLDOWN_WEEKS)}
    for r, o in positional_outliers(b):
        if str(r["player_key"]) in cooled:
            continue
        s = _story("positional_outlier", r, prev_of(r),
                   f"{r['player_name']} is the only {o['word']} {o['scope_text']}", lows, outlier=o, pill=o["pill"])
        s.hook = f"{int(r['total_yards']):,} yards and {int(r['total_tds'])} TDs" if "total_yards" in r else s.hook
        candidates.append(s)
        break

    # Notable player outside the top 10, with a clear reason (render_reel works it out)
    for n in notables:
        rows = b[b["player_id"] == str(n["player_id"])]
        if rows.empty or int(rows.iloc[0]["rank"]) <= TOP_N:
            continue
        r = rows.iloc[0]
        candidates.append(_story("notable_outside", r, prev_of(r),
                                 f"{r['player_name']} ({n['why_notable']}) is outside our top {TOP_N}: {n['driver']}",
                                 lows, notable=dict(n), pill=f"OUTSIDE OUR TOP {TOP_N}"))
        break

    # Dark horse
    dark = b[b.apply(is_dark, axis=1)] if "dark_horse" in b.columns else b.iloc[0:0]
    if not dark.empty:
        r = dark.iloc[0]
        candidates.append(_story("dark_horse", r, prev_of(r),
                                 f"{r['player_name']} is this week's dark horse: the biggest three-week rise among No. 6-10", lows))

    # The case for a Front Runner: No. 1, unless he was last week's reel
    fr = b[b["rank"] <= FR_TOP]
    pick = fr[fr["player_key"] != last.get("player_key")].iloc[0] if len(fr) > 1 else no1
    why = ("first board of the season" if first_board else
           "his numbers next to past MVP front-runners' at this point of the season")
    case = _story("case_for", pick, prev_of(pick), f"the case for {pick['player_name']}: {why}", lows)
    case.hook = f"The case for {_last(pick['player_name'])}"
    candidates.append(case)

    # Head-to-head: the closest race among the Front Runners
    pair = head_to_head_pair(b)
    if pair is not None:
        a, c, why = pair
        s = _story("head_to_head", a, prev_of(a), why, lows)
        s.rival = c
        s.hook = f"{_last(a['player_name'])} vs {_last(c['player_name'])}"
        candidates.append(s)

    weight = lambda s: REEL_STORY_WEIGHTS.get(s.story_type, 0)
    return sorted(candidates, key=weight, reverse=True)          # stable


def pick_story(board: pd.DataFrame, prev_ranks: Dict[str, int], past_no1: frozenset = frozenset(),
               lows: Optional[Dict[str, Tuple[int, int]]] = None, week: Optional[int] = None,
               recent: Sequence[dict] = (), notables: Sequence[dict] = ()) -> Story:
    """The week's story: the first on story_menu() that isn't last week's story type (unless it's a tier change or a
    new No. 1); when every candidate repeats, the first one."""
    return rotate(story_menu(board, prev_ranks, past_no1, lows, week, recent, notables), recent)


def rotate(menu: List[Story], recent: Sequence[dict] = ()) -> Story:
    last = recent[0] if recent else {}
    for s in menu:
        if s.story_type in UNROTATED or s.story_type != last.get("story_type"):
            return s
    return menu[0]
