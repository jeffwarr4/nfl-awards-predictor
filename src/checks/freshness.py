"""Check 1: data freshness.

The target is the latest regular-season week whose last *scheduled* gameday is at least FRESHNESS_MAX_LAG_DAYS
before the run date (as_of). Gamedays are set months ahead, so a stale feed can't move the target the way it can
move "the latest week with scores". FAIL when:
  - the stats stop before that week, or have fewer of its games than the schedule (minus FRESHNESS_SKIP_GAMES)
  - the stats are identical (sha256 of season-to-date totals) to the last run although the target week is past
    that run's week: the feed didn't update
WARN when the independent source (coverage) shows more games than the feed for most matched leaders.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.checks import CheckResult


def week_ends(schedule: pd.DataFrame) -> pd.Series:
    """Last scheduled gameday per regular-season week (date)."""
    reg = schedule[schedule["game_type"] == "REG"]
    return pd.to_datetime(reg["gameday"]).dt.date.groupby(reg["week"]).max().sort_index()


def expected_week(schedule: pd.DataFrame, as_of: date, lag_days: int) -> int | None:
    ends = week_ends(schedule)
    done = ends[ends <= as_of - timedelta(days=lag_days)]
    return int(done.index.max()) if len(done) else None


def replay_as_of(schedule: pd.DataFrame, week: int) -> date:
    """A replay is checked as if it ran the day after its week's last game (the Tuesday)."""
    return week_ends(schedule).loc[week] + timedelta(days=1)


def check(inputs: dict, schedule: pd.DataFrame, as_of: date, lag_days: int,
          skip_games: tuple = (), leader_games: list | None = None, crosscheck_games: int = 1) -> CheckResult:
    """inputs: inputs_latest.json (through_week, games_by_week, stats_sha256, previous_run).
    leader_games: [(name, source_games, feed_games)] for matched coverage leaders, or None."""
    res = CheckResult("freshness")
    week = int(inputs["through_week"])
    target = expected_week(schedule, as_of, lag_days)
    res.details.update({"as_of": as_of.isoformat(), "lag_days": lag_days, "expected_week": target,
                        "through_week": week})
    res.summary = f"Stats through Week {week}; schedule expects Week {target} (as of {as_of}, lag {lag_days} d)"

    if target is None:
        res.add("PASS", f"No regular-season week finished by {as_of} yet.")
    elif week < target:
        res.add("FAIL", f"Stale stats: the feed stops at Week {week}, but Week {target} finished "
                        f"{week_ends(schedule).loc[target]} (more than {lag_days} day(s) before {as_of}).")
    else:
        reg = schedule[(schedule["game_type"] == "REG") & (schedule["week"] == target)]
        scheduled = int((~reg["game_id"].isin(skip_games)).sum())
        have = int(inputs.get("games_by_week", {}).get(str(target), 0))
        if have < scheduled:
            res.add("FAIL", f"Partial week: the feed has {have} of Week {target}'s {scheduled} games.")
        else:
            res.add("PASS", f"Week {target}: {have} of {scheduled} games in the feed.")

    prev = inputs.get("previous_run")
    if prev and prev.get("stats_sha256") == inputs.get("stats_sha256"):
        prev_week = int(prev.get("through_week", week))
        if target is not None and target > prev_week:
            res.add("FAIL", f"Stats unchanged since the last run (Week {prev_week}, {prev.get('updated_utc')}), "
                            f"though Week {target} has finished since.")
        else:
            res.add("INFO", f"Same stats as the last run (Week {prev_week}, {prev.get('updated_utc')}): "
                            f"a same-week rerun.")

    if leader_games:
        ahead = [(n, s, f) for n, s, f in leader_games if s - f >= crosscheck_games]
        if len(ahead) > len(leader_games) / 2:
            eg = "; ".join(f"{n} {s} vs {f}" for n, s, f in ahead[:3])
            res.add("WARN", f"The independent source shows more games than the feed for {len(ahead)} of "
                            f"{len(leader_games)} leaders ({eg}). Normal mid-week; on a Tuesday run, the feed is behind.")
    return res
