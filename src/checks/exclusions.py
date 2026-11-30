"""Check 2: the exclusion log.

build_board() calls ExclusionLog.drop() at every filter, so each player dropped from the candidate pool is recorded
with the reason, the rule and its threshold. Reasons that come from config (BOARD_POSITIONS, MIN_TEAM_GAME_SHARE,
EXCLUDE_PLAYERS) are `configured`; anything else (a failed join, a missing id) is not, and is exactly the kind of
bug that kept Pete Crow-Armstrong off MLB's 2026 board.

check():
  FAIL  an unconfigured exclusion of a player on last week's board, or a last-week player gone from the feed
  WARN  any other unconfigured exclusion
  INFO  last-week players who left the pool by a configured rule; counts by reason
"""

from __future__ import annotations

import pandas as pd

from src.checks import CheckResult

COLUMNS = ["player_id", "player_name", "team", "position", "games", "team_games",
           "reason", "rule", "threshold", "configured"]


class ExclusionLog:
    def __init__(self) -> None:
        self._parts: list[pd.DataFrame] = []

    def _record(self, dropped: pd.DataFrame, reason: str, rule: str, threshold, configured: bool,
                name_col: str) -> None:
        if dropped.empty:
            return
        part = pd.DataFrame({
            "player_id": dropped.get("player_id"),
            "player_name": dropped.get(name_col),
            "team": dropped.get("team"),
            "position": dropped.get("position"),
            "games": dropped.get("games"),
            "team_games": dropped.get("team_games"),
        }).reindex(columns=COLUMNS[:6]).astype(object)
        part["reason"] = reason
        part["rule"] = rule
        part["threshold"] = "" if threshold is None else str(threshold)
        part["configured"] = bool(configured)
        self._parts.append(part)

    def drop(self, df: pd.DataFrame, keep, reason: str, rule: str, threshold=None, configured: bool = True,
             name_col: str = "player_display_name") -> pd.DataFrame:
        """Return df[keep], logging every row that isn't kept."""
        keep = pd.Series(keep, index=df.index).fillna(False).astype(bool)
        self._record(df[~keep], reason, rule, threshold, configured, name_col)
        return df[keep]

    def frame(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame(columns=COLUMNS)
        return pd.concat(self._parts, ignore_index=True)[COLUMNS]


def reason_counts(excl: pd.DataFrame) -> dict:
    if excl.empty:
        return {}
    return {r: int(n) for r, n in excl.groupby("reason").size().sort_values(ascending=False).items()}


def _label(row) -> str:
    name = row.get("player_name")
    name = name if isinstance(name, str) and name else f"player_id {row.get('player_id')}"
    team = row.get("team")
    return f"{name} ({team})" if isinstance(team, str) and team else name


def check(excl: pd.DataFrame, pool: pd.DataFrame, prev_board: pd.DataFrame | None) -> CheckResult:
    """excl: exclusions_latest.csv; pool: pool_latest.csv (every eligible scored player);
    prev_board: .prev_board_mvp.csv (last week's 30-deep board), or None before the first one."""
    res = CheckResult("exclusions")
    excl = excl.copy()
    excl["configured"] = excl["configured"].astype(str).str.lower().isin(["true", "1"])
    counts = reason_counts(excl)
    res.details["counts"] = counts
    unconf = excl[~excl["configured"]]
    n_players = excl["player_id"].nunique()
    res.summary = (f"{n_players:,} excluded ({', '.join(f'{r} {n:,}' for r, n in counts.items()) or 'none'}); "
                   f"{len(unconf)} unconfigured")

    pool_ids = set(pool["player_id"].astype(str))
    excl_by_id = {str(pid): r for pid, r in zip(excl["player_id"], excl.to_dict("records")) if pd.notna(pid)}
    flagged_ids: set = set()

    if prev_board is not None and not prev_board.empty:
        for row in prev_board.sort_values("rank").to_dict("records"):
            pid = str(row["player_id"])
            if pid in pool_ids:
                continue
            who = row.get("player_key") or pid
            ex = excl_by_id.get(pid)
            if ex is None:
                res.add("FAIL", f"Last week's No. {int(row['rank'])} ({who}) is not in this week's feed at all "
                                f"(not_in_feed).")
            elif not ex["configured"]:
                flagged_ids.add(pid)
                res.add("FAIL", f"Last week's No. {int(row['rank'])} {_label(ex)} was dropped by an unconfigured "
                                f"reason: {ex['reason']} ({ex['rule']}).")
            else:
                res.add("INFO", f"Last week's No. {int(row['rank'])} {_label(ex)} left the pool by rule: "
                                f"{ex['reason']} ({ex['rule']} {ex['threshold']}).".replace(" )", ")"))

    for row in unconf.to_dict("records"):
        if str(row["player_id"]) in flagged_ids:
            continue
        res.add("WARN", f"{_label(row)} excluded for an unconfigured reason: {row['reason']} ({row['rule']}).")
    res.details["unconfigured"] = unconf.astype(object).where(unconf.notna(), "").to_dict("records")
    return res
