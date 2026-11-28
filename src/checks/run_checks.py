"""Run the three board checks on a scored board and write predictions/{season}/checks/checks_latest.{json,md}.

Reads what `predict_current --no-publish` wrote: board_mvp_latest.csv, .prev_board_mvp.csv, and in checks/
inputs_latest.json, pool_latest.csv and exclusions_latest.csv. Appends the summary to $GITHUB_STEP_SUMMARY when
set. Exits 1 on any FAIL, so the workflow's publish steps don't run.

Run:
    python -m src.checks.run_checks                                   # live board
    python -m src.checks.run_checks --outdir <replay dir>             # a replay (as-of = the Tuesday after its week)
    python -m src.checks.run_checks --outdir <dir> --as-of 2026-11-24 # check as if run on that date
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

import config
from src.checks import CheckResult, worst
from src.checks import coverage, exclusions, freshness

ICON = {"PASS": "✅", "OK": "✅", "WARN": "⚠️", "FAIL": "❌", "RULE": "➖", "INFO": "ℹ️"}


def checks_dir(outdir: Path) -> Path:
    return Path(outdir) / config.CHECKS_DIRNAME


def load_schedule(season: int) -> pd.DataFrame:
    import nflreadpy as nfl
    return nfl.load_schedules([season]).to_pandas()


def run(outdir: Path, as_of: date | None = None, schedule: pd.DataFrame | None = None,
        leaders: tuple | None = None) -> dict:
    """Run all checks; write checks_latest.json/.md; return the report. `schedule` and `leaders`
    ((frames, errors) as from coverage.fetch_leaders) can be passed in by tests."""
    cdir = checks_dir(outdir)
    inputs = json.loads((cdir / "inputs_latest.json").read_text(encoding="utf-8"))
    season, week = int(inputs["season"]), int(inputs["through_week"])
    pool = pd.read_csv(cdir / "pool_latest.csv", dtype={"player_id": str})
    excl = pd.read_csv(cdir / "exclusions_latest.csv", dtype={"player_id": str})
    prev_path = Path(outdir) / ".prev_board_mvp.csv"
    prev = pd.read_csv(prev_path, dtype={"player_id": str}) if prev_path.exists() else None
    if prev is not None and "through_week" in prev.columns and len(prev) and int(prev["through_week"].iloc[0]) >= week:
        prev = None   # not an earlier week's board (first run of a replay folder)
    board = pd.read_csv(Path(outdir) / "board_mvp_latest.csv", nrows=1)

    schedule = load_schedule(season) if schedule is None else schedule
    if as_of is None:
        as_of = freshness.replay_as_of(schedule, week) if inputs.get("replay") else datetime.now(timezone.utc).date()

    # Coverage first: its matched leaders feed freshness's cross-check
    if leaders is None:
        leaders = coverage.fetch_leaders(
            season, config.COVERAGE_STATS, config.COVERAGE_SOURCE_URL, config.COVERAGE_FETCH_LIMIT,
            config.COVERAGE_TOP_N, config.CHECKS_CACHE, config.CHECKS_USER_AGENT, config.CHECKS_TIMEOUT_S,
            config.CHECKS_REQUEST_GAP_S)
    from src.publish.stats import ESPN_TEAM_CODES
    team_map = {espn: ours for ours, espn in ESPN_TEAM_CODES.items()}
    cov = coverage.check(leaders[0], leaders[1], pool, excl, config.COVERAGE_STATS, team_map,
                         config.COVERAGE_ALIASES, config.COVERAGE_WARN_RANK)
    # The source is season-to-date today; a replay of an earlier week would always look behind it.
    cross = None if inputs.get("replay") else cov.details.get("leader_games")
    fresh = freshness.check(inputs, schedule, as_of, config.FRESHNESS_MAX_LAG_DAYS, config.FRESHNESS_SKIP_GAMES,
                            cross, config.FRESHNESS_CROSSCHECK_GAMES)
    exc = exclusions.check(excl, pool, prev)

    results = [fresh, exc, cov]
    report = {
        "status": worst(*(r.status for r in results)),
        "sport": "NFL", "season": season, "through_week": week, "as_of": as_of.isoformat(),
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "replay": bool(inputs.get("replay")),
        "board": {"through_week": int(board["through_week"].iloc[0]), "updated_utc": str(board["updated_utc"].iloc[0])},
        "thresholds": {"FRESHNESS_MAX_LAG_DAYS": config.FRESHNESS_MAX_LAG_DAYS, "COVERAGE_TOP_N": config.COVERAGE_TOP_N,
                       "COVERAGE_WARN_RANK": config.COVERAGE_WARN_RANK},
        "checks": [r.to_dict() for r in results],
    }
    (cdir / "checks_latest.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (cdir / "checks_latest.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report: dict) -> str:
    st = report["status"]
    lines = [f"## {ICON[st]} NFL board checks: {st}",
             f"{report['season']} Week {report['through_week']}, checked {report['checked_utc']} UTC "
             f"(as of {report['as_of']}){' (replay)' if report['replay'] else ''}", "",
             "| Check | Status | Summary |", "|---|---|---|"]
    for c in report["checks"]:
        lines.append(f"| {c['name'].capitalize()} | {ICON[c['status']]} {c['status']} | {c['summary']} |")
    issues = [(c["name"], m) for c in report["checks"] for m in c["messages"] if m["level"] in ("FAIL", "WARN")]
    if issues:
        lines += ["", "### Needs review"]
        lines += [f"- {ICON[m['level']]} **{m['level']}** ({name}): {m['text']}" for name, m in issues]
    info = [m["text"] for c in report["checks"] for m in c["messages"] if m["level"] == "INFO"]
    if info:
        lines += ["", "### Notes"] + [f"- {t}" for t in info]
    cov = next(c for c in report["checks"] if c["name"] == "coverage")
    if cov["details"].get("leaders"):
        lines += ["", "### Coverage (independent source: ESPN)", "", "| Stat | # | Leader | Value | Model | Status |",
                  "|---|---|---|---|---|---|"]
        for r in cov["details"]["leaders"]:
            lines.append(f"| {r['stat']} | {r['pos']} | {r['leader']} ({r['team']}) | {r['value']} | {r['note']} | "
                         f"{ICON[r['status']]} {r['status']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=config.CURRENT_YEAR)
    p.add_argument("--outdir", type=Path, default=None, help="board folder (default predictions/{season})")
    p.add_argument("--as-of", type=date.fromisoformat, default=None,
                   help="check as if run on this date (default: today; for a replay, the day after its week)")
    a = p.parse_args()
    outdir = a.outdir or config.PREDICTIONS / str(a.season)
    report = run(outdir, a.as_of)
    md = (checks_dir(outdir) / "checks_latest.md").read_text(encoding="utf-8")
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md + "\n")
    if report["status"] == "FAIL":
        for c in report["checks"]:
            for m in c["messages"]:
                if m["level"] == "FAIL":
                    print(f"::error title=Board check failed ({c['name']})::{m['text']}")
        raise SystemExit("Board checks FAILED: nothing was published. See checks_latest.md above.")


def gate(outdir: Path) -> CheckResult:
    """For --publish-only: PASS/WARN checks for exactly this board, else FAIL with the reason."""
    res = CheckResult("gate")
    path = checks_dir(outdir) / "checks_latest.json"
    if not path.exists():
        res.add("FAIL", f"No {path}: run python -m src.checks.run_checks first (or --skip-checks for a local replay).")
        return res
    rep = json.loads(path.read_text(encoding="utf-8"))
    board = pd.read_csv(Path(outdir) / "board_mvp_latest.csv", nrows=1)
    cur = {"through_week": int(board["through_week"].iloc[0]), "updated_utc": str(board["updated_utc"].iloc[0])}
    if rep.get("board") != cur:
        res.add("FAIL", f"checks_latest.json is for board {rep.get('board')}, not this board {cur}: rerun the checks.")
    elif rep["status"] == "FAIL":
        res.add("FAIL", "The board checks FAILED for this board; not publishing.")
    return res


if __name__ == "__main__":
    main()
