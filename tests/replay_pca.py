"""Simulate the 2026 MLB failure (Pete Crow-Armstrong off every board) on a real NFL replay. Run by hand, from the
repo root (it fetches nflverse and the independent source, so it isn't part of pytest):

    python -m tests.replay_pca --outdir <scratch> [--season 2026 --week 11]

(a) stale: score Week N-1, then a "Week N" run that is fed Week N-1's stats again, checked as of Week N's Tuesday.
(b) join miss: score Week N-1, then Week N with the model's No. 1 removed from player_records (his team record
    fails to join, as a team-code mismatch would do). Production code has no test hooks; this monkeypatches.
Both must FAIL and name the week / the player. Exit code 0 only if both did.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.Predictions import predict_current as pc
from src.checks import freshness, run_checks


def score(season: int, week: int, outdir: Path) -> pd.DataFrame:
    pc.run(season, week, outdir, publish=False)
    return pd.read_csv(outdir / "board_mvp_latest.csv", dtype={"player_id": str})


def show(title: str, outdir: Path, as_of=None) -> dict:
    report = run_checks.run(outdir, as_of)
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    print((outdir / "checks" / "checks_latest.md").read_text(encoding="utf-8"))
    return report


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--week", type=int, default=11)
    a = ap.parse_args()
    s, w = a.season, a.week
    ok = True

    # (a) stale data
    da = a.outdir / "a_stale"
    shutil.rmtree(da, ignore_errors=True)
    score(s, w - 1, da)                     # last week's real run
    score(s, w - 1, da)                     # "this week's" run, fed last week's stats
    as_of = freshness.replay_as_of(run_checks.load_schedule(s), w)
    rep = show(f"(a) STALE: Week {w} run fed Week {w - 1}'s stats, checked as of {as_of}", da, as_of)
    fails = [m["text"] for c in rep["checks"] for m in c["messages"] if m["level"] == "FAIL"]
    ok &= rep["status"] == "FAIL" and any(f"Week {w}" in t for t in fails)

    # (b) join miss on the current No. 1
    db = a.outdir / "b_join_miss"
    shutil.rmtree(db, ignore_errors=True)
    score(s, w - 1, db)
    real = pc.build_board(s, w)[0]
    top = real.iloc[0]
    print(f"\nForcing a join miss for the model's Week {w} No. 1: {top['player_name']} ({top['team']}), "
          f"player_id {top['player_id']}")
    orig = pc.player_records

    def broken(weekly, results, week):
        rec = orig(weekly, results, week)
        return rec[rec["player_id"] != top["player_id"]]

    pc.player_records = broken
    try:
        score(s, w, db)
    finally:
        pc.player_records = orig
    rep = show(f"(b) JOIN MISS: {top['player_name']} dropped by a failed team-record join", db)
    fails = [m["text"] for c in rep["checks"] for m in c["messages"] if m["level"] == "FAIL"]
    ok &= rep["status"] == "FAIL" and any(top["player_name"] in t or top["player_key"] in t for t in fails)

    print(f"\nPCA simulation: {'both FAILED as they should' if ok else 'NOT CAUGHT'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
