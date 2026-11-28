"""Email the board-checks summary through Resend (the same channel as stinger-website's social drafts).

The weekly workflow runs this only when the checks FAIL: no board is committed then, so no social draft (which
normally carries the summary) is made. Needs RESEND_API_KEY and SOCIAL_EMAIL_TO (repo secrets); without them it
prints a warning and exits 0. SOCIAL_EMAIL_FROM overrides the sender, as in social-draft.mjs.

Run:
    python -m src.checks.notify [--season 2026] [--outdir DIR] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import config

DEFAULT_FROM = "Stinger Social <onboarding@resend.dev>"


def build_email(report: dict, md: str, run_url: str | None) -> dict:
    fails = [m["text"] for c in report["checks"] for m in c["messages"] if m["level"] == "FAIL"]
    subject = (f"Stinger NFL board checks {report['status']}: Week {report['through_week']} "
               f"{'not published' if report['status'] == 'FAIL' else 'published'}")
    if fails:
        subject += f" ({fails[0][:80]})"
    text = md + (f"\nWorkflow run: {run_url}\n" if run_url else "")
    return {"subject": subject, "text": text}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--season", type=int, default=config.CURRENT_YEAR)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="print the email instead of sending it")
    a = p.parse_args()
    cdir = (a.outdir or config.PREDICTIONS / str(a.season)) / config.CHECKS_DIRNAME
    report = json.loads((cdir / "checks_latest.json").read_text(encoding="utf-8"))
    md = (cdir / "checks_latest.md").read_text(encoding="utf-8")
    run_url = None
    if os.environ.get("GITHUB_RUN_ID"):
        run_url = (f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                   f"{os.environ.get('GITHUB_REPOSITORY')}/actions/runs/{os.environ['GITHUB_RUN_ID']}")
    email = build_email(report, md, run_url)
    if a.dry_run:
        print(f"Subject: {email['subject']}\n\n{email['text']}")
        return
    key, to = os.environ.get("RESEND_API_KEY", "").strip(), os.environ.get("SOCIAL_EMAIL_TO", "").strip()
    if not key or not to:
        print("[WARN] RESEND_API_KEY / SOCIAL_EMAIL_TO not set: checks email skipped.")
        return
    import requests
    r = requests.post("https://api.resend.com/emails", timeout=30,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json={"from": os.environ.get("SOCIAL_EMAIL_FROM") or DEFAULT_FROM,
                            "to": [t.strip() for t in to.split(",") if t.strip()],
                            "subject": email["subject"], "text": email["text"]})
    if r.status_code >= 300:
        # Never echo the response body: keep the key and the address out of the public log
        raise SystemExit(f"Checks email failed: HTTP {r.status_code}")
    print(f"Checks email sent: {email['subject']}")


if __name__ == "__main__":
    main()
