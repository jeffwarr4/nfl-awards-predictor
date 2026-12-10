"""
Language rules for everything we generate (board chips and Whys, captions, reel scripts). Dec 2026 repositioning:
the board shows whose numbers look like past MVP vote-getters. It never predicts a winner.

Allowed: "numbers look like past MVP front-runners / vote-getters", "front-runner", "in the conversation",
"dark horse", "strongest statistical case".
Never: "will win", "predict" (any form), "projected winner", "our pick", "favorite", "lock", or any probability, %,
odds, chances or betting language. A stat percentage is fine ("a 68% completion rate", "save percentage"); win % is
not (say the record). Two of our own phrases are allowed: "not a prediction" and "projected to a 17-game pace".

probability_language(text) returns the hits, empty when the text is clean. The reel script (reel_script.problems),
the chips and the caption all run it.
"""

from __future__ import annotations

import re
from typing import List

# A percentage is fine when it's a shooting/completion/strikeout/save stat ("60% from the field", "a 68%
# completion rate", "K%"); those spans are removed before FORBIDDEN runs. Anything else with % or "percent" is
# treated as a probability, and win % is always out (say the record instead).
STAT_PCT = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|percent)\s+(?:from (?:the field|the floor|three|deep|downtown|the line|beyond the arc)"
    r"|on (?:threes|3s|free throws|his shots|his passes)|shooting|of his (?:passes|shots|throws|attempts)"
    r"|(?:completion|save)s?(?:\s+(?:percentage|rate))?|strikeouts?|K\b)"
    r"|\b(?:shooting|shoots|shot|hitting|hits|making|completing|completes|completed|converting)\s+(?:a |at |just |over |under |nearly |about )?"
    r"\d+(?:\.\d+)?\s*(?:%|percent)"
    r"|\b(?:field[- ]goal|three[- ]point|3-point|free[- ]throw|completion|shooting|save|strikeout|FG|3P|3PT|FT|Comp|K|SV)\s*"
    r"(?:%|percentage|percent)",
    re.IGNORECASE,
)

# Our own phrases that would otherwise trip the check (the board footer's wording)
ALLOWED = re.compile(r"\bnot a prediction\b|\bprojected to a (?:full )?17-game (?:pace|season)\b", re.IGNORECASE)

# Probability, odds, betting and win-% words, and prediction / pick language. Word-bounded so "better",
# "between", "block" or "locker" don't trip it.
FORBIDDEN = re.compile(
    r"%|\bpercent|\bprobab|\bodds\b|\bchances?\b|\blikel(y|ihood)\b|\bfavou?rites?\b|\bbet(s|ting)?\b"
    r"|\bwager|\bparlay|\bsportsbook|\bline(s)? (move|movement)|\blongshot|\block\b|\bpayout"
    r"|\bwill win\b|\bgoing to win\b|\bpredict\w*|\bprojected (?:winner|mvp)\b|\bour pick\b|\bpick to win\b",
    re.IGNORECASE,
)
WIN_PCT = re.compile(r"\bwin(?:ning)?\s*(?:%|percent|percentage|pct)", re.IGNORECASE)


def probability_language(text: str) -> List[str]:
    """Probability / odds / betting / prediction / win-% words in text, after allowing stat percentages and our own
    footer phrases. Empty when the text is clean."""
    text = ALLOWED.sub(" ", text or "")
    hits = [m.group(0) for m in WIN_PCT.finditer(text)]
    hits += [m.group(0) for m in FORBIDDEN.finditer(STAT_PCT.sub(" ", WIN_PCT.sub(" ", text)))]
    return hits
