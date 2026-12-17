# config.py
# ---------------------------------------------------------------
# Single source of truth for the nfl-awards-predictor project.
# Every script imports from here — no hardcoded years or paths elsewhere.
# ---------------------------------------------------------------

import os
from pathlib import Path

# ── Active year ───────────────────────────────────────────────────
CURRENT_YEAR = 2026      # season being predicted RIGHT NOW
TRAIN_START  = 2000      # first season of training data
TRAIN_END    = 2025      # last season with a complete AP MVP vote

# ── Directory layout ──────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent
DATA_RAW    = ROOT_DIR / "data" / "raw"
DATA_PROC   = ROOT_DIR / "data" / "processed"
MODELS_DIR  = ROOT_DIR / "models"
PREDICTIONS = ROOT_DIR / "predictions"
FONTS_DIR   = ROOT_DIR / "assets" / "fonts"

PLAYER_STATS_CSV = DATA_RAW / "player_season_stats.csv"
MVP_WINNERS_CSV  = DATA_RAW / "mvp_winners.csv"
MVP_VOTES_CSV    = DATA_RAW / "mvp_votes.csv"      # PFR vote tables, offensive players only
TRAINING_CSV     = DATA_PROC / "training_data.csv"

CURRENT_PRED_DIR = PREDICTIONS / str(CURRENT_YEAR)
CANDIDATES_CSV   = PREDICTIONS / "nfl_candidates.csv"   # fetched by stinger-assets

# Background for the weekly board graphic (1080×1350). If missing,
# render_graphics.py draws a plain dark placeholder.
BOARD_BACKGROUND = ROOT_DIR / "MVP Awards NFL.png"

# "On the Bubble" slide (ranks BUBBLE_RANKS). Background + overlay + slot geometry
# come from src/publish/make_bubble_bg.py; the overlay is composited over headshots.
BUBBLE_BACKGROUND = ROOT_DIR / "MVP Bubble NFL.png"
BUBBLE_OVERLAY    = ROOT_DIR / "MVP Bubble NFL overlay.png"
BUBBLE_SLOTS      = ROOT_DIR / "assets" / "bubble_slots.json"

# Sibling repo with headshots/logos. CI checks it out and sets the env var.
STINGER_ASSETS_DIR = Path(os.environ.get(
    "STINGER_ASSETS_DIR",
    str(ROOT_DIR.parent / "stinger-assets"),
))

# ── Model ─────────────────────────────────────────────────────────
# "vote_share": label = received any MVP vote, sample weight 1 + 20*share
#               for vote-getters (backtest: winner #1 58%, top-3 85%, top-5 96%).
# "winner":     label = won MVP (the 2025 model; 54% / 81% / 85%).
# Both can be trained side by side; MODEL_TARGET picks the one predict uses.
MODEL_TARGET  = "vote_share"
TARGETS       = ("vote_share", "winner")
SHARE_WEIGHT  = 20.0
RANDOM_STATE  = 42

FEATURES = [
    "games", "attempts", "completions",
    "passing_yards", "passing_tds", "passing_interceptions", "passing_epa", "passing_cpoe",
    "rushing_yards", "rushing_tds", "rushing_epa",
    "receiving_yards", "receiving_tds", "receiving_epa",
    "pass_ypg", "rush_ypg", "recv_ypg",
    "win_pct",
    "td_int_ratio",
    "is_qb", "is_rb", "is_wr",
    "win_pct_scaled", "games_weighted_win", "efficiency_win",
]

def model_path(target: str = MODEL_TARGET) -> Path:
    return MODELS_DIR / f"nfl_mvp_{target}.joblib"

def metrics_path(target: str = MODEL_TARGET) -> Path:
    return MODELS_DIR / f"metrics_{target}.json"

# ── In-season scoring ─────────────────────────────────────────────
SEASON_GAMES        = 17      # counting stats are projected to this pace
MIN_TEAM_GAME_SHARE = 0.60    # must have played ≥60% of his team's games
BOARD_POSITIONS     = ("QB", "RB", "WR")   # WR added 2026: backtest winner ranks unchanged
TOP_N               = 10
# Saved board depth. 2010–2025 replay: every eventual winner was top-15 by Week 8,
# every top-5 vote finisher top-26 from Week 8 on; top 30 covers 98–100% from Week 4.
BOARD_DEPTH         = 30
BUBBLE_RANKS        = (11, 15)  # inclusive; the "On the Bubble" slide
CANDIDATE_POOL      = 30      # headshots pre-queued for everyone on the saved board
ARCHIVES_TO_KEEP    = 4

# ── Weekly reel (src/publish/render_reel.py) ──────────────────────
# One story per week as a silent 1080×1920 MP4 plus a narration script Jeff voices over in Instagram.
# Reworked Nov 2026: the first reels lost most viewers in the hook (NHL: ~6 of 27 s watched), so the video is
# ~20 s, frame 0 already shows the player, rank and hook, and it ends on a comment question, not a spoken URL.
REEL_MODEL     = "claude-opus-5-5"   # narration script (chips/captions stay on Haiku)
REEL_SIZE      = (1080, 1920)
REEL_FPS       = 30
# (scene, start s, end s). The script's beats are labelled with these windows, so they stay in sync.
REEL_SCENES    = (("hook", 0, 3), ("proof", 3, 13), ("context", 13, 16), ("ask", 16, 20))
REEL_HOLD_S    = 1         # last frame held so a slightly long voiceover isn't cut off
REEL_SAFE_TOP    = 250     # px kept clear of the platform UI (top bar)
REEL_SAFE_BOTTOM = 400     # px kept clear at the bottom (caption, buttons)
REEL_SAFE_LEFT   = 60
REEL_SAFE_RIGHT  = 120     # Instagram's like/comment/share column
REEL_WORDS     = (40, 50)  # narration length across all four beats
REEL_PROOF_MAX_WORDS = 26  # the proof beat: short sentences, one fact each (a 31-word NBA proof read as wordy)
REEL_WPS       = 3.0       # speaking pace for each beat's word target
REEL_HOOK_MAX_WORDS = 10   # the first beat: one natural sentence, no "No." ("Dak Prescott climbed from 17 to 10 in three weeks.")
REEL_ASK_MAX_WORDS  = 14   # the last beat: one comment question
# Story picker thresholds (src/publish/reel_story.py)
REEL_TOP_SPOTS = 5         # "top 5" for the climber and drop stories
REEL_MIN_CLIMB = 2         # spots gained to count as a top-5 climber
REEL_MIN_DROP  = 3         # spots lost by a former top-5 player to count as a drop
REEL_LOOKBACK_WEEKS = 3    # the "then" in then-vs-now: up to this many weeks back (or the path hook's week)
# What drove the move, told to the script (reel_script.story_frame): a key rate for his position (stats.RATE_COLS)
# whose change clears BOTH its REEL_MIN_CHANGE thresholds (relative to the earlier value, and absolute), in the
# direction of his move, makes it his own production; otherwise a team win rate in the window at least
# REEL_TEAM_SWING above (or below) its rate before the window, over 3+ team games, makes it the team; otherwise his
# numbers "held steady" and the players around him moved. Only a change that clears its thresholds may be cited as
# a reason (the proof beat, the then -> now cards). 2026 Week 11: Dak's rating 93.2 -> 101.0 (+7.8, 8%) is his own
# production; 2026 Week 14: Goff's pass yards a game 271.6 -> 274.8 (+3.2, 1%) is not a reason.
REEL_MIN_CHANGE = {               # stat: (min relative change, min absolute change)
    "passer_rating": (0.05, 5.0),
    "td_int":        (0.15, 1.0),
    "pass_ypg":      (0.05, 15.0),
    "total_ypg":     (0.05, 15.0),
    "rush_ypg":      (0.10, 10.0),
}
REEL_TEAM_SWING = 0.25
# Players fans know by a short name: saying it counts as saying the full name (accents don't matter).
REEL_NICKNAMES: dict = {}

# ── Board checks (src/checks/) ────────────────────────────────────
# Three guardrails run after scoring and before anything publishes (chips, graphics, commit, reel), added Nov 2026
# after MLB's 2026 board missed Pete Crow-Armstrong (the eventual unanimous MVP) until Aug 5: an exclusion bug plus
# stale data that nothing noticed. A FAIL stops the publish steps; WARNs are listed for review and never block.
# Outputs: predictions/{season}/checks/ (checks_latest.json/.md, exclusions_latest.csv, pool_latest.csv,
# inputs_latest.json). `predict_current --skip-checks` is for local replays only; the workflow never passes it.
CHECKS_DIRNAME = "checks"                  # predictions/{season}/checks/
CHECKS_CACHE   = DATA_RAW / "checks_cache"  # independent-source responses, one folder per fetch date (gitignored)

# 1. Freshness: the latest week whose last scheduled game was at least this many days before the run must be in
# the stats (a Tuesday run expects the week that ended Monday night). Schedule gamedays are fixed in advance, so
# stale scores can't move the target. A canceled game that will never be played goes in FRESHNESS_SKIP_GAMES.
FRESHNESS_MAX_LAG_DAYS     = 1
FRESHNESS_SKIP_GAMES: tuple = ()           # nflverse game_ids, e.g. "2026_17_BUF_CIN"
FRESHNESS_CROSSCHECK_GAMES = 1             # WARN if the independent source shows this many more games for most leaders

# 2. Exclusions: every player dropped from the candidate pool is logged with the rule. Configured rules are
# BOARD_POSITIONS, MIN_TEAM_GAME_SHARE and this list (player_id -> reason); anything else (a join miss, a
# missing id) is flagged, and FAILs if the player was on last week's board.
EXCLUDE_PLAYERS: dict = {}

# 3. Coverage: top COVERAGE_TOP_N in each headline stat from a source independent of nflverse (ESPN's stats JSON;
# Pro-Football-Reference returns 403 to scripts), matched to the model's pool. Missing and not excluded by a
# configured rule = FAIL; ranked below COVERAGE_WARN_RANK = WARN. If the source is down or changed: WARN, carry on.
COVERAGE_SOURCE_URL = ("https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/statistics/byathlete"
                       "?season={season}&seasontype=2&limit={limit}&sort={sort}:desc")
COVERAGE_FETCH_LIMIT = 50                  # athletes per request; scrimmage yards = the rushing + receiving union
COVERAGE_STATS = {                         # stat: (label, ESPN sort keys fetched, ESPN fields summed)
    "passing_yards":   ("Passing yards",   ("passing.passingYards",),       ("passing.passingYards",)),
    "passing_tds":     ("Passing TDs",     ("passing.passingTouchdowns",),  ("passing.passingTouchdowns",)),
    "scrimmage_yards": ("Scrimmage yards", ("rushing.rushingYards", "receiving.receivingYards"),
                        ("rushing.rushingYards", "receiving.receivingYards")),
    "total_tds":       ("Total TDs",       ("scoring.totalTouchdowns",),    ("scoring.totalTouchdowns",)),
}
COVERAGE_TOP_N     = 5
# WARN when a leader is in the pool but ranked below this, per stat; None = presence only (FAIL/RULE, never WARN).
# Set Nov 2026 from 23 replay weeks (2025 Wk 4-18, 2026 Wk 4-11): rank 15 warned every week (7.7 a week; Dak sat
# 16-20 all of 2025); off the 30-deep board for the yardage/passing stats and presence-only for total TDs
# (goal-line backs: 27% of top-5 TD leaders rank 31+) warned in 8 of 23 weeks, 0.5 a week.
COVERAGE_WARN_RANK = {"passing_yards": 30, "passing_tds": 30, "scrimmage_yards": 30, "total_tds": None}
COVERAGE_ALIASES: dict = {}                # ESPN display name -> nflverse display name, for nicknames
CHECKS_USER_AGENT  = "awards-checks/1.0 (python-requests; weekly, a few requests)"
CHECKS_REQUEST_GAP_S = 1.0
CHECKS_TIMEOUT_S     = 20

# ── Tiers (src/tiers.py) ──────────────────────────────────────────
# Dec 2026 repositioning: the board shows whose numbers look like past MVP vote-getters ("Whose numbers look like an
# MVP's?"), in tiers; exact ranks are secondary. Not a prediction: voter sentiment sits outside the data.
# Tiers are rank bands (Jeff, Dec 2026: "5, 5 and 5 is cleaner"); the old ranks 11-15 bubble becomes On the Bubble.
# Score-based cutoffs were tried first (scripts/tier_backtest.py, quantiles of past finishers' scores) but put 5-10
# players in Front Runners most weeks. The backtest still scores these bands honestly against past MVP voting
# (in-season replays of 2010-2025, each season scored by a model trained without it): docs/tier-backtest.md.
TIER_RANKS = {"front_runner": (1, 5), "conversation": (6, 10), "bubble": (11, 15)}   # inclusive
TIER_LABELS = {"front_runner": "Front Runners", "conversation": "In the Conversation", "bubble": "On the Bubble"}

# Dark horse: the player in the Conversation tier (outside Front Runners) whose logit rose the most over the last
# DARK_HORSE_WEEKS weekly boards, by at least DARK_HORSE_MIN_RISE; at most one a week. Plus DARK_HORSE_OVERRIDES
# (player names, at most one). Measured from the numbers only: there is no buzz/attention measure.
DARK_HORSE_WEEKS     = 3
DARK_HORSE_MIN_RISE  = 1.0
DARK_HORSE_OVERRIDES: tuple = ()

# ── Reel story picker: tier-era stories (src/publish/reel_story.py) ──
REEL_LATE_SEASON_WEEK = 12   # from this week on, a mover needs REEL_LATE_MIN_MOVE spots to be the story
REEL_LATE_MIN_MOVE    = 3
REEL_H2H_GAP_RATIO    = 0.5  # head_to_head: No. 2 vs No. 3 only when their gap is under this share of No. 1 vs No. 2's
REEL_HOOK_MAX_WORDS_PAIR = 12   # hook cap for two-name stories (head_to_head, what_if)
# Posting checklist (reel_script.txt): 1-2 active fan accounts to tag for the featured team, team code -> handles.
# Jeff fills these in; with none for a team the checklist leaves a reminder.
FAN_ACCOUNTS: dict = {}      # e.g. {"SF": ["@49ersfanaccount", "@ninersnation"]}

# Story menu (reel_story.story_menu): every candidate story this week, ranked by these weights; the rotation rule
# then takes the first that isn't last week's type (tier changes and new No. 1s may repeat). Positional outliers and
# notable players outside the top 10 rank above a routine mover and below a tier change or a new No. 1.
REEL_STORY_WEIGHTS = {
    "tier_change": 100, "new_no1": 90, "back_to_no1": 90,
    "positional_outlier": 70, "notable_outside": 65,
    "top5_climber": 50, "bubble_breakthrough": 48, "top5_drop": 45,
    "dark_horse": 40, "case_for": 30, "head_to_head": 20,
}
# positional_outlier: the only player at his position in the top 10 or the Front Runners, or the only non-QB in the
# Front Runners. Rarer positions first; the same player isn't an outlier story again for this many weeks.
REEL_OUTLIER_POSITIONS = ("WR", "RB")
REEL_OUTLIER_COOLDOWN_WEEKS = 4
# notable_outside: a well-known player outside the top 10, and the model's honest reason (src/explain.py: the
# counterfactual that closes most of his gap to No. 10). Jeff maintains NOTABLE_PLAYERS (names as on the board);
# last season's winner and top NOTABLE_FROM_HISTORY_TOP vote-getters (data/raw/mvp_votes.csv) are added automatically.
# The reason must close at least NOTABLE_MIN_SHARE of the gap and NOTABLE_MIN_LEAD times the next reason's share;
# otherwise (or when the reason is a model quirk, e.g. more production lowering the score) the story isn't made and
# the reel flags it instead.
NOTABLE_PLAYERS = ["Caleb Williams"]
NOTABLE_FROM_HISTORY_TOP = 5
NOTABLE_MIN_SHARE = 0.5
NOTABLE_MIN_LEAD  = 1.5

# League and voter-history claims the reel may make: only these, word for word or a close paraphrase
# (reel_script.history_claim_problems). Each has a source note, and a "check" that tests it against
# data/raw/mvp_winners.csv (render_reel.verify_facts; tests/test_reel_script.py asserts every one holds).
VERIFIED_FACTS = [
    {"fact": "No wide receiver has won the AP NFL MVP award.",
     "source": "AP NFL MVP winners 1957-2025, data/raw/mvp_winners.csv (Pro-Football-Reference): no WR among 70 winners",
     "check": {"no_winner_position": "WR"}},
    {"fact": "No non-quarterback has won the AP NFL MVP award since Adrian Peterson in 2012.",
     "source": "data/raw/mvp_winners.csv: every winner 2013-2025 is a QB; Peterson (RB) won in 2012",
     "check": {"last_non_qb": [2012, "Adrian Peterson"]}},
    {"fact": "Every AP NFL MVP since 2013 has been a quarterback.",
     "source": "data/raw/mvp_winners.csv: 2013-2025 winners are all QBs",
     "check": {"all_qb_since": 2013}},
]
