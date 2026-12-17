# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An NFL MVP predictor: trains on 2000–2025 season stats + AP MVP vote tables, scores the live season weekly,
and publishes a top-10 board (CSV for a Google Sheet, an AI-written chip/why/caption, and a rendered 1080×1350
social graphic), a 30-deep board CSV, and a second "On the Bubble" slide for ranks 11–15. Mirrors the patterns of the sibling `mlb-awards-predictor` repo; headshots and logos come from
the sibling `stinger-assets` repo. The 2026 rebuild rationale and backtests are in
`docs/nfl-2026-evaluation-and-plan.md`.

## Environment

- Venv lives outside the repo: `C:\DevVenvs2\nfl-awards-predictor-venv\Scripts\python.exe`. The in-repo `.venv`
  points at a Python install that no longer exists.
- `pip install -r requirements.txt`. scikit-learn is pinned because `models/*.joblib` are pickled pipelines.
- `ANTHROPIC_API_KEY` enables chips and captions; without it they are skipped with a warning (not an error).
- `STINGER_ASSETS_DIR` overrides the default `../stinger-assets` path for headshots/logos.

## Commands

No test suite or linter. Every script runs as a module from the repo root (imports rely on it):

```bash
python -m src.data_acquisition.fetch_mvp_history   # PFR scrape -> data/raw/mvp_winners.csv (needs lxml)
python -m src.data_acquisition.fetch_player_stats  # nflreadpy, TRAIN_START..TRAIN_END -> data/raw/player_season_stats.csv
python -m src.preprocessing.merge_datasets         # + winners + data/raw/mvp_votes.csv -> data/processed/training_data.csv
python -m src.modeling.train_model                 # both targets; prints leave-one-season-out winner-rank table
python -m src.modeling.train_model --target winner
python -m src.Predictions.predict_current          # live board + candidates + chips + graphic + caption
python -m src.Predictions.predict_current --season 2025 --through-week 4 --outdir <scratch> --no-publish  # replay
python -m src.publish.render_graphics              # re-render from predictions/{year}/top10_mvp_latest.csv
python -m src.publish.generate_chips               # likewise; generate_captions too
python -m src.publish.render_reel [--outdir DIR] [--frames-only] [--no-script]   # weekly reel from a board folder
python -m src.checks.run_checks [--outdir DIR] [--as-of YYYY-MM-DD]   # board checks on a scored board
python -m src.Predictions.predict_current --publish-only   # publish a board --no-publish wrote, once checked
python -m src.Predictions.predict_current --season 2026 --through-week 11 --outdir <scratch> --skip-checks  # local replay
python -m tests.replay_pca --outdir <scratch>   # simulates stale data + a join miss; both must FAIL
python -m scripts.tier_backtest [--rebuild]     # tier scorecard vs past MVP voting -> docs/tier-backtest.md
python -m src.publish.render_reel --what-if "player=Jahmyr Gibbs,miss_games=2"   # manual what-if reel
python -m src.publish.render_reel --story <story_*.json>   # one-off; story_type numbers_vs_narrative for [YOUR TAKE]
```

`mvp_winners.csv` is hand-maintained for recent seasons (2025 Stafford was added by hand); re-running the PFR
scraper overwrites it.

## Architecture

**`config.py` is the single source of truth** — years (`CURRENT_YEAR`, `TRAIN_START`, `TRAIN_END`), all paths,
the feature list, `MODEL_TARGET`, and the in-season knobs. Bump `CURRENT_YEAR`/`TRAIN_END` each season; nothing
else hardcodes a year.

**Feature engineering lives only in `src/features.py`** (`clean_name`, `add_derived_features`, `feature_matrix`),
used by both merge/training and live scoring. `feature_matrix` reindexes to `config.FEATURES` and fills missing
columns with 0 — a feature added to the list but not computed silently becomes 0 rather than erroring.

**Two targets, one live.** `MODEL_TARGET = "vote_share"`: label = received any MVP vote, vote-getters weighted
`1 + 20*share`, `StandardScaler + LogisticRegression(C=0.5, class_weight="balanced")`. `"winner"` is last year's
winner-only model, kept trainable for comparison. Models and metrics are committed in `models/`
(`nfl_mvp_{target}.joblib`, `metrics_{target}.json` with per-season winner rank, `coefficients_{target}.csv`);
the weekly workflow does **not** retrain. Evaluation is leave-one-season-out on a QB/RB/WR board (`BOARD_POSITIONS`), reported as
winner #1 / top-3 / top-5 / mean rank — AUC is deliberately not reported (~1 positive per season).

**Live scoring (`predict_current.py`)** — order matters:
1. Weekly REG stats → season-to-date per player; team = most recent team (logo, label); `passing_cpoe` is an
   attempt-weighted mean across weeks, not a sum. `team_games` and `win_pct` come from `player_records`, by
   stint: a traded player gets his old team's games and results for his weeks there, then the new team's
   (2026 Cousins had been given MIN's 7-2 for nine Raiders games). Players on one team are unaffected.
2. Eligibility: QB/RB/WR with games ≥ 60% of *his team's* played games (survives byes; the old `games >= 8`
   gate emptied the board through Week 7). WRs were added in 2026: receiving yards carry the largest positive
   coefficient, and adding them to the 2000–2025 backtest changed no winner's rank (record-pace WRs land ~8–15).
3. Counting stats **and games** projected to a 17-game pace (`× 17 / team_games`) before scoring; rates
   aren't scaled. Without this the vote-trained model collapses early in the season.
4. Displayed stats are actual season-to-date values, not the projection. QB-only stats are blank for RBs.
5. Ranked by `model_score`; **no MVP % is displayed** (CSV or graphic). Pace-projected scores all sit at 0.99+,
   so a share-of-top-10 % was ~10% for everyone, and a softmax over logits gave #1 ~90% at Week 6. Don't
   reintroduce one without a calibration that holds up in-season.

**Outputs (`predictions/{year}/`)** — `top10_mvp_latest.csv` is the Google Sheet import; its column order is
`BOARD_COLS` in `predict_current.py` (a contract — don't rename casually). `board_mvp_latest.csv` is the same
columns `BOARD_DEPTH` (30) deep — a 2010–2025 replay showed every eventual winner top-15 by Week 8 and top-30
covering 98–100% of top-5 vote finishers from Week 4. Each has 4 rolling timestamped archives. After chips run,
`board_mvp_latest.csv` gets trailing `chips` (top 3, pipe-separated) and `why_blurb` (top-3 and bubble Whys) columns;
the stingercollectibles.com NFL page and home Trending read that file straight from GitHub (no Google Sheet).
`top10_mvp_latest.csv` keeps `BOARD_COLS` only: the Sheet imports it for the old Squarespace page (the old Squarespace site was replaced by the Cloudflare site on 2026-11-23, which doesn't read it; keep it until Squarespace is cancelled (early Dec 2026, the rollback window), then it can be retired). Plus
`chip_data/`, `graphics/mvp_board_{year}_wk{NN}.png` + `mvp_board_latest.png`,
`graphics/bubble_board_{year}_wk{NN}.png` + `bubble_board_latest.png`, `graphics/caption_mvp.txt` (covers
the two-slide carousel). `.prev_board_mvp.csv` (30 rows) is the movement baseline: it is rolled forward only
when `through_week` advances, so a same-week rerun keeps last week's arrows. Deleting it resets every row to NEW.
Until it first exists, the old 10-row `.prev_top10_mvp.csv` is read instead (and deleted on the first roll).

**Positioning and tiers (Dec 2026).** The board shows whose numbers look like past MVP vote-getters ("Whose numbers
look like an MVP's?"), never who will win: voter sentiment sits outside the data (2025: the model had Maye No. 1 and
Stafford No. 3; Stafford won). Tiers are rank bands (`TIER_RANKS`): Front Runners 1-5, In the Conversation 6-10, On
the Bubble 11-15; score cutoffs were tried first and put 5-10 players in Front Runners. `src/tiers.py` adds trailing
`tier`, `dark_horse` and `model_logit` (the score as log-odds, internal only) columns to `board_mvp_latest.csv`
(`top10_mvp_latest.csv` keeps `BOARD_COLS`). Dark horse: the biggest 3-week log-odds rise among ranks 6-10
(`DARK_HORSE_*`, plus `DARK_HORSE_OVERRIDES`), at most one; there is no attention measure. `scripts/tier_backtest.py`
(`python -m scripts.tier_backtest [--rebuild]`) replays 2010-2025 in season with leave-one-season-out models and
writes the honest scorecard `docs/tier-backtest.md` plus the front-runner profile. The main board is laid out by
tier (five hero cards, five Conversation rows, an On the Bubble teaser, a "Not a prediction" footer). **Language:**
`src/publish/language.py` (`probability_language`) is the one check for chips, captions and reel scripts: no "will
win", "predict", "projected winner", "our pick", "favorite", "lock", probability, %, odds, chances or betting words
(stat percentages and the footer's "not a prediction" / "projected to a 17-game pace" are allowed); a hit gets one
rewrite, then a warning. Opinion is never generated; it's Jeff's [YOUR TAKE] beat only.

**On the Bubble slide.** `render_bubble_graphic` pastes circular headshots for `BUBBLE_RANKS` into
`MVP Bubble NFL.png`, composites `MVP Bubble NFL overlay.png` (rings, gloss) over them, then draws badges and
labels. All geometry comes from `assets/bubble_slots.json`. `src/publish/make_bubble_bg.py` regenerates the
background, overlay and JSON and renders a reference preview. Bubble players get a Why (≤75 chars, enforced
in code; wrapped to two lines on the slide) but no chips, in the same `chip_data_latest.csv`.

**stinger-assets contract.** `player_key = firstname_lastname_team` (nflreadpy team code, lowercased) and must
equal `safe_filename(f"{name} {team}")` in `stinger-assets/sync_espn_headshots.py` (apostrophes/periods dropped,
hyphens split). `predictions/nfl_candidates.csv` (top 30 eligible — everyone on the saved board — so headshots
exist before a player climbs) is pulled by stinger-assets' daily sync (11:37 UTC, before the Tuesday run). Logos are ESPN-named and lowercase; nflreadpy `LA`/`WAS`
map to ESPN `lar`/`wsh` (`src/publish/stats.py: ESPN_TEAM_CODES`). The runner is case-sensitive; Windows isn't.

**Training-data gotchas.** nflverse labels 2000–2002 player rows with current franchise codes (`LV`/`LA`/`LAC`)
while schedules keep `OAK`/`STL`/`SD`; `fetch_player_stats.RELOCATED_TEAMS` bridges the win% join (previously
611 player-seasons, incl. Faulk 2000 and Gannon 2002, had win% silently zeroed). Same-name collisions in a season
(two Adrian Petersons in 2008) keep vote/winner labels only on the higher-volume player.

**Legacy.** `outputs/` and `docs/outputs/` (GitHub Pages copies of the 2025 Canva CSVs) are no longer written.

**Weekly reel (`src/publish/render_reel.py`).** One story per week as a silent 1080×1920 MP4 (20 s + 1 s hold)
plus a narration script Jeff voices over in Instagram (he adds the Captions sticker there; nothing is burned in);
posted first, the afternoon the board completes, with the static board the next day (order reversed
2026-11-24). Reworked Nov 2026 for retention, matching nba-awards-predictor: the first reels lost
viewers in the hook (NHL: ~6 of 27 s watched), so there are four scenes, `REEL_SCENES` hook 0–3 / proof 3–13 /
context 13–16 / ask 16–20. Frame 0 already shows the hook text, headshot, name and last week's rank (no fade-ins),
and the rank flips to this week's by 0.8 s. The reel ends on a comment question, not a spoken URL (the URL is small
on screen and ends the Instagram caption).
- `reel_story.story_menu` (pure; `tests/test_reel_story.py`, run `python -m pytest tests/`) lists every candidate
  ranked by `REEL_STORY_WEIGHTS`, and `pick_story` takes the first that passes the rotation rule. The menu is printed,
  saved as `story_menu` in `reel_meta.json`, and listed in the script file ("Other stories this week"), so Jeff can
  tell another one with a `--story` file naming its `story_type`. Default order (Dec 2026, tier era): tier_change (a
  player joins or leaves the Front Runners), new No. 1, **positional_outlier** (the only player at his position in
  the top 10 or the Front Runners, or the only non-QB among the Front Runners; `REEL_OUTLIER_POSITIONS` order, not the
  same player within `REEL_OUTLIER_COOLDOWN_WEEKS`; pill "ONLY WR IN OUR TOP 10"), **notable_outside** (below), movers (a climb of 2+
  within the Front Runners, 11+ into the top 10 = "into the conversation", a drop of 3+ within the Front Runners;
  from `REEL_LATE_SEASON_WEEK` on only moves of `REEL_LATE_MIN_MOVE`+), dark_horse, case_for (a Front Runner's two
  per-game stats vs the median past top-3 finisher at this point: `data/processed/frontrunner_profile.csv`), then
  head_to_head (the closest race among the Front Runners by log-odds gap, internal only; No. 1 vs No. 2 unless No. 2
  vs No. 3 is under `REEL_H2H_GAP_RATIO` of it). Rotation: a type isn't used two weeks running unless it's a tier
  change or a new No. 1 (`reel_meta.json` keeps `story_history`; a one-off reel's meta for a week replaces that
  week's weekly story, since it's what was posted).
- **notable_outside** (`src/explain.py`): a notable player outside the top 10 (`NOTABLE_PLAYERS`, which Jeff
  maintains, plus last season's winner and top `NOTABLE_FROM_HISTORY_TOP` vote-getters from `mvp_votes.csv`; the
  winner first, then by rank) and the model's honest reason. The scoring step writes `board_inputs_latest.csv` (the
  30 board players' raw season-to-date inputs) so the reel can rescore them: `gap_drivers` changes one thing at a
  time to No. 10's level (availability = all his team's games at his own rates, TD rate, yards a game with their
  attempts, INT rate, EPA a game, team record) and takes the one that closes the most of the log-odds gap. It must
  close `NOTABLE_MIN_SHARE` of it and lead the next by `NOTABLE_MIN_LEAD`, and it must be more production, not less;
  otherwise the story isn't made and the reel flags it (console, `flags` in the meta, top of the script file). The
  board's `why_blurb` is never the reason. 2026 Week 14: Caleb Williams No. 11's TD rate matched No. 10's, and the
  reason was his 3 missed games (the pace counts them as zeros), not his TD total. **Model quirk (Dec 2026):** more
  passing yards on the same attempts lowers every QB's score, and one fewer INT lowers a few QBs' (`passing_yards`
  and `td_int_ratio` have negative coefficients, collinear with attempts/EPA); realistic production never lowers
  it. `gap_drivers` treats a "less production closes the gap" reason as a quirk. The first board of a season is case_for No. 1.
  Manual stories: `--what-if "player=…,miss_games=N[,team_record=W-L]"` (`src/publish/what_if.py`: a missed game
  counts as a zero against the 17-game pace, because pace is projected by team games; the scenario board goes only to
  `reel/reel_<name>_scenario.csv`) and `--story` files with `story_type: "numbers_vs_narrative"` (`voter_fact`; a
  template outline with a [YOUR TAKE] beat Jeff records, never written by the generator, and a fact check against
  `mvp_winners.csv`). Every render writes `reel_cover.png` (frame 0, with the tier pill) and a posting checklist
  (set the cover; tag fan accounts from `FAN_ACCOUNTS`). Players are matched by `player_id`. A No. 1
  who held the spot on an earlier weekly board (`board_mvp_wkNN.csv`) is "back on top", not new; the script also gets
  the featured player's rank on each earlier weekly board (`load_history`, `rank_history`). Weeks 6–9 of 2026 were
  backfilled from git (each week's last board; Week 6 is the 10-row top 10, from before the 30-deep board). Hooks are
  short and lead with the number; for a climb, `season_lows` makes the hook his path when it's bigger than last
  week's move and at least 2 weeks back ("No. 30 → No. 3 in 3 weeks"; `hook_line_img` draws the "→").
- `reel_script.py` writes four timed beats in Jeff's first-person voice on `REEL_MODEL` (Opus 5.5, with the API's
  refusal fallback; chips stay on Haiku), plus the on-screen `question`, the Instagram caption and 5 hashtags. v3
  (Nov 2026) makes it flow: the hook names him in one natural sentence ("Dak Prescott climbed from 17 to 10 in three weeks."), the whole script uses ONE time window, the proof
  gives ONE reason after a lead-in that rotates by week (`PROOF_OPENERS`: "So what changed?", "Here's why.", "The reason?", "What happened?", offset per sport by `OPENER_OFFSET` so the three sports differ; the model may skip it when the hook makes the reason obvious, and `problems()` flags any other lead-in) in connected sentences (at most two numbers), the context is the gap to
  the milestone, and the ask is a yes/no or two-way question about it. `story_frame()` hands the script:
  - the window: the `comparison_row` week to now ("the last three weeks (Week 8 to Week 11), his last three
    games"), or "this week" with no earlier board; the hook's ranks are the window's
  - the driver: `player` if a rate (passer rating, TD to INT ratio, pass YPG for QBs; yards a game for RBs/WRs)
    changed meaningfully with his rank: past BOTH its `REEL_MIN_CHANGE` thresholds (relative and absolute; `meaningful()`);
    else `team` if the team's win rate in the window is `REEL_TEAM_SWING` above/below its
    rate before (3+ games); else `board` if he played no games in the window (a bye) and players ahead of him
    dropped; else `steady` ("his numbers held steady while others moved around him", naming who moved); `unclear`
    only with no earlier board, or when his rates moved against his rank. The script may only claim a cause the
    driver states, and may only cite a meaningful change (below-threshold rates are marked "(steady)"; the then →
    now cards put meaningful ones first). 2026 Week 14's Goff script gave pass yards 272 → 275 a game as the reason;
    it's the prompt's counter-example now, and `problems()` flags a proof that cites a below-threshold change.
  - `crossed()`: the players ahead of him at the window's start who are behind him now (or, for a drop, the
    reverse), from the window-start board
  - the milestone (`milestone()`): hold No. 1; catch No. 1 from No. 2-3; the top 3 from 4-5; the top 5 from 6-10;
    the top 10 from 11+
  `problems()` checks `REEL_WORDS` (40-50), the hook (≤ `REEL_HOOK_MAX_WORDS`, names him, no "our model", and reads like a fan saying it: "Jack Eichel jumped from 15 to 5 in one week." with a verb and bare numbers; `ROBOT_HOOK` flags a colon or "No." before a rank, and the team name before his name is left out as a tongue twister), the
  proof (≤ `REEL_PROOF_MAX_WORDS`), his full name (suffix optional, accents folded) or a `REEL_NICKNAMES` short
  name somewhere, no then/since/now without a time anchor in the same sentence (`unanchored_time`: "this week",
  "Week 8", "three weeks ago", "his last three games"...), a context that doesn't repeat the hook's ranks or name
  the No. 1 (unless it's a No. 1 story or he's No. 2-3), the last beat ending with "?", no stock phrases or "my
  model", no probability language (a completion % is fine, win % never), a positional_outlier saying what makes him the
outlier, no league or voter-history claim outside `VERIFIED_FACTS` (config; each has a source note and a check
against `mvp_winners.csv`, `render_reel.verify_facts`, tested), and 5 hashtags. The caption's site line is added in code (`caption_with_cta`): whatever site line the model wrote is cut off and "Full board at stingercollectibles.com." follows as its own sentence. The prompt carries seven style examples
  (Jeff's, edited to pass the checks; facts marked as examples only; 6 and 7 are positional_outlier JSN and
  notable_outside Caleb) and a labeled counter-example (the Goff line). One rewrite request; then `finish()` swaps in
  `fallback_question()` about the milestone ("Can Dak crack the top 5?"). The result, `reel_meta.json` and the script file keep the
  frame, `first_draft_problems` and `rewritten`. `render_reel --script-only` writes just the script and meta (for
  reviewing scripts on replays); a `--story` file without its own cards now gets the then-vs-now comparison too.
  Tests: `tests/test_reel_script.py`.
- The Proof scene: with a comparison, a "WEEK 8 → WEEK 11" label and 3 then → now cards (`then_now_cards`: the
  team record unless he was traded, then the position's rates that moved most, by relative change; the NFL model's
  passing terms overlap, so cards aren't ranked by model weight as the NBA reel's are). Without one (no earlier
  board), 3 position-aware stat cards (`stat_cols_for` + `select_top_stats`, win % left out), the team record and
  the board's `why_blurb`. Labels come from `stats.REEL_LABELS`. Scene timings, safe
  zones and thresholds are `REEL_*` in `config.py`. Frames are Pillow, encoded by imageio-ffmpeg's bundled ffmpeg
  (no system ffmpeg). Needs anthropic 2.x (`fallbacks`).
- Outputs in `predictions/{year}/reel/`: `reel_script.txt` and `reel_meta.json` are committed (the meta keeps the
  keys stinger-website reads and adds `question`); `reel_latest.mp4` is gitignored and goes to the repo's
  `reel-latest` release as `nfl_reel_{year}_wk{NN}.mp4` (`release_asset` in the meta). stinger-website's
  social-drafts job emails it from there. `--frames-only` saves frame 0 and the end of each scene, with the platform
  UI zones shaded, for layout checks. A replay folder needs the previous week replayed into it first, or everyone is
  NEW and the fallback is picked.
- One-off reels (a correction, a feature): `render_reel --story predictions/{year}/reel/story_<name>.json` names the
  board player and the hook, and can set before/after labels, the frame 0 `pill` (in place of the tier), extra
  posting-`checklist` lines, the Proof cards, a note for the script, and a hand-written script (four beats, `question`, caption, hashtags; checked like a generated one). It writes
  `reel_<name>.*` beside the weekly files without touching them; upload the MP4 to the release by hand (the next
  weekly upload removes it). The 2026 story files (`story_cousins_correction.json`, `story_purdy_back.json`) use the
  old five-beat script and are history; rewrite one before rendering it again.

**Weekly and final boards (`scripts/snapshot_board.py`, the same file in all four awards repos).** The
workflow's "Keep this week's board" step, just before the commit, copies `board_mvp_latest.csv` to `board_mvp_wkNN.csv` (NN = `through_week`), which is never
pruned (`ARCHIVES_TO_KEEP` only prunes the timestamped run files). A same-week rerun overwrites that copy. After the
season's last regular-season board, run `python scripts/snapshot_board.py --final` once and commit: it writes
`board_mvp_final.csv`, which the website's season archive pages read. Don't edit or delete the weekly or final files; they're the
season history.

**Board checks (`src/checks/`, Nov 2026).** Added after MLB's 2026 board missed Pete Crow-Armstrong (the eventual
unanimous MVP) until Aug 5: an exclusion bug plus stale data that nothing noticed. Three checks run between
scoring and publishing; a FAIL blocks publishing, a WARN never does. Knobs are "Board checks" in `config.py`.
- `freshness.py`: the latest REG week whose last *scheduled* gameday is ≥ `FRESHNESS_MAX_LAG_DAYS` (1) before the
  run must be in the stats with all its games (`FRESHNESS_SKIP_GAMES` for a canceled game), and the stats' sha256
  must differ from the previous run's when a new week has finished since. WARN if ESPN shows more games than the
  feed for most leaders (skipped on replays).
- `exclusions.py`: `build_board` logs every drop through `ExclusionLog.drop` with reason, rule and threshold →
  `checks/exclusions_latest.csv`. Configured: `position`, `min_team_game_share`, `manual` (`EXCLUDE_PLAYERS`),
  `empty_feed_row` (nflverse's one empty no-id row a week). Anything else (`team_record_join_miss`,
  `missing_player_id`, `missing_position`, `zero_team_games`) is a WARN, and a FAIL for a player on last week's
  board; so is a last-week player gone from the feed. **A new filter in `build_board` must go through `log.drop`.**
- `coverage.py`: the top 5 in passing yards, passing TDs, scrimmage yards and total TDs from ESPN's stats JSON
  (independent of nflverse; Pro-Football-Reference returns 403 to scripts), 5 requests cached in
  `data/raw/checks_cache/`. Matched by name + team, normalized name, `COVERAGE_ALIASES`, then last name + team
  (uncertain: WARN). FAIL: excluded for an unconfigured reason or not in the feed at all. RULE (shown, never
  blocks): a configured exclusion such as a TE. WARN: below `COVERAGE_WARN_RANK` (30 for the yardage and passing
  stats; total TDs is presence-only, since goal-line backs rank low; rank 15 warned every week in a 23-week replay).
  Source down or format changed: WARN and carry on.
- Outputs in `predictions/{year}/checks/`: `checks_latest.json/.md`, `exclusions_latest.csv`, `pool_latest.csv`
  (every eligible player ranked), `inputs_latest.json` (feed fingerprint + `previous_run`). `--publish-only`
  refuses unless `checks_latest.json` is PASS/WARN for this exact board (through_week + updated_utc).
  `--skip-checks` is for local replays only. Tests: `tests/test_checks_*.py`; `tests/replay_pca.py` replays Week
  11 with (a) Week 10's stats and (b) Purdy removed from the team-record join, and both must FAIL.
- The weekly summary reaches Jeff in the social-draft email (stinger-website reads `checks_latest.md`); on a FAIL
  there's no draft, so stinger-website's social-drafts job finds the failed run by its "Board check failed"
  annotations (`run_checks` prints them as `::error` lines; keep that title) and emails it. This repo has no
  Resend secrets.

## Automation

`.github/workflows/weekly-mvp.yml`: started Tuesdays 15:17 UTC, Sep–Feb, by the stinger-scheduler Cloudflare Worker (`stinger-website/scheduler`); its own cron (Tuesdays 17:17 UTC) is a late backup. Plus manual dispatch. Checks out
stinger-assets as a sibling (`STINGER_ASSETS_DIR`), scores with `predict_current --no-publish`, fails if the board is empty, runs the board checks (`src.checks.run_checks`; a FAIL stops every later step and uploads `checks/` as an artifact; stinger-website emails the failure), publishes with `--publish-only` (the
script also exits non-zero before overwriting the last good board), uploads CSV/PNG/TXT artifacts, and commits
`predictions/` (plus `git add -f` of `.prev_board_mvp.csv`) with `[skip ci]`. Needs the `ANTHROPIC_API_KEY` secret for chips/captions.

A `guard` job runs first: a scheduled start (the cron, or a dispatch with `scheduled=true`, which is how the stinger-scheduler Cloudflare Worker starts it) is skipped when a scheduled run already succeeded in the last 20 hours, so a late cron after an on-time run is a no-op. Manual runs from the Actions tab (`scheduled` left false) always run. Run names end in `(scheduled)` or `(manual)`; the guard relies on that suffix.

After the board is written, `stinger-assets/sync_espn_headshots.py fetch --strict` downloads any missing headshot for
ranks 1–15 (a player new to the slides isn't in stinger-assets until its daily sync reads the committed candidates
file, i.e. after this run), and the slides are re-rendered if it downloaded any. If one still can't be found the run
fails before committing, so a slide with a blank circle never reaches the site or the social draft: add the PNG to
stinger-assets by hand (or fix the team alias there) and rerun.

The prediction step runs `predict_current --no-reel`; the reel is its own step after the headshots (so a newly
fetched headshot is in it), then uploaded to the `reel-latest` release (older weeks' assets deleted). Both are
`continue-on-error`, so a reel failure never blocks the board commit. Locally, `predict_current` renders the reel
after the caption unless `--no-reel` or `--no-publish`.
