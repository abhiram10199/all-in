# Handoff: All In poker bot (read this first, then continue)

Repo: `/home/abhi/all-in/all-in-kit`. User wants to WIN. Read `RULES.md` in full.

## The twist (revealed)
Lowball hold'em: lowest 5 of 7 wins, ace low, straights/flushes ignored, pairs bad. Suits are irrelevant.
Uploads close about 6:00pm on 11 Dec 2026 (RULES 4.1). Newest passing upload is the one that counts.
Limits: <0.5ms per move, stdlib + numpy + allin.bot/cards/house, 4MB unzipped, zip with `bot.py` at top.

## Plan (all in `bots/lowball/`; old bots/v1_source, v2_source are hold'em and obsolete)
1. `gen_tables.py`: offline exact equity tables keyed by rank multisets -> `tables.bin`.
2. `bot.py`: table lookups + opponent tracking + a PARAMS dict.
3. `sim.py` / `tune.py`: fast simulator, tune PARAMS by cross-entropy self-play.
4. Zip (`bots/lowball.zip`), user uploads early, then upload the tuned version.

## Test
    uv run allin play bots/lowball/bot.py
    (cd bots/lowball && zip ../lowball.zip bot.py tables.bin)

## Status (4:40pm)
- [x] tables (`gen_tables.py`, 23s)  - [x] bot (33.8 pts vs house bots; avg is 16.7)
- [x] `bots/lowball_first.zip` ready; user told to upload it
- [ ] tuning: `uv run python bots/lowball/tune.py 28` started about 4:40pm in background, log `bots/lowball/tune.log`,
      writes `bots/lowball/params.json` each generation (bot.py loads it automatically)
- [ ] final upload: compare tuned vs untuned, then
      `cd bots/lowball && zip ../lowball.zip bot.py tables.npz params.json` and user uploads before about 5:30pm
      (public board freezes 30 min before close; close is about 6pm)

## Update 5:25pm
- Round 2 tuning done (weak-heavy field). `bots/lowball_tuned2.zip` = best: 31.9 vs weak house-style fields (round 1: 27.8), mixed 24.0 vs 23.2, equal to round 1 head-to-head. Real engine: 32.6 vs tag,tag,caller,starter,random.
- Settings files: `params.tuned.json` (round 1), `params.tuned2.json` (round 2, same as `params.json`).
- Upload `bots/lowball_tuned2.zip`. Neural-net idea not started (user hasn't approved).
