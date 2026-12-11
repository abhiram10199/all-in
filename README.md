# All In: Lowball Hold'em Poker Bot

A poker bot built for **All In** (Kernl Digital, Liverpool, December 2026), a 6-max No-Limit Lowball Hold'em tournament where teams have 90 minutes after the twist is revealed to build and submit a bot under strict runtime and size limits.

The tournament engine in `src/allin/` is from Kernl Digital's `all-in-kit`. The final submitted bot lives in `bot/`.

## The Game and Constraints

- **Variant**: Lowball No-Limit Texas Hold'em. The deal, blinds, and betting match standard Hold'em, but the lowest 5-card hand out of 7 wins at showdown. Aces are low (`A-2-3-4-5` is the best possible hand), straights and flushes do not count, and any pair is worse than any unpaired hand.
- **Format**: 6 bots per table, 2,000 starting chips, no antes, blinds rising every 25 hands from 10/20 up to 200/400, 200-hand cap. Points are awarded by finishing place: `40, 25, 15, 10, 6, 4` (with remaining stacks at hand 200 split by Malmuth-Harville ICM). Full rules are in [docs/RULES.md](docs/RULES.md).
- **Hard Limits**:
  - 1 ms CPU time per decision (target under 0.5 ms).
  - 1 second startup time per table.
  - 4 MB max unzipped upload size.
  - Only the Python standard library, `numpy`, and `allin.bot` / `allin.cards` / `allin.house`.

## Repository Structure

```text
.
├── bot/                       # Final competition bot
│   ├── bot.py                 # Main bot: table lookups, opponent tracking, river logic, MLP inference
│   ├── data/
│   │   ├── tables.npz         # Precomputed exact lowball equity tables (1.75 MB)
│   │   ├── params.json        # Tuned base strategy parameters
│   │   └── nn.npz             # Trained 308-weight residual MLP
│   └── training/
│       ├── gen_tables.py      # Offline generator for bot/data/tables.npz
│       ├── sim.py             # Fast local 6-max lowball simulator
│       ├── train_nn.py        # Antithetic ES trainer from zero initialization
│       └── polish_nn.py       # Low learning-rate fine-tuning script
├── src/allin/                 # Tournament engine (Kernl Digital all-in-kit)
├── examples/                  # Starter bot from the kit
├── docs/
│   └── RULES.md               # Official tournament rules
├── archive/                   # Earlier iterations and submission zips
│   ├── bots/                  # Previous prototypes (Hold'em and early Lowball versions)
│   └── zips/                  # Submission snapshots
├── pyproject.toml
├── uv.lock
└── README.md
```

## How the Bot Works

The bot (`bot/bot.py`) combines four components: exact precomputed equity tables, live per-seat opponent modeling, lowball-specific river rules, and a small residual neural network trained via self-play.

### 1. Exact Precomputed Equity Tables (`bot/data/tables.npz`)

Because straights and flushes do not count in lowball, suits are completely irrelevant. Every hand and board depends only on the multiset of card ranks (`A` through `K`, 13 ranks):

- Two hole cards collapse to **91** distinct rank pairs (instead of 1,326).
- Flop, turn, and river boards collapse to **455**, **1,820**, and **6,188** distinct rank multisets.

This makes it possible to precompute exact equities offline in ~25 seconds and ship them in a 1.75 MB `.npz` file:

- `S`: exact 7-card lowball hand rank for every `(river_board, hole_class)` pair (`6,188 x 91`, `uint16`).
- `VR`: exact preflop equity of each of the 91 hole classes against 12 top-`q` opponent ranges (`91 x 12`).
- `E3` and `E4`: exact flop and turn showdown equities against three reference ranges (`100%`, `45%`, `18%`), quantized to `uint8`.
- `pct`: exact preflop percentile ranking of each hole class.

At runtime, preflop, flop, and turn equities are O(1) table lookups with zero Monte Carlo noise. On the river, `river_equity()` computes exact win, tie, and loss probabilities against a narrowed opponent range using `S` and card removal.

### 2. Live Opponent Tracking

Each table runs in a persistent process across up to 200 hands. The bot incrementally parses `state.history` to maintain Bayesian-smoothed per-seat statistics:

- `vpip`: how often the opponent voluntarily enters the pot preflop.
- `pfr`: preflop raise frequency.
- `aggr`: postflop aggression ratio.
- `fold_to_bet`: how often the opponent folds when facing a postflop bet.
- `opp_checked`: whether an opponent has already checked on the current hand (indicating a capped range).

These stats dynamically adjust opening widths, estimated opponent calling and raising ranges, postflop bet discounts, and bluff frequencies.

### 3. Lowball-Specific River Exploits

- **Board-Lock and Nut Freeroll**: In Lowball Hold'em, when the board itself contains a very low hand (such as `A-2-3-4-5`), everyone plays the board and splits the pot. Naive bots that check `equity > pot_odds + margin` will fold `equity = 0.50` to a pot-sized bet, and some bots explicitly fold whenever they play the board. Whenever our exact river calculation shows `lose_p == 0` (we cannot lose), the bot never folds and overbets or shoves to freeroll against opponents that fold the board.
- **Near-Zero Loss Protection**: When `lose_p < 0.05` on the river, the bot always calls rather than folding a near-guaranteed split or win.
- **Lowball Blockers and Capped Ranges**: River bluffs are weighted higher when we hold low cards (`A` through `4`) that block the opponent from holding the nut low, and when opponents have already checked.

### 4. Residual Neural Network (`bot/data/nn.npz`)

Rule-based thresholds miss nonlinear interactions between equity, pot odds, stack depth, street, and opponent tendencies. To capture these without losing the stability of the base strategy or exceeding the 1 ms budget, the bot runs a small plain-NumPy multilayer perceptron:

- **Topology**: `14 -> 16 (tanh) -> 4 (tanh)` (308 total weights, ~12 microseconds per forward pass).
- **Inputs (14 features)**: equity, pot-odds requirement, equity minus pot odds, street index, facing-bet flag, bet size relative to pot, effective stack in big blinds, pot in big blinds, number of extra opponents, players remaining at the table, opponent `vpip`, `aggr`, `fold_to_bet`, and preflop-raiser indicator.
- **Outputs (4 bounded nudges)**:
  - `d_call` in `[-0.16, +0.16]`: shifts calling and 3-bet thresholds.
  - `d_value` in `[-0.14, +0.14]`: shifts value-betting and raising thresholds.
  - `d_bluff` in `[-0.90, +0.90]`: scales bluff frequency via `exp(d_bluff)`.
  - `d_size` in `[-0.40, +0.40]`: scales bet and raise sizing via `exp(d_size)`.

The weights start at exact zeros, so at step 0 the bot behaves identically to the tuned parametric baseline. Because the outputs are bounded and the river nut-freeroll runs before the network, the network cannot introduce catastrophic plays.

### 5. Training (`bot/training/`)

The network weights were trained via **Antithetic Evolution Strategies (ES)** with Adam in the fast local simulator (`bot/training/sim.py`):

- Each step samples random weight perturbations `eps` and evaluates both `theta + sigma * eps` and `theta - sigma * eps` on the exact same table seeds and seating arrangements, sharply reducing gradient variance.
- Training opponents are sampled from a mixed field of self-play copies, strong tuned bots, tight and maniac archetypes, and house bots.
- Checkpoints are validated on completely disjoint held-out seeds and only saved when they improve head-to-head and mixed-field performance.

## Running Locally

Requires [uv](https://docs.astral.sh/uv/) (which fetches Python 3.11+ automatically):

```sh
# Play 100 tables against the house bots
uv run allin play bot/bot.py

# Play against specific opponents
uv run allin play bot/bot.py --against tag,examples/starter_bot.py

# Print every hand of table 1
uv run allin play bot/bot.py --show 1

# Package for server upload (bot.py at the top level of the zip)
cd bot
zip -r ../submission.zip bot.py data/
```
