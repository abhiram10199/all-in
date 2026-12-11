"""A fast stand-in for the engine (no PokerKit), used only for tuning."""

import random

from allin.bot import Action, GameState, Move
from allin.hand import legalise
from allin.scoring import place_points

import bot as B

BLINDS = ((10, 20), (15, 30), (25, 50), (50, 100), (75, 150), (100, 200), (150, 300), (200, 400))
DECK = [r + s for r in "A23456789TJQK" for s in "cdhs"]
STREETS = (("preflop", 0), ("flop", 3), ("turn", 4), ("river", 5))


def play_hand(bots, stacks, button, level, rng, number):
    n = len(stacks)
    sb, bb = BLINDS[level]
    order = [(button + 1 + i) % n for i in range(n)]
    order = [i for i in order if stacks[i] > 0]
    k = len(order)
    cards = rng.sample(DECK, 2 * k + 5)
    hole = {seat: (cards[2 * j], cards[2 * j + 1]) for j, seat in enumerate(order)}
    board = cards[2 * k :]
    stacks = list(stacks)
    total = [0] * n
    bets = [0] * n
    inhand = [i in hole for i in range(n)]
    history = []

    def put(seat, amount):
        amount = min(amount, stacks[seat])
        stacks[seat] -= amount
        bets[seat] += amount
        total[seat] += amount

    if k == 2:
        small, big = order[1], order[0]
        first = 1
    else:
        small, big = order[0], order[1]
        first = 2
    put(small, sb)
    put(big, bb)

    for si, (street, nboard) in enumerate(STREETS):
        if si:
            bets = [0] * n
            first = 0
        if sum(inhand) < 2:
            break
        able = [i for i in order if inhand[i] and stacks[i] > 0]
        top = max(bets)
        if len(able) < 2 and all(bets[i] >= top for i in able):
            continue
        last_raise = bb
        acted = {}  # seat -> the bet it last responded to
        j = first
        idle = 0
        while idle < k:
            seat = order[j % k]
            j += 1
            top = max(bets)
            if not inhand[seat] or stacks[seat] == 0 or (seat in acted and bets[seat] >= top):
                idle += 1
                continue
            if sum(inhand) < 2:
                break
            others_able = any(inhand[i] and stacks[i] > 0 for i in order if i != seat)
            to_call = min(top - bets[seat], stacks[seat])
            if not others_able and to_call == 0:
                break
            idle = 0
            reopened = seat not in acted or top - acted[seat] >= last_raise
            most = bets[seat] + stacks[seat]
            can_raise = reopened and others_able and most > top
            view = GameState(
                number, level + 1, seat, hole[seat], tuple(board[:nboard]), street, button, sb, bb,
                sum(total), tuple(stacks), tuple(bets), tuple(inhand), to_call,
                min(top + last_raise, most) if can_raise else None,
                most if can_raise else None, tuple(history),
            )
            action, _ = legalise(bots[seat].act(view), view)
            if action.kind == "fold":
                inhand[seat] = False
            elif action.kind == "call":
                put(seat, to_call)
            elif action.kind == "raise":
                put(seat, action.amount - bets[seat])
                if bets[seat] - top >= last_raise:
                    last_raise = bets[seat] - top
            acted[seat] = max(bets)
            history.append(Move(street, seat, action))

    live = [i for i in order if inhand[i]]
    strength = {}
    if len(live) > 1:
        b = B.BI[5][tuple(sorted(B.RANK[c[0]] for c in board))]
        row = B.S[b]
        for i in live:
            x, y = sorted(B.RANK[c[0]] for c in hole[i])
            strength[i] = int(row[B.HI[x, y]])
    else:
        strength[live[0]] = 0
    paid = 0
    for cap in sorted({total[i] for i in live}):
        pot = sum(min(t, cap) - min(t, paid) for t in total)
        eligible = [i for i in live if total[i] >= cap]
        best = min(strength[i] for i in eligible)
        winners = [i for i in eligible if strength[i] == best]
        share, odd = divmod(pot, len(winners))
        for x, i in enumerate(winners):
            stacks[i] += share + (x < odd)
        paid = cap
    # chips a folded player put in above every live player's total go to the deepest pot's winner
    extra = sum(t - paid for t in total if t > paid)
    if extra:
        stacks[winners[0]] += extra
    return stacks


def play_table(bots, seed):
    rng = random.Random(seed)
    n = len(bots)
    stacks = [2000] * n
    out_on = [None] * n
    when = [None] * n
    button = rng.randrange(n)
    for number in range(1, 201):
        before = stacks
        stacks = play_hand(bots, stacks, button, min((number - 1) // 25, 7), random.Random(rng.getrandbits(64)), number)
        for i in range(n):
            if before[i] > 0 and stacks[i] == 0:
                out_on[i], when[i] = number, before[i]
        if sum(s > 0 for s in stacks) == 1:
            break
        button = next((button + d) % n for d in range(1, n + 1) if stacks[(button + d) % n] > 0)
    return place_points(out_on, when, stacks)
