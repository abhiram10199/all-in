"""Fast hand features shared by the bot and the table generator. Pure Python, no imports."""

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARD = {r + s: (i, j) for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL, QUADS, SFLUSH = range(9)


def _straight(mask):
    """mask: 13-bit rank mask. True if it holds 5 in a row (ace can be low)."""
    m = (mask << 1) | ((mask >> 12) & 1)
    s = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4)
    return s != 0


def category(cards):
    """Best category (0..8) of a list of (rank, suit) tuples."""
    rc = [0] * 13
    sc = [0] * 4
    sm = [0] * 4
    mask = 0
    for r, s in cards:
        rc[r] += 1
        sc[s] += 1
        sm[s] |= 1 << r
        mask |= 1 << r
    fl = -1
    for s in range(4):
        if sc[s] >= 5:
            fl = s
    if fl >= 0 and _straight(sm[fl]):
        return SFLUSH
    c4 = c3 = c2 = 0
    for c in rc:
        if c == 4:
            c4 += 1
        elif c == 3:
            c3 += 1
        elif c == 2:
            c2 += 1
    if c4:
        return QUADS
    if c3 and (c2 or c3 > 1):
        return FULL
    if fl >= 0:
        return FLUSH
    if _straight(mask):
        return STRAIGHT
    if c3:
        return TRIPS
    if c2 >= 2:
        return TWO_PAIR
    if c2:
        return PAIR
    return HIGH


N_MADE = 10  # 0 air .. 9 full house or better
N_DRAW = 5  # 0 none, 1 gutshot, 2 open-ended, 3 flush draw, 4 flush + straight draw


def bucket(hole, board):
    """(made, draw) for hole and board as lists of (rank, suit) tuples."""
    allc = hole + board
    c7 = category(allc)
    cb = category(board) if len(board) >= 2 else HIGH
    (r1, s1), (r2, s2) = hole
    brs = sorted({r for r, _ in board}, reverse=True)
    top = brs[0]

    made = 0
    if c7 > cb or c7 >= STRAIGHT and c7 != cb:
        if c7 >= FULL:
            made = 9
        elif c7 == FLUSH:
            made = 8
        elif c7 == STRAIGHT:
            made = 7
        elif c7 == TRIPS:
            made = 6
        elif c7 == TWO_PAIR and cb == HIGH:
            made = 5
    if made == 0 and c7 < STRAIGHT:
        # one-pair style hands made with a hole card
        if r1 == r2:
            if r1 > top:
                made = 4
            elif len(brs) > 1 and r1 > brs[1]:
                made = 2
            else:
                made = 1
        else:
            bset = set(brs)
            hits = [r for r in (r1, r2) if r in bset]
            if hits:
                h = max(hits)
                if h == top:
                    kick = r2 if h == r1 else r1
                    made = 4 if kick >= 9 else 3  # kicker J or better
                elif len(brs) > 1 and h == brs[1]:
                    made = 2
                else:
                    made = 1

    draw = 0
    if len(board) < 5 and c7 < STRAIGHT:
        sc = [0] * 4
        for _, s in allc:
            sc[s] += 1
        fd = (sc[s1] == 4) or (sc[s2] == 4)
        mask = 0
        for r, _ in allc:
            mask |= 1 << r
        outs = 0
        for r in range(13):
            if not (mask >> r) & 1 and _straight(mask | (1 << r)):
                outs += 1
        sd = 2 if outs >= 2 else outs
        if fd and sd:
            draw = 4
        elif fd:
            draw = 3
        else:
            draw = sd
    return made, draw


def hand_class(hole):
    """Index 0..168 of the starting hand: pairs on the diagonal, suited above, offsuit below."""
    (r1, s1), (r2, s2) = hole
    hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
    if hi == lo or s1 == s2:
        return hi * 13 + lo  # suited / pair
    return lo * 13 + hi  # offsuit
