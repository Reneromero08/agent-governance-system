"""Design a measurement within each panel and learn how to cover two unknown differences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from functools import cache
from itertools import combinations

from buyer import CAP, SUPPORTS, output

UNIVERSE = tuple((sum(1 << x for x in support), output(support)) for support in SUPPORTS)
NEG, POS, SAME = 8, 9, 10
FIRST = (0, 1, 2, 3)
SECOND = (4, 5, 6, 7)


@cache
def decision(seen):
    labels = {value for mask, value in UNIVERSE if seen & mask == seen}
    if not labels:
        raise ValueError("No compatible population")
    return NEG+next(iter(labels)) if len(labels) == 1 else None


def transition(seen, x):
    if seen >> x & 1:
        return SAME
    label = decision(seen | (1 << x))
    return x if label is None else label


@cache
def plan(seen):
    # Each possible support contributes four observed rows. A profile's
    # multiplicity counts how many remaining supports can produce it.
    worlds = [mask for mask, _ in UNIVERSE if seen & mask == seen]
    weights = [sum(m >> x & 1 for m in worlds) for x in range(8)]
    labels = [transition(seen, x) for x in range(8)]

    @cache
    def solve(xs):
        if len({labels[x] for x in xs}) == 1:
            return 0, labels[xs[0]]
        choices = []
        for i in range(3):
            left = tuple(x for x in xs if not x >> i & 1)
            right = tuple(x for x in xs if x >> i & 1)
            if not left or not right:
                continue
            a, low = solve(left)
            b, high = solve(right)
            choices.append((a+b+sum(weights[x] for x in xs), (i, low, high)))
        return min(choices, key=lambda item: item[0])
    solution = solve(tuple(x for x in range(8) if weights[x]))
    solve.cache_clear()
    return solution


@cache
def design(directions):
    """Find a set containing exactly one endpoint of each possible losing pair."""
    if not directions or not all(d in range(1, 8) for d in directions):
        raise ValueError("Nonzero directions required")
    for packet in combinations(range(8), 4):
        if all((x in packet) != ((x ^ d) in packet) for x in range(8) for d in directions):
            return packet
    raise ValueError("No four-command solution")


def investigate(arm, query, prior=()):
    # query(panel, action, commands) reveals only the four observations.
    # A packet is fixed before seeing any of its results.
    if arm not in ("learn", "sweep", "early", "given", "guard", "unsafe"):
        raise ValueError("Unknown instrument")
    if bool(prior) != (arm == "given"):
        raise ValueError("Only the informed arm can have a prior")
    directions = set(prior)
    packet = design(tuple(sorted(directions))) if prior else None
    seen = spent = panel = actions = triples = alarms = 0
    switch = 0 if prior else None
    answer = None
    while answer is None and spent < CAP:
        node = plan(seen)[1]
        n = 0
        while isinstance(node, tuple) and spent < CAP:
            i, low, high = node
            code = packet if packet else FIRST
            hits = list(query(panel, i, code))
            spent += 1
            if packet:
                if len(hits) > 1:
                    alarms += 1
                    if arm == "guard":
                        break
            elif arm != "early" or not hits:
                if spent == CAP:
                    break
                hits.extend(query(panel, i, SECOND))
                spent += 1
                if len(hits) not in (0, 2):
                    raise ValueError("Invalid exhaustive reading")
                if hits and arm in ("learn", "guard", "unsafe"):
                    directions.add(hits[0] ^ hits[1])
                    if len(directions) == 2:
                        packet = design(tuple(sorted(directions)))
                        switch = spent
            node = low if hits else high
            n += 1
            actions += 1
        triples += int(n == 3)
        panel += 1
        if isinstance(node, tuple):
            break
        if node in (NEG, POS):
            answer = node-NEG
        elif node != SAME:
            seen |= 1 << node
    return dict(answer=answer, cost=spent, panels=panel, actions=actions, triples=triples,
                alarms=alarms, switch=switch, directions=sorted(directions), packet=packet)
