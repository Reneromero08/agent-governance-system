"""Learn a certificate from the current panel and discard it on reset.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from search import CAP, FIRST, NEG, POS, SAME, SECOND, design, plan


def learn_packet(hits):
    if len(hits) == 1:
        return FIRST
    if len(hits) == 2:
        return design((hits[0] ^ hits[1],))
    if len(hits) == 4:
        return FIRST
    raise ValueError("Unexpected local evidence")


def run(buy, mode):
    if mode not in ("local", "early", "carry", "guard"):
        raise ValueError("Unknown policy")
    ongoing = mode in ("carry", "guard")
    prior = set()
    packet = None
    answer = None
    spend = seen = panels = warnings = trials = saved = 0
    while spend < CAP and answer is None:
        tree = plan(seen)[1]
        if not ongoing:
            packet = None
        while isinstance(tree, tuple) and spend < CAP:
            action, low, high = tree
            hits = buy(panels, action, packet or FIRST)
            spend += 1
            if packet:
                saved += 1
                if len(hits) > 1:
                    warnings += 1
                    if mode == "guard":
                        break
            else:
                if ongoing or not hits:
                    if spend == CAP:
                        break
                    hits += buy(panels, action, SECOND)
                    spend += 1
                if ongoing and len(hits) == 2:
                    prior.add(hits[0] ^ hits[1])
                    if len(prior) == 2:
                        packet = design(tuple(sorted(prior)))
                if mode == "local" and hits:
                    packet = learn_packet(hits)
            trials += 1
            tree = low if hits else high
        panels += 1
        if isinstance(tree, tuple):
            break
        if tree in (NEG, POS):
            answer = tree-NEG
        elif tree != SAME:
            seen |= 1 << tree
    return [answer, spend, panels, warnings, trials, saved]
