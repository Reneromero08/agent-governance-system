"""Buy only command responses, retain unresolved explanations and stop on agreement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from wiring import (HOME, PINS, REGIMES, SEED, boards, check, coordinates, digest,
                    encode, journal, seal, source_hashes, verify)
from local import run as previous
from policy_dp import ROOT, solver
from search import NEG, POS, SAME, plan

BUDGET = 288
BASIC = ("flexible", "immediate", "early", "local")
ARMS = {k: BASIC+("cautious", "seven") if k == "moving" else BASIC for k in REGIMES}


def decide(buy, arm):
    panel = seen = spent = 0
    width = 7 if arm == "seven" else 4
    while spent+width <= BUDGET:
        if width == 7:
            node = plan(seen)[1]
        else:
            solve = solver(seen, arm == "immediate")
            node = solve(ROOT)[2]
        while isinstance(node, tuple):
            if spent+width > BUDGET:
                return None, 0
            spent += width
            if width == 7:
                i, low, high = node
                node = low if buy(panel, i, 127) else high
            else:
                i, menu, children = node
                count = buy(panel, i, menu).bit_count()
                if count not in children:
                    return None, 1
                node = solve(children[count])[2]
        if node in (NEG, POS):
            return node-NEG, 0
        if node != SAME:
            seen |= 1 << node
        panel += 1
    return None, 0


def cautious(buy):
    # A panel with three weak actions forces profile zero. Three losses
    # on one action force the unique exceptional profile for that action.
    required = set()
    for panel in range(BUDGET//12):
        weak = 0
        for i in range(3):
            hits = buy(panel, i, 23).bit_count()
            if hits >= 3:
                required.add(7 ^ (1 << i))
            if hits:
                weak |= 1 << i
            if weak == 7:
                required.add(0)
            if len(required) >= 2:
                return 0, 0
    return None, 0


def assay(board, arm):
    trace = bytearray()
    used = {}
    spent = 0

    def buy(panel, i, mask):
        nonlocal spent
        width = mask.bit_count()
        before = used.get((panel, i), 0)
        check(i in range(3) and 0 < mask <= 255 and width == (7 if arm == "seven" else 4)
              and not (before & mask) and spent+width <= BUDGET, "Invalid purchase")
        used[panel, i] = before | mask
        hits = board[int(bool(before))][panel][i] & mask
        trace.extend((panel, i, mask, hits))
        spent += width
        return hits

    def issue(panel, i, commands):
        hits = buy(panel, i, sum(1 << k for k in commands))
        return tuple(k for k in commands if hits >> k & 1)

    if arm in ("local", "early"):
        answer, count, _, warnings, _, _ = previous(issue, arm)
        check(count*4 == spent, "Previous charge mismatch")
    elif arm == "cautious":
        answer, warnings = cautious(buy)
    else:
        check(arm in ("immediate", "flexible", "seven"), "Unknown reader")
        answer, warnings = decide(buy, arm)
    return [answer, spent, warnings, trace.hex()]


def measure(write=False):
    verify()
    data, receipt = coordinates()

    def entries():
        for j, regimes in boards(data):
            yield [j, *[[assay(regimes[k], arm) for arm in ARMS[k]] for k in REGIMES]]

    seal("purchases.jsonl", journal(entries()), write)
    names = [*PINS, "wiring.py", "readers.py", "policy_dp.py", "purchases.jsonl"]
    record = dict(hashes=source_hashes(HOME, names), regimes=REGIMES, arms=ARMS,
                  seed=SEED, receipt=receipt, budget=BUDGET)
    seal("draws.json", encode(record), write)
    print("Draws", digest("draws.json"), flush=True)
