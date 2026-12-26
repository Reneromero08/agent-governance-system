"""Run each reader with a paid response callback and an independent attempt counter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from functools import cache
import numpy as np

from possibilities import (ALL, FAMILY, FEE, HOME, NEXT, STOP, check, decision, digest,
                           encode, journal, read, seal, source_hashes, verify)
from synthesis import METHODS, exact_status
from trials import GENERATORS, LIMIT, N, boards, draw, reuse_control
from search import NEG, POS, SAME, plan

PIN = "2f6671d4de4cc621f4ac781b642519747dec6dd8ba10e8726beedf83c77a7479"
ARMS = METHODS+("seven", "screen", "forget")


def load():
    check(digest("policies.json") == PIN, "Different policies")
    record = read("policies.json")
    return {arm: {int(k): bytes.fromhex(v) for k, v in result["selected"].items()}
            for arm, result in record["tables"].items()}


@cache
def complete(r):
    return [status[1] for status in exact_status(r)]


def follow(arm, table, buy):
    r = ALL
    t = spent = 0
    while spent < LIMIT:
        policy = table[r]
        i = 0
        while policy[i] != STOP:
            ask = policy[i]
            long = ask % 2
            spent += 7 if long else 1
            if spent > LIMIT:
                return None
            hits = buy(t, ask).bit_count()
            code = (2 if hits >= 3 else int(hits > 0)) if long else hits
            i, times = NEXT[i][ask][code]
            check(i >= 0 and times, "Illegal observation")
        if arm != "forget" or complete(r)[i]:
            r &= FAMILY[i]
        answer = decision(r)
        if answer is not None:
            return answer
        t += 1
    return None


def simple(arm, buy):
    seen = t = spent = 0
    while spent < LIMIT:
        tree = plan(seen)[1]
        while isinstance(tree, tuple):
            a, low, high = tree
            if arm == "screen":
                if spent == LIMIT:
                    return None
                spent += 1
                if buy(t, 2*a):
                    tree = low
                    continue
            spent += 7
            if spent > LIMIT:
                return None
            tree = low if buy(t, 2*a+1) else high
        if tree in (NEG, POS):
            return tree-NEG
        if tree != SAME:
            seen |= 1 << tree
        t += 1
    return None


def assay(arm, board, policies):
    tape = bytearray()
    last, used, cost, stable = -1, 0, 0, 0

    def buy(t, ask):
        nonlocal last, used, cost, stable
        check(t in (last, last+1) and t >= 0 and ask in range(6), "Skipped panel")
        fresh = t != last
        if fresh:
            used, last = 0, t
        check(not used & (1 << ask) and (ask % 2 or not used & (2 << ask)), "Reused command")
        used |= 1 << ask
        cost += 7 if ask % 2 else 1
        stable += ask % 2
        check(cost <= LIMIT, "Over budget")
        reply = board[6*t+ask]
        tape.extend((ask+8*fresh, reply))
        return reply

    if arm in ("seven", "screen"):
        answer = simple(arm, buy)
    else:
        answer = follow(arm, policies["adaptive" if arm == "forget" else arm], buy)
    return [answer, cost, stable, last+1, tape.hex()]


def measure(write=False):
    verify()
    policies = load()
    details = {}
    for law, seed in GENERATORS.items():
        raw, receipt = draw(law)
        board, control = boards(raw, law)
        check(board.shape == (N, LIMIT, 6) and board.dtype == np.uint8, "Different trials")
        def entries():
            for j, line in enumerate(board):
                visible = line.tobytes()
                yield [j, *[assay(arm, visible, policies) for arm in ARMS]]
        seal(law+".jsonl", journal(entries()), write)
        details[law] = dict(seed=seed, receipt=receipt, forced=control)
        print(law, control, digest(law+".jsonl"), flush=True)
    names = ["buy.py", "trials.py", "policies.json", *[law+".jsonl" for law in GENERATORS]]
    record = dict(hashes=source_hashes(HOME, names), arms=ARMS, draws=details, limit=LIMIT,
                  fee=FEE, reuse=reuse_control())
    seal("observations.json", encode(record), write)
    print("Purchases", digest("observations.json"), flush=True)
