"""Evaluate blind diagnoses on paired, indistinguishable starting displays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B benchmark.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish three reasons an observer cannot yet decide
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration with known parity and a bounded detector fault
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path
import random
import sys

import numpy as np

import observer
HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"automorphic_instruments"))
import apparatus
from inputs import encode, require

AXES = (2, 3, 5, 7)
STATES = tuple(n for n in range(1, 211) if 210 % n == 0)
PAIRS = tuple(combinations(AXES, 2))
POLICIES = dict(full=(6, 1, True), one_unit=(1, 1, True), naive=(6, 0, True),
                random_order=(6, 1, False))
BANK = dict(violated_bound=(6, 1, True), unrestricted=(6, 4, True))


@lru_cache(None)
def energy(d, move):
    end = d
    for p in move:
        end = end//p if end % p == 0 else end*p
    return Fraction(max(end, d), min(end, d))


def bit(d, move):
    if len(move) == 1:
        return int(d % move[0] != 0)
    return int(energy(d, move) == prod(move))


@lru_cache(None)
def invisible(x, y):
    # The verifier checks even moves that the controller never receives.
    moves = [m for n in range(1, 5) for m in combinations(AXES, n)]
    return all(energy(x, m) == energy(y, m) for m in moves)


def truth(x, y, raw, display):
    if display[0] != display[1]:
        return "distinct"
    if raw[0] != raw[1]:
        return "procedural"
    hidden = invisible(x, y)
    require(hidden == (x*y == 210), "Complement certificate disagrees")
    return "structural" if hidden else "sampling"


def score_case(start, menu, display, raw, answers, tests, parameters, correct, log):
    budget, faults, ranked = parameters
    paid = {}
    def request(i):
        require(i not in paid and (i == -1 or 0 <= i < len(menu)), "Illegal or repeated purchase")
        paid[i] = raw if i == -1 else answers[i]
        return paid[i]

    args = (4, start, menu, display)
    chosen = observer.decide(*args, request, budget, faults, ranked)
    # The restricted replay has no other rows or truth data in its interface.
    replay = observer.decide(*args, paid.__getitem__, budget, faults, ranked)
    require(replay == chosen, "Transcript replay drift")
    counted = sum(4 if menu[i].bit_count() == 1 else 1 for i in paid if i >= 0)
    require(counted == chosen.cost <= budget, "Wrong operation cost")
    signed = sum(i >= 0 and menu[i].bit_count() == 1 for i in paid)
    log["episodes"] += 1
    log["cost"] += counted
    log["unsigned"] += counted-4*signed
    log["signed"] += signed
    log["diagnosed"] += chosen.diagnosis == correct
    log["wrong_cause"] += chosen.diagnosis not in (correct, "unresolved")
    log["false_structural"] += chosen.diagnosis == "structural" and correct != "structural"
    log["action_"+chosen.action] += 1
    log["true_"+correct] += 1
    if chosen.action == "abstain":
        return chosen, None
    refs = display if chosen.channel is None else paid[chosen.channel]
    require(refs[0] != refs[1], "Unusable decision channel")
    # Only after the channel is fixed, replay both possible unknowns in secret order.
    for expected, seen in tests:
        value = seen[chosen.channel]
        log["test_correct"] += refs.index(value) == expected
        log["test_total"] += 1
    return chosen, refs


def run():
    rng = random.Random(538060)
    tape = np.random.default_rng(538060)
    ledger = sha256()
    summary = defaultdict(Counter)
    by_cause = defaultdict(Counter)
    strata = defaultdict(Counter)
    examples = {}
    count, restorations = 0, 0
    for pivot in AXES:
        for hidden_axis in AXES:
            if hidden_axis == pivot:
                continue
            two = [tuple(sorted((pivot, x))) for x in AXES if x not in (pivot, hidden_axis)]
            unused = [p for p in PAIRS if p not in two]
            for retained in (two, two[::-1]):
                for pair in combinations(STATES, 2):
                    for fault in [None]+unused+["bank"]:
                        ref = rng.sample(pair, 2)
                        probes = rng.sample(unused+[(p,) for p in AXES], 8)
                        names = dict(zip(AXES, rng.sample(range(4), 4), strict=True))
                        mask = lambda m: sum(1 << names[p] for p in m)
                        start = tuple(map(mask, retained))
                        menu = tuple(map(mask, probes))
                        def reading(d, m):
                            stuck = len(m) == 2 and m not in retained and (fault == "bank" or m == fault)
                            return bit(ref[0] if stuck else d, m)
                        packet = [[reading(d, m) for m in retained+probes] for d in ref]
                        returned, receipt = apparatus.borrow(np.asarray(packet, float), tape)
                        require(receipt["before"] == receipt["after"], "Loan restoration failed")
                        restorations += 1
                        ledger.update(bytes.fromhex(receipt["before"]))
                        rows = returned.astype(int).tolist()
                        raw = tuple(tuple(r[:2]) for r in rows)
                        display = tuple(sum(r) for r in raw)
                        answers = tuple(zip(rows[0][2:], rows[1][2:], strict=True))
                        label = truth(*ref, raw, display)
                        if fault != "bank":
                            count += 1
                            strata[str(display[0]) if label != "distinct" else "already"][label] += 1
                        if label == "distinct":
                            continue
                        tests = []
                        for idx in rng.sample([0, 1], 2):
                            d = ref[idx]
                            seen = {i: reading(d, m) for i, m in enumerate(probes)}
                            seen[-1] = tuple(reading(d, m) for m in retained)
                            tests.append((idx, seen))
                        policies = BANK if fault == "bank" else POLICIES
                        for name, parameters in policies.items():
                            one = Counter()
                            choice, refs = score_case(start, menu, display, raw, answers, tests,
                                                       parameters, label, one)
                            summary[name].update(one)
                            by_cause[name+"_"+label].update(one)
                            if display[0] == 1:
                                summary[name+"_count_one"].update(one)
                            ledger.update(encode([name, choice.diagnosis, choice.action, choice.cost,
                                                  choice.channel, choice.viable, refs]))
                            if (name == "full" and fault is None and pivot == 2 and hidden_axis == 7
                                    and retained == two and pair in ((6, 10), (6, 42), (6, 35))):
                                examples[label] = dict(pair=pair, raw=[raw[ref.index(x)] for x in pair],
                                                       decision=choice.diagnosis, remedy=choice.action,
                                                       cost=choice.cost)
    require(count == 120*12*2*5 and restorations == 120*12*2*6, "Incomplete factorial design")
    return dict(presentations=count, strata=dict(strata), controls=dict(summary),
                by_cause=dict(by_cause), examples=examples, restored=restorations,
                decisions_sha256=ledger.hexdigest(),
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         [HERE/"PROTOCOL.md", Path(__file__), Path(observer.__file__),
                          Path(apparatus.__file__)]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run()
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(encode(out))
    require(path.read_bytes() == encode(out), "Benchmark replay drift")
    for name in (*POLICIES, *BANK):
        print(name, dict(out["controls"][name]))
