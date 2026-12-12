"""Constructed twins, response substitutions and independent ordinary calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B faults.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test selective refinement of local measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic on a known prime panel
OFF-FRAME: resolves a value for calibration
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import gcd, prod
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from sympy import factorint

import policy
from run import (HERE, Ledger, SEED, encode, observe, receipt, require, split_two,
                 tape_state, transfer)

sys.path.insert(0, str(HERE.parent/"diagnosing_ambiguity"))
import benchmark as bank

# Small reproducible stress panel, selected for tractable exact factorization.
# Include the odd axes 3 and 5 even at cap two.
TESTS = [(1, 2, 3), (1, 2, 7), (1, 3, 5), (1, 5, 7),
         (2, 2, 3), (2, 2, 5), (2, 2, 7), (2, 3, 5), (2, 3, 7), (2, 3, 11),
         (3, 2, 3), (4, 2, 3)]


def factors(n):
    result = {int(p): int(e) for p, e in factorint(n).items()}
    require(n == prod(p**e for p, e in result.items()) and
            all(p > 1 and e > 0 for p, e in result.items()), "Factorization failed")
    return result


@lru_cache(None)
def certify_prime(n):
    """Check a Lucas primality witness for each prime divisor of n-1 recursively."""
    if n == 2:
        return
    require(n > 2, "Nonprime factor")
    for p in factors(n-1):
        certify_prime(p)
        require(any(pow(a, n-1, n) == 1 and gcd(pow(a, (n-1)//p, n)-1, n) == 1
                    for a in range(2, 128)), "Missing primality witness")


def generate(p, q, k):
    require(k > 0 and p != q, "Invalid pair")
    certify_prime(p)
    certify_prime(q)

    def step(x, m):
        value = x
        while value % m != 1:
            value *= x
        return value
    u = step(p, q**k)
    v = step(q, p**k)
    B, C = u, v
    while max(B, C) >= 2*min(B, C):
        if B < C:
            B *= u
        else:
            C *= v
    if B < C:
        p, q = q, p
        B, C = C, B
    g = gcd(B-1, C-1)
    a, b, c = (B-C)//g, (C-1)//g, (B-1)//g
    require(1 < C < B < 2*C and not (B-1) % q**k and not (C-1) % p**k, "Bad powers")
    require(a < b and c < C*c, "Bad ordering")
    return (p, q), (B, C), ((a, b, c), (a, B*b, C*c))


def substitutions(k, pair, locked, totals):
    """Substitute the other row's answer on ONE requested differing axis."""
    base, slots, e = locked[0]
    other = locked[1][2]
    plan = policy.selective(slots)
    changed = [p for p in e if e[p] != other[p]]
    paid = [p for p, _ in plan if p in changed]
    require(paid, "Cannot separate the pair")
    for p in paid:
        bad = dict(e)
        bad[p] = other[p]
        for scenario, sensors in [("honest", (e, e)), ("lone", (bad, None)),
                                  ("independent", (bad, e)), ("shared", (bad, bad))]:
            first, second = sensors
            answer, alarm = policy.decode(base, slots, k, plan, first.__getitem__,
                                          None if second is None else second.__getitem__)
            t = totals[scenario]
            t["cases"] += 1
            t["alarm"] += alarm
            t["abstained"] += answer is None
            t["correct"] += answer == pair[0]
            t["wrong"] += answer is not None and answer != pair[0]
            t["accepted_twin"] += answer == pair[1]
        # Independent of duplicate sensors, buying the entire exact vector
        # exposes any one substituted coordinate via the arithmetic constraint.
        full = tuple((q, i) for i in range(3) for q in slots[i])
        answer, alarm = policy.decode(base, slots, k, full, bad.__getitem__)
        require(alarm and answer is None, "One changed exponent escaped the sum check")
        # The same bad vector is one error from the other valid equation.
        require(sum(bad[q] != other[q] for q in bad) == 1, "Not an ambiguous repair")
        totals["full"]["rejected"] += 1
        totals["full"]["at_least_two_repairs"] += 1
    return paid


def stress():
    rng = np.random.default_rng(SEED)
    tape = tape_state()
    bench = Ledger()
    twins = []
    totals = defaultdict(Counter)
    for k, p, q in TESTS:
        axes, powers, pair = generate(p, q, k)
        rows = [tuple(row) for row in json.loads(transfer(encode(pair), rng, tape))]
        primes = sorted({f for n in rows[0] for f in factors(n)})
        for t in primes:
            certify_prime(t)
        locked = []
        for a, b, c in rows:
            require(0 < a < b and a+b == c and gcd(a, b) == 1, "Bad sum")
            packet = observe((a, b, c), primes, k)
            locked.append(packet)
            bench.score((a, b, c), k, *packet)
        (base, slots, e), (other_base, other_slots, f) = locked
        require((base, slots) == (other_base, other_slots) and e.keys() == f.keys() and
                {t for t in e if e[t] != f[t]} == set(axes), "Wrong distance")
        require(split_two(*rows) == (2 in axes), "Favorite channel inconsistency")
        bought = substitutions(k, rows, locked, totals)
        substitutions(k, rows[::-1], locked[::-1], totals)
        twins.append(dict(cap=k, axes=axes, powers=powers, rows=rows, slots=slots,
                          plan=policy.selective(slots), bought_differences=bought,
                          split_by_two=split_two(*rows)))
    return dict(tape=receipt(tape), twins=twins, substitutions=dict(totals), **bench.result())


def ordinary_audit():
    """Run the old test byte for byte. Only the evaluator sees the healthy copy."""
    by_cause = defaultdict(Counter)
    original_truth = bank.truth
    original_score = bank.score_case
    tag = tuple(list(bank.BANK["violated_bound"]))  # distinct identity, same parameters
    pair = None

    def remember(x, y, raw, display):
        nonlocal pair
        pair = x, y
        return original_truth(x, y, raw, display)

    def audit(start, menu, display, raw, answers, tests, parameters, correct, log):
        chosen, refs = original_score(start, menu, display, raw, answers, tests,
                                      parameters, correct, log)
        if parameters is tag:
            # After the original decision is locked, repeat the ordinary
            # family with a healthy bank on the same known preparations.
            x, y = pair
            healthy = sum(bank.bit(x, m) != bank.bit(y, m) for m in bank.PAIRS)
            stuck = sum(a != b for m, (a, b) in zip(menu, answers, strict=True)
                        if m.bit_count() == 2)
            require(stuck == 0, "Wrong fault regime")
            diagnosis = "procedural" if raw[0] != raw[1] else (
                "sampling" if healthy else "structural")
            t = by_cause[correct]
            t["cases"] += 1
            t["false_structural"] += chosen.diagnosis == "structural" and correct != "structural"
            t["solved_but_wrong_cause"] += (refs is not None and log["test_correct"] == 2
                                           and chosen.diagnosis != correct)
            t["abstained"] += refs is None
            t["healthy_ordinary_separates"] += healthy > 0
            t["audited_correct"] += diagnosis == correct
        return chosen, refs

    with patch.dict(bank.BANK, violated_bound=tag), patch.object(bank, "truth", remember), \
            patch.object(bank, "score_case", audit):
        result = bank.run()
    prior = (bank.HERE/"results.json").read_bytes()
    require(bank.encode(result) == prior, "Earlier experiment drifted")
    require({c: t["cases"] for c, t in by_cause.items()} ==
            dict(procedural=384, structural=192, sampling=384), "Incomplete bank audit")
    return dict(by_cause=dict(by_cause), prior_sha256=sha256(prior).hexdigest(),
                extra_comparisons_per_case=len(bank.PAIRS))


def evaluate():
    return dict(primes=stress(), bank=ordinary_audit(),
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         [HERE/"PROTOCOL.md", HERE/"run.py", Path(policy.__file__),
                          Path(__file__), Path(bank.__file__), Path(bank.observer.__file__),
                          Path(bank.apparatus.__file__)]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = evaluate()
    data = encode(report)
    path = HERE/"faults.json"
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "Fault replay drift")
    print(report["primes"]["substitutions"], report["bank"])
