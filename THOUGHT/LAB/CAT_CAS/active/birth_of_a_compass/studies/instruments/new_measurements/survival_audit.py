#!/usr/bin/env python3
"""Alternate environment for the same learner, independent of the pulse simulator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error survival_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic fixed finite feasibility and counterexample test, no optimization
"""

import json
from collections import Counter
from math import gcd
from pathlib import Path

import survival as s


def check(case, row):
    suite, i = case["suite"], case["index"]
    # Reuse only the fixture generator and learner. Neither rig.purchase
    # nor the simulator's debit, jobs or snapshot methods run here.
    fixture = s.World(i, row, suite)
    initial = fixture.initial
    labels = fixture.g
    charges = [0] * 8
    stats = Counter()
    phase = []

    def left(j):
        return initial[labels[j]] - sum(
            charges[k] for k in range(8) if labels[k] == labels[j]
        )

    def pay(j, amount, kind):
        charges[j] += amount
        assert left(j) > 0
        stats[kind] += amount

    def clock():
        phase.append("tick")
        for j in range(8):
            pay(j, 40, "clock")

    def probe(width, readers):
        phase.append("read")
        signs = {
            j: s.I.DARK
            if gcd(row[0], width) > 1
            else s.I.DIFFER
            if left(j) % width
            else s.I.MATCH
            for j in readers
        }
        price = 32 * width**2 - 8 * width + 63
        for j in range(8):
            if j in readers:
                pay(j, ((price + width - 1) // width) * width, "probe")
            else:
                pay(j, 40, "idle")
        return signs

    def jobs(requests):
        phase.append("job")
        ok = {}
        for j, q in requests.items():
            assert q > 0
            ok[j] = left(j) >= q
            if ok[j]:
                pay(j, q, "job")
            else:
                stats["no"] += 1
        for j in range(8):
            pay(j, 40, "reply")
        return ok

    links, answers, ledger, _ = s.learn(
        probe, pay, jobs, clock, 44100 + i + (2000 if suite == 2 else 0)
    )
    expected = case["live"]
    assert expected["status"] == "verified"
    assert ledger == charges and sum(charges) == expected["charged"]
    assert answers == [initial[x] for x in labels]
    assert all(
        links[j] == {k for k in range(8) if labels[k] == labels[j]} for j in range(8)
    )
    assert min(map(left, range(8))) == expected["minimum"]
    assert phase[-322:] == ["job", "read"] + ["tick"] * 320
    assert stats["no"] == len(initial) == expected["counts"]["refused"]
    assert stats["job"] == expected["counts"].get("work", 0)
    assert sum(expected["counts"].get(k, 0) for k in s.CATEGORIES) == sum(charges)
    return sum(charges)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    data = json.loads(Path(__file__).with_name("survival_receipt.json").read_text())
    rows = list(s.e.populations())
    assert [(c["suite"], c["index"]) for c in data["cases"]] == [
        (i, j) for i in range(3) for j in range(32)
    ]
    amount = sum(check(c, rows[c["index"]][2]) for c in data["cases"])
    print("Arithmetic replay passed, 96 worlds, credits", amount)
