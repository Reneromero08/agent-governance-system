"""Reprice the static observer by actual ticket weights over every word and reply.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from fractions import Fraction
from hashlib import sha256

import numpy as np

from landing_source import (FEE_SCALE, HOME, SCALE, check, rows, seal, source_hashes)
from audit_order import mix, orders, population
from motion import KEYS
from use_landing import BORDER, CELL, DENOM, H, choose
from stop_policy import REWARD, WARM

LOCK = {"timing.json": "2b0101bb3bce1cc2edf93e25e16e4215156f0a74c7a13f878083f5a7eaaf48eb"}


def prices():
    # The prototype order is 0,1,...,21. Even locations are A.
    counts, paid, _ = population(8, [list(range(22))])
    n = mix(counts, 2, 30)[:, 22, 22]
    z = mix(11*paid-8978*counts, 2, 30)
    total = 67*z[:, 22, 22, None]
    hit = 2*z[:, 22, 22, None]+28*z[:, 1:22:2, 22]
    check(sum(n) == SCALE and np.all(total-hit < 0), "Miss decision")
    # Apply the fee after multiplying by the actual hit probability.
    val = FEE_SCALE*hit-67*8978*n[:, None]
    by_key = {}
    for order in orders("none"):
        names = [v//2+(11 if v % 2 else 0) for v in order]
        graph = tuple(sorted(tuple(sorted((x, names[i-1]))) for i, x in enumerate(names)))
        g = KEYS.index(graph)
        remap = [order.index(2*i+1)//2 for i in range(11)]
        by_key[g] = val[:, remap]
    literal = np.stack([by_key[g] for g in range(22)])
    formula = np.asarray(CELL, dtype=object)[3*H[None, :, None]+BORDER]
    check(np.array_equal(literal, formula), "Every action value")
    return np.concatenate([literal, np.zeros((22, 2048, 1), dtype=object)], axis=2), n


def lookup(table, p):
    # Evaluate the candidate plan directly on every possible clock.
    return table[:, np.arange(2048), p].sum(axis=1).tolist()


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Matched results changed")
    costs, mass = prices()
    for g in range(22):
        optimum = costs[g].max(axis=1)
        plan = choose([int(g == j) for j in range(22)])
        check(sum(optimum) == REWARD[g][g]+WARM, "Maximum")
        check([v-WARM for v in lookup(costs, plan)] == REWARD[g], "Wrong graph costs")
    keys = np.arange(2048)
    amount, count = 0, 0
    for f, a in zip(rows("forecast.jsonl"), rows("values.jsonl"), strict=True):
        check((f["panel"], f["slot"], f["policy"]) == (a["panel"], a["slot"], a["rule"]),
              "Path name")
        for r, s in zip(f["records"], a["rows"], strict=True):
            q = choose(r["prediction"])
            check(r["size"] == s["size"] and s["policy"] == sha256(q.tobytes()).hexdigest(),
                  "Policy binding")
            v = sum(costs[a["graph"], keys, q])
            check(v == s["value"] and sum(mass[q != 11]) == s["probes"], "Payoff sum")
            count += 1
            amount += v
    check(count == 7040, "Primary path coverage")
    out = dict(hashes=source_hashes(HOME, [*LOCK, "audit_landing.py"]), words=319770, plans=count,
               actions=int(costs[:, :, :11].size), cross=22**2, checksum=str(Fraction(amount, DENOM)))
    seal("audit.json", out, write)
    print("Checked", count, "plans and", out["actions"], "action values", flush=True)
    return out
