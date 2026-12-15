"""Independently check the four complementary workers' proposals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh controls250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from itertools import combinations
from math import comb

from bound235 import pins
from peel227 import encoded, mode, need, save
from proof250 import check
from swarm250 import A, BIT, EDGES, EVEN, FULL, N, possible, validate
from swarm249 import reference


def run():
    rows, _, _ = reference()
    first, second = (i for i, f in rows.items() if f[1])
    # Check every button on one full column and one full row.
    # In the other world only the far corner changes.
    h, k = 1, 3
    cross = {}
    for i, f in rows.items():
        for a in A:
            purchased = FULL if i == first else BIT[h]
            raw = purchased if f[a] else 0
            if a == 1 and f[1]:
                raw ^= purchased & (BIT[h] | BIT[k])
            cross[i, a] = purchased, raw
    before = check(rows, cross)
    validate(rows, cross, before)
    need(before["compatible"] and not cross[second, 1][0] & BIT[k], "Visible drift")
    calls = sum(m.bit_count() for m, _ in cross.values())
    cross[second, 1] = (BIT[h] | BIT[k], BIT[k])
    after = check(rows, cross)
    validate(rows, cross, after)
    need(not after["compatible"], "Missing corner undetected")

    # A certificate with two flips on two patterns and one unchanged bit.
    at = lambda t: next(i for i, f in rows.items() if f.index(1) == t)
    proof = [(at(7), 1, 1, 1), (at(2), 1, 2, 1), (at(3), 1, 2, 0)]
    need(not possible(rows, proof) and all(possible(rows, pair) for pair in combinations(proof, 2)),
         "Not a minimal triple")
    paid = {(i, a): (BIT[x], y*BIT[x]) for i, a, x, y in proof}
    audited = check(rows, paid)
    validate(rows, paid, audited)
    need(len(audited["witness"]) == 3, "Missing three-reply certificate")

    # Same cardinality of support. Different promises on its geometry.
    # Check every pair of nonempty settings once. Equality across copies
    # makes this a complete trust test for every row and button.
    any_two = FULL ^ BIT[1]
    pairs = sum(bool(any_two & (BIT[x] | BIT[y])) for x, y in combinations(range(1, N+1), 2))
    need(pairs == comb(N, 2) and N-any_two.bit_count() == 1, "Pair missed")
    need(all((BIT[x] | BIT[y]) & EVEN for x, y in EDGES), "Edge missed")
    need(len(EDGES) == 11*1023, "Unexpected edge count")
    total = len(rows)*len(A)
    prices = dict(any_two=total*any_two.bit_count(), adjacent=total*EVEN.bit_count(),
                  isolated=total*N)
    need(prices["any_two"] == 2*prices["adjacent"], "Expected factor of two")
    return dict(inputs=pins("controls250.py", "delegate250.json", "swarm250.py", "proof250.py"),
                first=first, second=second, cost_before=calls, cost_after=calls+1,
                rejection=after["witness"], minimal=audited["witness"],
                pairs=pairs, placements=total*pairs, edges=len(EDGES), prices=prices)


if __name__ == "__main__":
    write = mode()
    result = run()
    save("controls250.json", encoded(result), write)
    print({k: v for k, v in result.items() if k != "inputs"})
