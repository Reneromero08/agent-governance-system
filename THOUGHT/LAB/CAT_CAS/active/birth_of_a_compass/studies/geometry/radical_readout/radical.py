"""Enumerate normalized coprime sums and audit prime-support ambiguity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B radical.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test whether multiplicity rescues a truncated observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite public S-unit catalogues
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, combinations_with_replacement
import json
from math import gcd, prod
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"automorphic_instruments"))
import apparatus
from inputs import encode, require

PRIMES = (2, 3, 5, 7, 11)
CAP = 100_000
# Digests of sorted (a,b,c) arrays parsed from the two published text tables.
PUBLISHED = {4: (63, "08c4a725aae6caad40fe0e05598f20a5d0e915761060309483958326ce408a83"),
             5: (190, "f15c58b930c15505bff537b2f94a042f06e933e391fccf563cc19d2f8cc8a0d4")}


def catalogue(primes):
    smooth = [1]
    for p in primes:
        for x in smooth.copy():
            while (x := x*p) <= CAP:
                smooth.append(x)
    allowed = set(smooth)
    rows = [(a, b, a+b) for a, b in combinations_with_replacement(sorted(smooth), 2)
            if a+b in allowed and gcd(a, b) == 1]
    digest = sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    require((len(rows), digest) == PUBLISHED[len(primes)], "Published list mismatch")
    return rows


def exponent(x, p):
    k = 0
    while x % p == 0:
        k += 1
        x //= p
    return k


def classes(rows, keys):
    groups = defaultdict(list)
    for t, k in zip(rows, keys, strict=True):
        groups[k].append(t)
    sizes = Counter(map(len, groups.values()))
    return dict(readings=len(groups), singletons=sizes[1], sizes={str(k): v for k, v in sizes.items()},
                indistinguishable_pairs=sum(n*k*(k-1)//2 for k, n in sizes.items())), groups


def run(primes):
    rows = catalogue(primes)
    data = [[[exponent(x, p) for p in primes] for x in t] for t in rows]
    out, receipt = apparatus.borrow(np.asarray(data, float), np.random.default_rng(538080+len(primes)))
    require(out.tolist() == data and receipt["before"] == receipt["after"] and receipt["changed"],
            "Restoration error")
    matrix = out.astype(int).tolist()
    N = prod(primes)
    def clipped(k):
        return [tuple(prod(p**min(k, e) for e, p in zip(term, primes, strict=True))
                      for term in row) for row in matrix]

    support = clipped(1)
    pooled, _ = classes(rows, map(prod, support))
    ordered, ties = classes(rows, support)
    caps = {}
    for k in range(1, CAP.bit_length()+1):
        keys = clipped(k)
        require(keys == [tuple(gcd(x, N**k) for x in t) for t in rows], "Independent cap drift")
        caps[str(k)] = classes(rows, keys)[0]
        if len(set(keys)) == len(rows):
            break

    def with_powers(ps):
        idx = [primes.index(p) for p in ps]
        return classes(rows, [(key, tuple(sum(term[j] for term in row) for j in idx))
                              for row, key in zip(matrix, support, strict=True)])

    singles = {}
    for p in primes:
        singles[str(p)] = with_powers([p])[0]
    for m in range(len(primes)+1):
        minimal = [ps for ps in combinations(primes, m) if with_powers(ps)[0]["readings"] == len(rows)]
        if minimal:
            break

    unresolved = [v for v in with_powers([2])[1].values() if len(v) > 1]
    return dict(primes=primes, states=len(rows), max_c=max(t[2] for t in rows), receipt=receipt,
                table_sha256=PUBLISHED[len(primes)][1], pooled=pooled, ordered=ordered,
                repeated=[dict(support=k, triples=v) for k, v in ties.items() if len(v) > 1],
                with_one_exponent=singles, remaining_after_two_adic=unresolved,
                minimal_fixed_sets=minimal, caps=caps)


def evaluate():
    four, five = run(PRIMES[:4]), run(PRIMES)
    twins = [(3, 1372, 1375), (27, 28, 55)]
    require(four["ordered"]["readings"] == 52 and not four["remaining_after_two_adic"]
            and five["remaining_after_two_adic"] == [twins]
            and all(prod(t) % 11 == 0 for t in twins), "Witness drift")
    return dict(four=four, five=five, search_cap=CAP,
                sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__), HERE/"PROTOCOL.md", Path(apparatus.__file__))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(encode(result))
    require(path.read_bytes() == encode(result), "Arithmetic replay disagrees")
    for key in ("four", "five"):
        row = result[key]
        print(key, row["states"], row["ordered"], row["with_one_exponent"]["2"],
              row["minimal_fixed_sets"], row["caps"]["2"], row["remaining_after_two_adic"])
