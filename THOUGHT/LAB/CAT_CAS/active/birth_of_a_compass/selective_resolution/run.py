"""Streaming exact-channel benchmark. The table is evaluation material only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check --table /path/to/s16.txt
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test selective refinement of local measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic on a known prime panel
OFF-FRAME: resolves a value for calibration
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from math import gcd, prod
from pathlib import Path
import random
import sys

import numpy as np
import policy

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"automorphic_instruments"))
import apparatus
from inputs import encode, require

P = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
COUNTS = (1, 4, 17, 63, 190, 545, 1433, 3649, 8828, 20015, 44641, 95358, 199081,
          412791, 839638, 1663449)
SOURCE = "80f3cd4e2535285f9a5c5811d9646b60523f7caef6fb0506202af761a743da98"
SEED = 538090


def observe(row, primes, k):
    """Split the public projection from the locked exponent readings."""
    base = [1, 1, 1]
    slots = [[], [], []]
    exact = {}
    for i, n in enumerate(row):
        for p in primes:
            if n % p:
                continue
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            base[i] *= p**min(e, k)
            if e >= k:
                slots[i].append(p)
                exact[p] = e
            if n == 1:
                break
        require(n == 1, "Outside prime panel")
    return tuple(base), tuple(map(tuple, slots)), exact


def gamma(n):
    require(n > 0, "Nonpositive gamma code")
    return 2*n.bit_length()-1


class Ledger:
    def __init__(self):
        self.rng = random.Random(SEED)
        self.totals = [Counter() for _ in policy.NAMES]
        self.hist = [Counter() for _ in policy.NAMES]
        self.strata = Counter()
        self.better_bits = Counter()

    def score(self, row, k, base, slots, exact):
        # Independent calls can have identical transcripts. Reuse their decoded
        # answer only within the current row, and charge each policy in full.
        plans = policy.plans(slots, self.rng)
        opt = len(exact) - max(map(len, slots))
        require(len(plans[0]) == opt and 3*opt <= 2*len(exact), "Bound failed")
        self.strata[len(exact), opt] += 1
        cache = {}
        for j, plan in enumerate(plans):
            if plan not in cache:
                require(all(p in slots[i] for p, i in plan), "Invalid slot")
                paid = {p: exact[p] for p, _ in plan}
                require(len(paid) == len(plan), "Repeated purchase")
                # No unrequested answer is reachable from this callback.
                proposal, alarm = policy.decode(base, slots, k, plan, paid.__getitem__)
                require(not alarm and proposal in (None, row), "False identification")
                bits = sum(gamma(e-k+1) for e in paid.values())
                cache[plan] = proposal, bits
            proposal, bits = cache[plan]
            if j == 0:
                baseline = bits
            if j < 5:
                require(proposal == row and len(plan) >= opt, "Incomplete recovery")
            if proposal and bits < baseline:
                self.better_bits[policy.NAMES[j]] += 1
            counts = self.totals[j]
            counts["recovered" if proposal else "abstained"] += 1
            counts["requests"] += len(plan)
            counts["reply_bits"] += bits
            self.hist[j][len(plan)] += 1

    def result(self):
        return dict(policies={name: dict(recovered=t["recovered"], abstained=t["abstained"],
                                         requests=t["requests"], reply_bits=t["reply_bits"],
                                         fewer_bits_than_selective=self.better_bits[name],
                                         request_histogram=dict(sorted(hist.items())))
                              for name, t, hist in zip(policy.NAMES, self.totals, self.hist,
                                                       strict=True)},
                    saturated_and_bought=[[n, m, self.strata[n, m]] for n, m in sorted(self.strata)])


def transfer(raw, rng, tape):
    # Only single bytes are cast to floats. Equation terms stay arbitrary precision.
    out, receipt = apparatus.borrow(np.frombuffer(raw, np.uint8), rng)
    read = out.astype(np.uint8).tobytes()
    require(receipt["before"] == receipt["after"] and raw == read, "Tape drift")
    tape["loans"] += 1
    tape["changed"] += receipt["changed"]
    tape["bytes"] += receipt["bytes"]
    tape["ledger"].update(bytes.fromhex(receipt["before"]))
    return read


def tape_state():
    return dict(loans=0, changed=0, bytes=0, ledger=sha256())


def receipt(tape):
    return dict(tape, ledger=tape["ledger"].hexdigest())


def rows(path, tape):
    h = sha256()
    rng = np.random.default_rng(SEED)
    with path.open("rb") as src:
        while chunk := src.readlines(1 << 17):
            raw = transfer(b"".join(chunk), rng, tape)
            h.update(raw)
            for line in raw.splitlines():
                if line.startswith(b"#"):
                    continue
                r, a, plus, b, eq, c, _ = line.split()
                a, b, c = int(a), int(b), int(c)
                require(r.endswith(b":") and plus == b"+" and eq == b"=" and 0 < a <= b
                        and a+b == c and gcd(a, b) == 1, "Invalid equation")
                yield int(r[:-1]), (a, b, c)
    require(h.hexdigest() == SOURCE, "Wrong table")


def clipped(row, radical, k):
    return tuple(gcd(n, radical**k) for n in row)


def split_two(x, y):
    return (prod(x) & -prod(x)) != (prod(y) & -prod(y))


def catalogue(path):
    audit = tape_state()
    bench = Ledger()
    seen = set()
    pairs = []
    strata = [Counter() for _ in P]
    for r, group in groupby(rows(path, audit), lambda item: item[0]):
        require(r not in seen, "Split radical block")
        seen.add(r)
        primes = tuple(p for p in P if r % p == 0)
        require(primes and prod(primes) == r, "Bad radical")
        level = P.index(primes[-1])
        totals = strata[level]
        known = set()
        one = Counter()
        two = defaultdict(list)
        three = Counter()
        for _, row in group:
            require(row not in known and gcd(prod(row), r) == r, "Repeated or mislabeled row")
            known.add(row)
            base, slots, exact = observe(row, primes, 2)
            require(base == clipped(row, r, 2), "Two encodings disagree")
            bench.score(row, 2, base, slots, exact)
            one[clipped(row, r, 1)] += 1
            two[base].append(row)
            three[clipped(row, r, 3)] += 1
        for bucket in two.values():
            if len(bucket) > 1:
                require(len(bucket) == 2, "Larger tie")
                pairs.append(dict(first_panel=level+1, rows=bucket,
                                  split_by_two=split_two(*bucket)))
        totals["rows"] += len(known)
        for k, sizes in enumerate((one.values(), map(len, two.values()), three.values()), 1):
            totals["pairs_cap_"+str(k)] += sum(n*(n-1)//2 for n in sizes)
    nested = []
    cumulative = Counter()
    for p, s, expected in zip(P, strata, COUNTS, strict=True):
        cumulative.update(s)
        require(cumulative["rows"] == expected, "Nested count mismatch")
        nested.append(dict(cumulative, last_prime=p))
    require(len(pairs) == 8 == sum(x["split_by_two"] for x in pairs)
            and not cumulative["pairs_cap_3"], "Census drift")
    return dict(source_sha256=SOURCE, tape=receipt(audit), seed=SEED, nested=nested,
                base_bits_per_row=3*len(P), cap_two_pairs=pairs, **bench.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--table", required=True, type=Path)
    args = parser.parse_args()
    report = catalogue(args.table)
    report["sources"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in
                         [HERE/"PROTOCOL.md", Path(policy.__file__), Path(__file__),
                          Path(apparatus.__file__)]}
    data = encode(report)
    path = HERE/"results.json"
    if args.write:
        path.write_bytes(data)
    require(path.read_bytes() == data, "Census replay drift")
    print(report["nested"][-1], report["policies"])
