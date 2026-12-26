"""Recompute all orders with uncompressed pairs and all outcomes with actual final panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from functools import cache
from itertools import combinations_with_replacement, product

import numpy as np

from orders import RATES, pilots
from panels import HOME, TEST, cases, check, digest, encode, read, seal, source_hashes
from policy import FEES, FIRST, WIDTHS
from score import SHAPE, load, orders


def tree(first, middle, final):
    """Backward induction on the actual three panels, retaining each level's answers."""
    endings = [max(int(bool(col & group))+int(bool(group & ~col)) for col in final)
               for group in range(256)]
    values = []
    for k in WIDTHS:
        def play(group):
            return max(endings[group & c]+endings[group & ~c] for c in middle[:k])
        values.append([play(a)+play(255-a) for a in first])
    return values


@cache
def parts(a, b):
    def possibilities():
        for u, v in ((a, b), (b, a)):
            for x, y in product((u, 255-u), (v, 255-v)):
                yield (x.bit_count(), y.bit_count(), (x & y).bit_count())
    i, j, z = min(possibilities())
    return 100*i+10*j+z


def feature_rows(first, saved):
    def mean(t, i):
        total, count = t.get(str(i), (0, 1))
        q, r = divmod(4096*total, count)
        return q + int(2*r >= count)
    sizes = [min(x.bit_count(), (255-x).bit_count()) for x in first]
    singles = [mean(saved["means"], x) for x in sizes]
    pairs = []
    for i, j in combinations_with_replacement(range(len(first)), 2):
        a, b = first[i], first[j]
        d = z = 0
        if a != b and a+b != 255:
            key = parts(a, b)
            d = mean(saved["joint"], key)
            z = mean(saved["pooled"], key//10)
        pairs.append((16*(singles[i]+singles[j]), d, z, i*16+j))
    return singles, pairs, max(sizes)


def thresholds(g, scale):
    return (1 << sum(g*256 > scale*fee for fee in FEES))-1


def recompute(features, n, k, e, gates):
    singles, pairs, largest = features
    # A duplicate of an earlier partition can tie an included pair only if
    # the earlier diagonal is available first. Only let duplicate scores be zero.
    base = max(singles)
    best = alt = -1
    for mean, d, z, pair in pairs:
        val = mean + abs(16-e)*d
        if val > best:
            best, choice = val, pair
        val = mean + abs(16-e)*z
        if val > alt:
            alt, other = val, pair
    masks = []
    bucket = 0 if e in (0, 32) else 2 if 10 < e < 22 else 1
    key = f"{n}/{k}/{bucket}"
    for name in (key, key+"/"+str(largest)):
        gain, count = gates.get(name, (0, 1))
        masks.append(thresholds(gain, count*32))
    return [singles.index(base), choice, thresholds(best-32*base, 1048576),
            other, thresholds(alt-32*base, 1048576), *masks]


def expected(code, row, errors, rate):
    a, b = divmod(code, 16)
    if row[a] > row[b]:
        a, b = b, a
    return sum(row[a] if (r < rate) != (errors > 16) else row[b] for r in range(4))


def verify(write=False):
    saved, frozen = read("fit.json"), orders()
    total = np.zeros(SHAPE, dtype=np.int64)
    count = 0
    for s, t, first, middle, end in cases(TEST):
        proof = tree(first, middle, end)
        for x, n in enumerate(FIRST):
            rows = [feature_rows(first[:n], saved["counts"][str(k)]) for k in WIDTHS]
            for r, (rate, e) in enumerate(zip(RATES, pilots(s), strict=True)):
                a, b, c, d, plans = next(frozen)
                check((a, b, c, d) == (s, t, n, e), "Wrong pilot log")
                for y, (k, v, features, plan) in enumerate(zip(WIDTHS, proof, rows, plans, strict=True)):
                    check(recompute(features, n, k, e, saved["gates"]) == plan, "Order mismatch")
                    single, pair, buy, alt, pooled, width, balance = plan
                    base, paid, other = 4*v[single], expected(pair, v, e, rate), expected(alt, v, e, rate)
                    cell = total[s-TEST.start, x, y, r]
                    for f in range(4):
                        for m, mask in enumerate((buy, 0, 15, width, balance, pooled)):
                            asks = int(mask >= 2**f)
                            cell[m, f, 0] += asks
                            cell[m, f, 1] += (paid if m != 5 else other) if asks else base
                    count += 1
    check(next(frozen, None) is None and count == 245760, "Missing cases")
    check(np.array_equal(total, load()), "Wrong stream score")
    hashes = source_hashes(HOME, ["results.json", "audit.py"])
    seal("audit.json", encode(dict(hashes=hashes, orders=count, policies=6, fees=4,
                                   reconciled=int(total.size), trees=len(TEST)*32*5)), write)
    print("Order and outcome audit", digest("audit.json"), count, flush=True)
