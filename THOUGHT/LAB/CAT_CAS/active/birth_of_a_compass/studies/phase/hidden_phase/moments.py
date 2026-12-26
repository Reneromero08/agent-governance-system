"""Enumerate primitive necklaces and the exact order of observable correlations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations
from math import comb, prod

from untagged import (ADJ, EDGES, HOME, PERIODS, PINS, READINGS, check, encode, seal,
                      source_hashes)


def rotate(word, p, lag):
    return ((word >> lag) | (word << (p-lag))) & ((1 << p)-1)


def canonical(word, p):
    return min(rotate(word, p, j) for j in range(p))


def reflect(word, p):
    return canonical(sum(((word >> j) & 1) << (-j % p) for j in range(p)), p)


def classes(p):
    # Every nonempty orbit has a high position at zero in at least
    # one representative. Retain just the strict rotation minima.
    k = 4*p//11
    for rest in combinations(range(1, p), k-1):
        x = 1+sum(1 << i for i in rest)
        if all(rotate(x, p, j) > x for j in range(1, p)):
            yield x


def digits(x, p):
    return [j for j in range(p) if x >> j & 1]


def moments(x, p, m):
    # C(S) counts translations of S wholly contained in the high set.
    # It suffices to use sets containing zero since C(S+j) = C(S).
    cols = [rotate(x, p, j) for j in range(1, p)]
    if m == 2:
        return bytes((x & a).bit_count() for a in cols)
    if m == 3:
        return bytes((x & a & b).bit_count() for a, b in combinations(cols, 2))
    out = bytearray()
    for others in combinations(cols, m-1):
        z = x
        for other in others:
            z &= other
        out.append(z.bit_count())
    return bytes(out)


def law(x, p, lags, weights=(1, 15)):
    # Condition on the first symbols all being 0 and look for all
    # partners 1. The known local star certifies adjacency in every map.
    return sum(prod(weights[x >> ((i+j) % p) & 1] for j in lags) for i in range(p))


def witness(a, b, p):
    check(a < b and canonical(a, p) == a and canonical(b, p) == b, "Noncanonical witness")
    for m in range(2, a.bit_count()+1):
        left, right = moments(a, p, m), moments(b, p, m)
        if left == right:
            continue
        ix = max(range(len(left)), key=lambda k: abs(left[k]-right[k]))
        lags = (0,)+list(combinations(range(1, p), m-1))[ix]
        u, v = law(a, p, lags), law(b, p, lags)
        check(u-v == 14**m*(left[ix]-right[ix]), "Incorrect witness")
        return dict(a=digits(a, p), b=digits(b, p), reverse=reflect(a, p) == b,
                    first=m, lags=lags, counts=[left[ix], right[ix]], tickets=[u, v],
                    denominator=p*67**m, pairs=list(moments(a, p, 2)))
    raise ValueError("No separating moment")


def reduction(words, p):
    groups = [words]
    report, examples = [], []
    for depth in range(2, 4*p//11+1):
        new = []
        for group in groups:
            if len(group) == 1:
                new.append(group)
                continue
            table = defaultdict(list)
            for x in group:
                table[moments(x, p, depth)].append(x)
            new.extend(table.values())
        groups = sorted(new)
        check(sum(map(len, groups)) == len(words), "Missing class")
        pairs = [(a, b) for g in groups for a, b in combinations(g, 2)]
        rev = [(a, b) for a, b in pairs if reflect(a, p) == b]
        other = [(a, b) for a, b in pairs if reflect(a, p) != b]
        report.append(dict(order=depth, classes=len(groups), unique=sum(len(g) == 1 for g in groups),
                           pairs=len(pairs), mirror_pairs=len(rev), other_pairs=len(other),
                           sizes={str(k): v for k, v in sorted(Counter(map(len, groups)).items())},
                           partition_sha=sha256(encode(groups)).hexdigest()))
        for kind in (rev, other):
            if kind:
                a, b = min(kind)
                examples.append(witness(a, b, p))
        if not pairs:
            break
    check(len(groups) == len(words), "Unresolved at full word")
    return report, examples


def collision(x, p, lag):
    k, c = x.bit_count(), (x & rotate(x, p, lag)).bit_count()
    return 10884*k + 6852*(p-k) - 14784*(k-c)


def census(p):
    words = sorted(classes(p))
    k = 4*p//11
    # Every strict rotation minimum accounts for p shifts. For
    # 22 positions the only shorter option is a repeated 11-word.
    skipped = comb(p, k)-p*len(words)
    check(skipped == (0 if p == 11 else comb(11, 4)), "Missing rotations")
    for x in words:
        peak = collision(x, p, p)
        check(all(collision(x, p, j) < peak for j in range(1, p)), "Aliased fundamental")
    levels, examples = reduction(words, p)
    return dict(period=p, high=k, words=comb(p, k), nonprimitive=skipped,
                rotation_classes=len(words), levels=levels, witnesses=examples,
                least_order=levels[-1]["order"])


def generator_audit():
    pairs = [(u, v) for u in range(12) for v in READINGS[u]]
    high = [15 if set(EDGES[u]) & set(EDGES[v]) else 1 for u, v in pairs]
    low = [1 if set(EDGES[u]) & set(EDGES[v]) else 9 for u, v in pairs]
    check(sum(high) == sum(low) == 12*67 and high.count(15) == low.count(1) == 48,
          "Different alphabet")
    check(all(4*a+7*b == 67 for a, b in zip(high, low)), "Nonuniform one time")
    values = [sum(x*y for x, y in zip(a, b)) for a, b in ((high, high), (high, low), (low, low))]
    check(values == [10884, 1476, 6852], "Wrong collision coefficients")
    for (u, v), a, b in zip(pairs, high, low):
        check(4*a*a+7*b*b == (907 if ADJ[u, v] else 571), "Period incidence")
    return dict(dot=values, full_lag=[907, 571], ordered_pairs=len(pairs))


def run(write=False):
    rec = dict(hashes=source_hashes(HOME, [*PINS, "untagged.py", "moments.py"]),
               one_pair=generator_audit(), census=[census(p) for p in (11, 22)])
    seal("moments.json", rec, write)
    for row in rec["census"]:
        print(row["period"], row["rotation_classes"],
              [(x["order"], x["classes"], x["other_pairs"]) for x in row["levels"]], flush=True)
    return rec
