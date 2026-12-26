"""Cross-check ordered gaps, small field tables and opposite predictions after identical histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import comb

from untagged import (HOME, PERIODS, check, encode, read, seal, source_hashes)
from moments import reflect, witness

LOCK = "b59c705bc57aab3714f2e51b27094ccd775fcc864bb1bcceb5657c8b28470c72"


def least(gaps):
    return min(gaps[i:]+gaps[:i] for i in range(len(gaps)))


def gap_census(row):
    # Instead of bit masks, enumerate positive compositions into
    # inter-event gaps. Strict minima exclude all shorter cycles.
    p, k = row["period"], row["high"]
    pair, triple, sym = Counter(), set(), 0
    for cuts in combinations(range(1, p), k-1):
        marks = (0,)+cuts
        gaps = tuple(v-u for u, v in zip(marks, cuts+(p,)))
        if any(gaps >= gaps[i:]+gaps[:i] for i in range(1, k)):
            continue
        sym += least(gaps[::-1]) == gaps
        two, three = bytearray(p), bytearray(p*p)
        for x in marks:
            later = sorted((y-x) % p for y in marks if y != x)
            for i in later:
                two[i] += 1
            for a, b in combinations(later, 2):
                three[p*a+b] += 1
        pair[bytes(two)] += 1
        triple.add(bytes(three))  # Only distinct lags. No lower moments included.
    n = sum(pair.values())
    collisions = sum(comb(v, 2) for v in pair.values())
    mirrors = (n-sym)//2
    first, last = row["levels"]
    check((n, len(pair), collisions, mirrors, len(triple)) ==
          (row["rotation_classes"], first["classes"], first["pairs"],
           first["mirror_pairs"], last["classes"]), "Gap reconstruction")
    return dict(p=p, classes=n, distinct_pairs=len(pair), distinct_triples=len(triple),
                symmetric=sym, nonmirror=collisions-mirrors,
                digest=sha256(b"".join(sorted(triple))).hexdigest())


def field(p):
    # Reproduce the finite cases in RECONSTRUCTION.md without
    # enumerating all 354817320 balanced words of length 33.
    m = p//11
    b = {1: 1, 2: 6, 3: 2}[m]
    check(len({(i % 11, i % m) for i in range(p)}) == p, "Not a grid")
    check(len({(i % 11, pow(b, i, 7)) for i in range(p)}) == p, "Incorrect order")
    rows = list(product(range(2), repeat=m))
    patterns = {}
    for ratio in sorted({pow(b, i, 7) for i in range(m)}):
        coeff = [sum(x*ratio**j for j, x in enumerate(row)) % 7 for row in rows]
        if ratio == 1:
            check(coeff == list(map(sum, rows)) and 4*m % 11 != 0, "Row counts")
        else:
            check(coeff[0] == coeff[-1] == 0 and len(set(coeff)) == 2**m-1, "Row aliases")
        patterns[str(ratio)] = coeff
    # Addition passes over an isolated bad frequency by adding two.
    reached = {1}
    for k in range(2, p):
        if k % 11:
            step = 1 if (k-1) % 11 else 2
            check({step, k-step} <= reached, "Broken propagation")
            reached.add(k)
    check(p-1 in reached and all((i-1) % p in reached for i in range(0, p, 11)), "Closing")
    excluded = 0 if m == 1 else comb(11, 4)
    return dict(p=p, b=b, rows=rows, coefficients=patterns, good=sorted(reached),
                primitive_classes=(comb(p, 4*m)-excluded)//p)


def opposite(example):
    # Uniform unknown start. Condition on three successive first
    # symbols 0. Each time partner 1 is a known neighbor of 0.
    history, future = [], []
    for key in ("a", "b"):
        q = [15 if j in example[key] else 1 for j in range(22)]
        history.append(sum(q[i]*q[(i+1) % 22] for i in range(22)))
        future.append(sum(q[i]*q[(i+1) % 22]*q[(i+2) % 22] for i in range(22)))
    check(history[0] == history[1] and future == example["tickets"], "Triples")
    den = history[0]*67
    check(11*future[0] < den < 11*future[1], "No decision reversal")
    return dict(history=history, next_numerators=future, denominator=den,
                advantage_at_eleven=[11*x-den for x in future])


def run(write=False):
    check(source_hashes(HOME, ["moments.json"])["moments.json"] == LOCK, "Changed census")
    rows = read("moments.json")["census"]
    orbit = [pow(7, i, 11) for i in range(10)]
    check(sorted(orbit) == list(range(1, 11)) and pow(7, 10, 11) == 1, "Bad orbit")
    a = 2**11-1+2**12
    ex = witness(a, reflect(a, 33), 33)
    check(ex["first"] == 3 and ex["reverse"], "Lower bound for 33")
    rec = dict(hashes=source_hashes(HOME, ["algebra.py", "moments.json"]),
               gaps=[gap_census(r) for r in rows], orbit=orbit,
               tables=[field(p) for p in PERIODS], witness33=ex,
               prediction=opposite(rows[1]["witnesses"][1]))
    seal("algebra.json", rec, write)
    print("Gap counts", [g["distinct_triples"] for g in rec["gaps"]], rec["prediction"])
    return rec
