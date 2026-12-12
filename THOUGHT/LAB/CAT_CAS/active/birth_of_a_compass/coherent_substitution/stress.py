"""Enumerate shear residues and build fresh and panel-specific collisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect coherent false equations with controlled observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a detection decision for calibration
"""
from fractions import Fraction
from itertools import combinations
import json
from math import gcd, lcm, prod

import probe


def check_that(value, message):
    if not value:
        raise ArithmeticError(message)


def twins(B, C):
    g = gcd(B-1, C-1)
    a, b, c = (B-C)//g, (C-1)//g, (B-1)//g
    x, y = (a, b, c), (a, B*b, C*c)
    for u, v, w in (x, y):
        check_that(0 < u < v and u+v == w and gcd(u, v) == 1, "Bad construction")
    return x, y


def least(p, modulus):
    power = p
    while power % modulus != 1:
        power *= p
    return power


def fresh(p, q, k):
    step = least(p, q**k), least(q, p**k)
    B, C = step
    while max(B, C).bit_length() <= 4096:
        if max(B, C) < 2*min(B, C):
            if B < C:
                p, q, B, C = q, p, C, B
            x, y = twins(B, C)
            # Only p on b and q on c change. Both start saturated.
            check_that(x[1] % p**k == 0 and x[2] % q**k == 0, "Not saturated")
            return x, y
        if B < C:
            B *= step[0]
        else:
            C *= step[1]
    return None


def enumerate_probes(pair):
    """Both orientations, all m, and a separate determinant prediction."""
    x, y = pair
    D = abs(x[0]*y[1]-y[0]*x[1])
    check_that(D > 0, "Indistinct primitive sums")
    fresh, hits, occupied = [], [], []
    random = Fraction()
    for p in probe.PANEL:
        check_that((prod(y) % p == 0) == (prod(x) % p == 0), "Support differs")
        roots = []
        for a, b, _ in (x, y):
            roots.append({m for m in range(p) if (b+m*a) % p == 0})
        differences = roots[0] ^ roots[1]
        check_that(bool(differences) == (D % p != 0), "Determinant test failed")
        if prod(y) % p == 0:
            occupied.append(p)
            check_that(not differences, "Occupied prime separated")
            continue
        fresh.append(p)
        for i, reported in enumerate((x, y)):
            m = probe.directed(reported, p)
            check_that(m in roots[i] and ((m in differences) == bool(D % p)),
                       "Wrong directed prediction")
        check_that(len(differences) in (0, 2), "Unexpected count")
        if differences:
            hits.append(p)
        random += Fraction(len(differences), p)
    return dict(occupied=occupied, fresh=fresh, separates=hits,
                directed_rate=str(Fraction(len(hits), len(fresh))) if fresh else None,
                random_rate=str(random/len(fresh)) if fresh else None)


def trap():
    """Force all small odd primes into B-1. The saturated 2 divides b."""
    bank = [p for p in probe.PANEL if p <= 19]
    period = lcm(6, *(p-1 for p in bank if p > 2))
    for j in range(1, 101):
        u = period*j
        B = 2**u
        C, v = 9, 2
        while 9*C < B:
            C *= 9
            v += 2
        if C < B < 2*C:
            x, y = twins(B, C)
            check_that(x[1]%4 == x[2]%9 == 0, "Wrong public cap")
            report = enumerate_probes((x, y))
            check_that(not set(bank).intersection(report["separates"]), "Trap failed")
            # Find a separating prime even if it sits outside the test bank.
            p = 20
            while not (all(p % n for n in range(2, p)) and
                       (x[0]*y[1]-x[1]*y[0]) % p != 0):
                p += 1
            return dict(B_exponent_two=u, C_exponent_three=v,
                        first_separating_prime=p, challenge=probe.directed(y, p),
                        panel=report)
    raise ArithmeticError("No close powers found")


def check(original, previous):
    old = [tuple(map(tuple, z["rows"])) for z in original]
    seen = set(old)
    for filename, field in (("faults.json", "twins"), ("results.json", "cap_two_pairs")):
        d = json.loads((previous/filename).read_bytes())
        for z in d.get("primes", d)[field]:
            seen.add(tuple(map(tuple, z["rows"])))
    known = [enumerate_probes(pair) for pair in old]
    new, oversize, repeated = [], [], []
    for k in (1, 2):
        for p, q in combinations(probe.PANEL[:8], 2):
            pair = fresh(p, q, k)
            if pair is None:
                oversize.append([k, p, q])
            elif pair in seen:
                repeated.append([k, p, q])
            else:
                seen.add(pair)
                new.append(dict(cap=k, p=p, q=q, height_bits=pair[1][2].bit_length(),
                                **enumerate_probes(pair)))
    summary = {}
    for name, rows in [("known", known), ("new", new)]:
        eligible = [r for r in rows if r["fresh"]]
        summary[name] = dict(pairs=len(rows), no_fresh=len(rows)-len(eligible),
                             detected_by_panel=sum(bool(r["separates"]) for r in rows),
                             directed_mean=float(sum(Fraction(r["directed_rate"]) for r in eligible)
                                                 /len(eligible)),
                             random_mean=float(sum(Fraction(r["random_rate"]) for r in eligible)
                                               /len(eligible)))
    return dict(summary=summary, known=known, new=new, oversize=oversize, repeated=repeated,
                constructed_blind_spot=trap())
