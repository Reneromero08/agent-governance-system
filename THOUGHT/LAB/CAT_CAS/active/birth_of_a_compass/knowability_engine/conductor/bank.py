"""Construct arithmetic lessons and anonymous prime-incidence packets.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: discriminants, orders and prime witness search in PLAN.md.
VERIFICATION INPUTS: none. No test composite norm is counted in the release.
"""
from functools import lru_cache
from math import gcd, isqrt
from random import Random

PANEL = {47: [5, 7, 25, 35, 49], 83: [11, 13, 55],
         523: [11, 17, 19, 25, 35], 39: [11, 25, 35, 49, 125]}


def check(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


@lru_cache(None)
def forms(d):
    rows = []
    for a in range(1, 1+isqrt(d//3)):
        for b in range(d % 2, a+1, 2):
            c, rem = divmod(d+b*b, 4*a)
            if rem == 0 and a <= c and gcd(a, b, c) == 1:
                rows.append((a, b, c))
    return tuple(rows)


def mass(form):
    a, b, c = form
    return 1 if b == 0 or b == a or a == c else 2


def count(form, n):
    # One sign per vector. Solve for x at fixed y.
    a, b, c = form
    d = 4*a*c-b*b
    val = 0
    for y in range(1+isqrt(4*a*n//d)):
        delta = 4*a*n - d*y*y
        z = isqrt(delta)
        if z*z == delta:
            val += (z-b*y) % (2*a) == 0
            if y and z:
                val += (-z-b*y) % (2*a) == 0
    return val


def total(d, n):
    return sum(mass(f)*count(f, n) for f in forms(d))


def lessons():
    for d in (23, 31, 43, 59):
        for p in (5, 7):
            for e in range(3):
                disc = d*p**(2*e)
                yield dict(p=p, depth=e, classes=sum(map(mass, forms(disc))),
                           values=[total(disc, p**k) for k in range(7)])


def prime(n):
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % k for k in range(3, isqrt(n)+1, 2))


def witness(form, d):
    a, b, c = form
    tried = 0
    for y in range(1, 257):
        for x in range(256):
            n = a*x*x+b*x*y+c*y*y
            tried += 1
            if n > 127 and gcd(n, d) == 1 and prime(n):
                return n, tried
    raise ValueError(("missing witness", form))


@lru_cache(None)
def release(d, f):
    # Both source layers are independently enumerated. Calibration columns
    # are chosen for coverage, and witness magnitudes are never released.
    child = d*f*f
    fs = forms(d) + (forms(child) if f > 1 else ())
    probes = [witness(g, child) for g in forms(child)]
    check(len({p for p, _ in probes}) == len(probes), "non-unique prime")
    rows = [[count(g, p) for p, _ in probes] for g in fs]
    return rows, dict(primes=len(probes), candidates=sum(t for _, t in probes),
                      largest_prime=max(p for p, _ in probes),
                      counts=len(fs)*len(probes))


def packet(d, f, seed):
    rows, cost = release(d, f)
    rng = Random(seed+d*1009+f)
    order = list(range(len(rows)))
    cols = list(range(cost["primes"]))
    rng.shuffle(order)
    rng.shuffle(cols)
    return [[rows[i][j] for j in cols] for i in order], order, cost
