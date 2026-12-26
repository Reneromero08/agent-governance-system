"""Spatial input, independent of the Hecke multipliers.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: raw lattice forms, index-prime lines and basis weights.
VERIFICATION INPUTS: none. Does not use classifier or determinant.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

from mpmath import iv as I

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scale"))
from heat import descend
from bank import check, forms

I.dps = 45
LIMIT = 16


def as_iv(x):
    return I.mpf(x.numerator)/x.denominator


def zeta3():
    # Euler transform for eta(3), with all forward differences in [0,1].
    steps = 148
    seq = [Fraction(1, k**3) for k in range(1, steps+1)]
    low = 0
    for j in range(steps):
        low += seq[0]/2**(j+1)
        seq = [a-b for a, b in zip(seq, seq[1:])]
    return (as_iv(low)+I.mpf([0, 1])/2**steps)*4/3


Z3 = zeta3()
Z4 = I.pi**4/90
SIGMA = {m: sum((Fraction(1, j**3) for j in range(1, m+1) if m % j == 0),
                Fraction()) for m in range(1, LIMIT+1)}
# The doubled oscillatory term is bounded by 4 sum (1+5m)/100^m.
# From the first omitted term the ratio is at most .02.
ERR = I.mpf([-1, 1])*5*(1+5*(LIMIT+1))/100**(LIMIT+1)


@lru_cache(None)
def lattice(g):
    a, b, c = g
    check(0 <= b <= a <= c, "reduced row required")
    H = I.sqrt(4*a*c-b*b)/(2*a)
    t = 2*I.pi*H
    check(t > 5, "exponential bound")
    r = I.exp(-t)
    angle = I.pi*b/a
    inner = Z3 + ERR
    for m, sigma in SIGMA.items():
        inner += 2*as_iv(sigma)*(1+t*m)*r**m*I.cos(angle*m)
    return (Z4 + I.pi*inner/(2*H**3))/(a*a)


def rows(d, order, primes):
    values = []
    unique = set()
    work = 0
    for pos in order:
        tree = Counter([forms(d)[pos]])
        for r in primes:
            children = Counter()
            for g, mult in tree.items():
                batch = descend(g, r)
                work += r+1
                for f in batch:
                    children[f] += mult
            tree = children
        unique.update(tree)
        values.append(sum(mult*lattice(f) for f, mult in tree.items()))
    discr = d
    for r in primes:
        discr *= r*r
    check(unique == set(forms(discr)), "missing or repeated level")
    return values, {"rows": len(unique), "index_lines": work}


def combine(values, k, h):
    return values[0] + sum(2*I.cos(2*I.pi*k*j/h)*v
                           for j, v in enumerate(values[1:], 1))


def generate(entry):
    d, h, p, q, r = [entry[k] for k in ("d", "h", "p", "q", "inert")]
    columns, costs = {}, {}
    for primes in [(), (p,), (p, q), (q,), (r,), (p, r)]:
        vals, cost = rows(d, entry["wheel"], primes)
        key = ".".join(map(str, primes)) or "base"
        columns[key] = [combine(vals, i, h) for i in range(h//2+1)]
        costs[key] = cost
    return list(zip(*columns.values(), strict=True)), costs
