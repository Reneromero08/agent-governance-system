"""Enclose minimax real-axis prices in the independent Hecke interval model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B budget192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import isqrt
import re

from digitbase import P, HERE, check, finish, options, pins, require
from verify188 import kernel

N = 10000
SCALE = 10**30
DIGITS = 10**12


def zeta(s):
    # Floor every term, then sandwich the tail by two integrals.
    partial = sum(SCALE//(n**s) for n in range(1, N+1))
    return (Q(partial, SCALE)+Q(1, (s-1)*(N+1)**(s-1)),
            Q(partial+N, SCALE)+Q(1, (s-1)*N**(s-1)))


def prime_list():
    ps = []
    for n in range(2, 3000):
        if all(n % p for p in ps if p*p <= n):
            ps.append(n)
    require(tuple(ps[:12]) == P and ps[12] == 41, "Prime enumeration")
    return ps


def width(p, a):
    return Q((p**a+1)*(p**(a+1)+1), (p**a-1)*(p**(a+1)-1))


def ticks(ratio):
    lo, hi = ratio
    # Rigorous inclusive enclosure in units 1e-12 of sqrt(ratio)-1.
    return [isqrt(DIGITS**2*lo.numerator//lo.denominator)-DIGITS,
            isqrt(DIGITS**2*hi.numerator//hi.denominator)+1-DIGITS]


def budget(a, ps):
    z, t, u, v = map(zeta, (a, a+1, 2*a, 2*a+2))
    L = (z[0]*t[0])**2/(u[1]*v[1])
    U = (z[1]*t[1])**2/(u[0]*v[0])
    counts, at = {}, {}
    thresholds = (100, 200, 1000, 10000)
    current = (L, U)
    twelve = None
    for k, p in enumerate(ps, 1):
        before = current
        w = width(p, a)
        require(1 < w and (k == 1 or w < width(ps[k-2], a)), "Ordering")
        current = (before[0]/w, before[1]/w)
        require(1 < current[0] < current[1], "Tail enclosure")
        if k in (1, 5, 10, 12, 13, 15):
            at[str(k)] = ticks(current)
        if k == 12:
            twelve = current
        for d in thresholds:
            bound = (1+Q(1, d))**2
            if str(d) not in counts and current[1] <= bound:
                require(before[0] > bound, "Ambiguous budget")
                counts[str(d)] = dict(count=k, last=p, prior=ticks(before), new=ticks(current))
        if len(counts) == len(thresholds) and k >= 15:
            break
    require(len(counts) == len(thresholds), "Prime list too short")
    return dict(counts=counts, factor_excess=at), twelve


def cell(p, center):
    h = Q(1, 2*10**6)
    c = Q(center, 10**6)
    require(p*(abs(c)+h)**2 <= (p+1)**2, "Cell intersects the Hecke limit")
    # B=p^(5/2)+p^(-5/2)=(p^5+1)/(p^2 sqrt(p)).
    root = isqrt(p*SCALE*SCALE)
    lo, hi = [Q((p**5+1)*SCALE, p*p*u) for u in (root+1, root)]
    require(lo > c+h, "Denominator")
    return 1+2*h/(hi-c-h), 1+2*h/(lo-c-h)


def gain(r):
    return 10*r/(9+r)


def packets(twelve):
    records = []
    for part in ("t192_", "x192_"):
        for n, xs in enumerate(check(part+"public.json")["packets"]):
            cells = [cell(p, q) for p, q in zip(P, xs, strict=True)]
            require(cells[0][0] > max(hi for lo, hi in cells[1:]), "Another prime might win")
            lo, hi = twelve
            for a, b in cells:
                lo, hi = lo*a, hi*b
            records.append(dict(panel=part, packet=n, before=ticks((lo, hi)),
                                refine_two=ticks((lo/gain(cells[0][1]), hi/gain(cells[0][0]))),
                                ask_41=ticks((lo/gain(width(41, 2)), hi/gain(width(41, 2))))))
    return records


def proof():
    result = kernel((HERE/"PrimeBudget.lean").read_text(encoding="utf-8"))
    deps = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'PrimeBudget\.(\w+)' depends on axioms: \[(.*)\]", line)
        require(m and set(m[2].split(", ")) <= {"propext", "Quot.sound", "Classical.choice"}, "Dependencies")
        deps[m[1]] = m[2].split(", ")
    require(set(deps) == {"first", "cost", "midpoint", "digit"}, "Incomplete proof")
    return dict(status=result.status, dependencies=deps, sha256=result.certificate_sha256,
                lock_sha256=result.lock_sha256)


def run(write):
    src = pins("budget192.py", "PrimeBudget.lean", "verify188.py", "t192_public.json", "x192_public.json")
    ps = prime_list()
    summary = {}
    for a in (2, 3, 4):
        summary[str(a)], t = budget(a, ps)
        if a == 2:
            samples = packets(t)
    print("Counts", {k: [v["counts"][str(d)]["count"] for d in (100, 200, 1000, 10000)]
                     for k, v in summary.items()})
    print("At twelve", summary["2"]["factor_excess"]["12"])
    print("Worst case ranges", {k: [min(r[k][0] for r in samples), max(r[k][1] for r in samples)]
                               for k in ("before", "refine_two", "ask_41")})
    finish("prime_budget.json", src, write, series=summary, records=samples, scale=DIGITS,
           terms=N, zeta_scale=SCALE, proof=proof(),
           scope="Independent Hecke intervals at real s=a+1/2. Excess of worst multiplicative factor over 1.")


if __name__ == "__main__":
    run(options(__doc__).write)
