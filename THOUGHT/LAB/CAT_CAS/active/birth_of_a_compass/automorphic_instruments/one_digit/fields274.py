"""Signed responses at two heights. Finite radius-23 angular series only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from collections import defaultdict
from fractions import Fraction
import json
from flint import arb, acb, ctx
from field273 import angular, MODES, base, down, up
from peel227 import encoded, lock, mode, need, save

SCALE = 10**32
HEIGHTS = (7, 8)


def geometry(a, b):
    # T_q - T_conj(q). Every spatial branch is included. In a radial
    # term h*K*, the height cancels the 1/|q| factor on the high branch
    # and leaves h/N(q) for each of the lower translates.
    n = a*a+b*b
    u,v = base()
    rows = defaultdict(list)
    for i,(j,k) in enumerate(MODES):
        m = j*j+k*k
        high, low = arb(0), arb(0)
        for sign in (1,-1):
            t = sign*b
            high += sign*angular(j,k,a*u-t*v,t*u+a*v)
            low += sign*sum(angular(j,k,(a*(u+r)+t*v)/n,(a*v-t*(u+r))/n)
                            for r in range(n))
        rows[Fraction(n*m)].append((i,high))
        rows[Fraction(m,n)].append((i,low/n))
    return rows


def field(row, tables):
    r = arb(row["r"])
    scale = (arb.pi()*r/2).exp()
    c = [arb(w) for w in row["coefficients"]]
    need(len(c) == len(MODES) and 0 < r < 51, "radius and order")
    kernels = {}
    def radial(j):
        if j not in kernels:
            x = 2*arb.pi()*(arb(j.numerator)/j.denominator).sqrt()
            if x > 240:
                # Bound cos(rt) by one and cosh(u) by 1+u^2/2 in the integral.
                cap = scale*(-x).exp()*(arb.pi()/(2*x)).sqrt()
                kernels[j] = arb(0,cap.upper())
            else:
                kernels[j] = scale*acb(x).bessel_k(acb(0,r)).real
        return kernels[j]
    def op(h, table):
        z = h*sum(radial(m*h*h)*sum(c[i]*v for i,v in terms)
                  for m, terms in table.items())
        bounds = [down(z*SCALE), up(z*SCALE)]
        need(bounds[1]-bounds[0] <= 2, "kernel precision")
        return bounds
    return [[op(h,t) for t in tables] for h in HEIGHTS]


def run():
    ctx.prec = 288
    ctx.threads = 1
    rows = [r for f in ("first272","trials271") for r in json.loads(lock(f+".json"))["rows"]]
    need([r["id"] for r in rows] == list(range(76)), "archive order")
    for row, trial in zip(rows[:4], json.loads(lock("trial270.json"))["rows"], strict=True):
        subset = [v for v,(a,b) in zip(row["coefficients"], MODES, strict=True)
                  if a*a+b*b <= 18**2]
        need(row["seed"] == trial["seed"] and subset == trial["coefficients"], "anchor fit")
        row["r"] = trial["r"]
    tables = [geometry(2,1), geometry(3,2)]
    outputs = []
    for i,row in enumerate(rows):
        outputs.append(field(row,tables))
        if i in (0,11,37,75):
            print(i+1, "of 76 bounded", flush=True)
    return dict(scale=SCALE, heights=HEIGHTS, samples=80, rows=outputs)


if __name__ == "__main__":
    create = mode()
    save("fields274.json", encoded(run()), create)
