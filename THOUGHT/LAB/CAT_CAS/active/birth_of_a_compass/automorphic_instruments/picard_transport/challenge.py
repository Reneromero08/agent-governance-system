"""Evaluate the opposite-angle measurement with separate infinite tails.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, Hecke transport and infinite gas
OFF-FRAME: theory using supplied Hecke operators on a previously occupied window
"""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from flint import arb, acb, ctx

from transport import odd, partner, local, check, PRIMES, SCALE, rectangle, down, box


def strip(m,p):
    n = int((p*p.conjugate()).real)
    power = 0
    while True:
        u = m*p.conjugate()
        x,y = int(u.real),int(u.imag)
        if x%n or y%n:
            return m,power
        m = complex(x//n,y//n)
        power += 1


def H(x,i):
    last,now = arb(0),arb(1)
    for _ in range(i):
        last,now = now,x*now-last
    return now


def changed(m,p,W,C,d):
    h,i = strip(m,p)
    h,j = strip(h,p.conjugate())
    if i == j:
        return arb(0)
    g,t = C(p)+d*W(p),C(p)-d*W(p)
    B,R = H(g,i)*H(t,j),H(t,i)*H(g,j)
    # Independent check of the original odd difference from the product.
    check((C(h)*(B-R)+d*W(h)*(B+R)).overlaps(2*d*W(m)), "product contradiction")
    return 2*C(h)*(R-B)


def challenge():
    ctx.prec,ctx.threads = 256,1
    check(hashlib.sha256(Path("transport.json").read_bytes()).hexdigest() ==
          "081096dd9aa6d723618bb61db0678344e2db60e04b961d7d7dd8f64513f70ab4",
          "single channel drift")
    W = odd()
    C = partner(W)
    d,_ = local(W,C)
    true = acb(0)
    shifts = [acb(0) for _ in PRIMES]
    counts = [0]*3
    terms = 0
    for a in range(2,23):
        for b in range(1,a):
            n = a*a+b*b
            if n > 484:
                continue
            m = complex(a,b)
            sine = arb(4*a*b*(a*a-b*b))/(n*n)
            x = sine*(-acb(10,1)*arb(n).log()/2).exp()
            true += 2*d*W(m)*x
            terms += 1
            for k,p in enumerate(PRIMES):
                delta = changed(m,p,W,C,d)
                if not delta.is_zero():
                    counts[k] += 1
                shifts[k] += delta*x
    check(terms == 171, "coverage")
    tail = arb(2).sqrt()*(sum(arb(x*x+y*y)**-4 for x in range(1,81) for y in range(81)
                             if x*x+y*y>484)+arb(1)/(3*80**6))
    err = acb(arb(0,tail.upper()),arb(0,tail.upper()))
    worlds = [true+err]+[true+z+err for z in shifts]
    tests = []
    for i,j in combinations(range(4),2):
        diff = worlds[i]-worlds[j]
        tests.append(dict(pair=[i,j],distance=box(abs(diff)),apart=not diff.contains(0)))
    return dict(scale=SCALE, terms=terms, changed=counts, tail=-down(-tail),
                enclosures=list(map(rectangle,worlds)), tests=tests)


if __name__ == "__main__":
    result = challenge()
    if sys.argv[1:] == ["--check"]:
        check(result == json.loads(Path("challenge.json").read_bytes()), "angle drift")
        print("angle test reproduced")
    else:
        check(len(sys.argv) == 1, "usage [--check]")
        print(json.dumps(result, indent=1))
