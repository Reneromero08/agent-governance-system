"""Transport odd intervals to paired Euler traces and complete gas enclosures.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error transport.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, Hecke transport and infinite gas
OFF-FRAME: theory using supplied Hecke operators on a previously occupied window
"""
import hashlib
import json
from pathlib import Path
import sys
from flint import arb, acb, ctx

from certify import check

PRIMES = (2+1j,3+2j,4+1j)
A = PRIMES[0]
SCALE = 10**18


def down(x):
    return int((x*SCALE).lower().floor().unique_fmpz())


def box(x):
    return [down(x),-down(-x)]


def rectangle(z):
    return [box(z.real),box(z.imag)]


def odd():
    raw = Path("odd.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() ==
          "c8f1e9b69db3b3835f6398c36c3ea2a672685e40a45218e62c962d592ef8dab3", "odd drift")
    data = json.loads(raw)
    q = data["scale"]
    table = {(a,b):arb(lo).union(arb(hi))/q for a,b,lo,hi in data["rows"]}

    def W(z):
        x,y = int(z.real),int(z.imag)
        check(z == complex(x,y) and 0 < x*x+y*y <= 484, "outside radius")
        if x*y == 0 or abs(x) == abs(y):
            return arb(0)
        i,j = sorted((abs(x),abs(y)),reverse=True)
        return table[i,j] * (1 if x*y*(abs(x)-abs(y)) > 0 else -1)
    return W


def partner(W):
    def hecke(p,m):
        u = m*p.conjugate()
        x,y = int(u.real),int(u.imag)
        # p has norm 5. All Gaussian operations here are small exact integers.
        return W(m*p) + (W(complex(x//5,y//5)) if x%5 == y%5 == 0 else 0)

    def C(m):
        return (hecke(A,m)-hecke(A.conjugate(),m))/2
    return C


def local(W,C):
    sq = (1+C(A*A)-C(5))/2
    cube = W(A**3)-3*C(A)**2+2
    check(C(1) == 1 and sq > 0 and sq.overlaps(cube), "bad anchor")
    # Drop every lower divisor term. This is deliberately not the Hecke action.
    def wrong(m):
        return (W(A*m)-W(A.conjugate()*m))/2
    broken = (1+wrong(A*A)-wrong(5))/2
    check(not broken.overlaps(cube), "divisor control")
    d = sq.sqrt()
    gap = [W(p)*d for p in PRIMES]
    rows = []
    for p,g in zip(PRIMES,gap,strict=True):
        mean = C(p)
        direct = W(p*p)/(2*W(p)) if not W(p).contains(0) else None
        check(direct is None or mean.overlaps(direct), "square contradiction")
        check(not g.contains(0), "unresolved split")
        rows.append(dict(mean=box(mean), square=box(direct) if direct is not None else None,
                         gap=box(g), plus=box(mean+g), minus=box(mean-g)))
    products = [[box(i*j) for j in gap] for i in gap]
    return d, dict(squared=box(sq),cube=box(cube),broken=box(broken),rows=rows,products=products)


def tail():
    # One representative x+iy with x>0,y>=0. Shell max(x,y)=h has 2h-1 points.
    # |c_m| <= sqrt(2)*|m|^2. Sum the first shells then integrate from 40.
    s = sum(arb(x*x+y*y)**-4 for x in range(1,41) for y in range(41)
            if x*x+y*y > 96)
    return arb(2).sqrt()*(s+arb(1)/(3*40**6))


def phase(z,n):
    u = acb(int(z.real),-int(z.imag))
    norm = arb(int(z.real*z.real+z.imag*z.imag))
    return (u/norm.sqrt())**n * (-acb(10,1)*norm.log()/2).exp()


def gas(W,C,d,n):
    plus,minus = acb(0),acb(0)
    count = 0
    for x in range(1,10):
        for y in range(10):
            if x*x+y*y > 96:
                continue
            z = complex(x,y)
            angle = phase(z,n)
            mean,delta = C(z),d*W(z)
            plus += (mean+delta)*angle
            minus += (mean-delta)*angle
            count += 1
    charge = tail()
    err = acb(arb(0,charge.upper()),arb(0,charge.upper()))
    plus,minus = plus+err,minus+err
    if n == 0:
        check(plus.overlaps(minus), "radial symmetry")
    else:
        check(not plus.overlaps(minus), "angular separation")
    check(abs(plus)>0, "zero gas")
    ratios = []
    for p in PRIMES:
        x,y = phase(p,n),phase(p.conjugate(),n)
        g,h = C(p)+d*W(p),C(p)-d*W(p)
        def den(x,y):
            return (1-g*x+x*x)*(1-h*y+y*y)
        # Evaluate R-1 by subtraction BEFORE interval substitution.
        change = (h-g)*(x-y)*(1-x*y)/den(y,x)
        check((change+1).overlaps(den(x,y)/den(y,x)), "quotient")
        if n == 0:
            check(change.contains(0), "radial swap")
        else:
            check(abs(change)>0, "angular swap")
        ratios.append(dict(relative=box(abs(change)),
                           absolute=box(abs(plus)*abs(change)),
                           disjoint=not plus.overlaps(plus*(1+change))))
    return dict(terms=count, tail=-down(-charge), plus=rectangle(plus), minus=rectangle(minus),
                distance=box(abs(plus-minus)),swaps=ratios)


def run():
    ctx.prec,ctx.threads = 256,1
    W = odd()
    C = partner(W)
    d,local_data = local(W,C)
    return dict(scale=SCALE,local=local_data,
                radial=gas(W,C,d,0),angular=gas(W,C,d,4))


if __name__ == "__main__":
    result = run()
    if sys.argv[1:] == ["--check"]:
        check(result == json.loads(Path("transport.json").read_bytes()), "transport drift")
        print("local and infinite enclosures reproduced")
    else:
        check(len(sys.argv) == 1, "usage [--check]")
        print(json.dumps(result,indent=1))
