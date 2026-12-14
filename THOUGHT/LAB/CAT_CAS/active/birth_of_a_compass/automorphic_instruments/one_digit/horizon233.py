"""Bound sign thresholds with and without a promised gap and audit all angular coefficients.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh horizon233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from flint import arb,ctx,acb
from instrument233 import budget
from height231 import above,below,slope,U
from certify233 import model,primes,R
from peel227 import HERE,lock,need,digest,mode,encoded,save

SRC = ("certify233.py","certify233.json","height231.py","instrument233.py",
       "instrument233.json","peel227.py")
S = 10**9


def coefficients():
    # Direct complex balls, independent of the real rational transformation,
    # log series, sine/cosine polynomials and integer angle recurrence.
    matrix,_,_ = model()
    table = [acb(a,b) for a,c in primes(12) for b in (c,-c)]
    worst = 0
    for m,cols in matrix.items():
        for p,(a,b) in zip(table,cols,strict=True):
            z = (-acb(6,arb(1)/20)*abs(p).log()-acb(0,4*m*p.arg())).exp()
            w = z/(1+z*z)
            price = max(abs(w.real*R-a).upper(),abs((w*w).real*R/2-b).upper())
            worst = max(worst,above(price))
    need(worst<2*U,"Coefficient mismatch")
    return dict(cells=len(table)*len(matrix),price=worst)


def compare(d):
    # Compare two worlds with the same gain and all other weights fixed.
    # Promise: compare opposite gaps. Honest: compare given gap to zero.
    rho = abs(acb(*d["prime"]))
    r = rho**-6
    delta = d["height"]*rho.log()/1000
    linear = r*(1+r*r)/(1-r*r)**2
    def price(k,honest):
        gap = arb(k)/S
        q = linear*gap
        need(q<1,"Range")
        if honest:
            v = r*gap/(2*(1-r*r))
            change = (q*abs(delta.sin())+v*v/(1-v))/2
        else:
            change = q*abs(delta.sin())/(1-q*q)
        return above(change.exp()-1)
    def boundary(honest):
        lo,hi = 0,4*S+1
        while lo+1<hi:
            mid = (lo+hi)//2
            if price(mid,honest)<U//100000:
                lo = mid
            else:
                hi = mid
        error = d["bounds"]["radius"]*(1+honest)
        need(0<lo*U<error*S and price(lo,honest)<U//100000,"Collision")
        return dict(gap=lo,cost=price(lo,honest),upper=error)
    return dict(prime=d["prime"],height=d["height"],promise=boundary(False),
                honest=boundary(True))


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {n:digest(lock(n)) for n in SRC}
    src["horizon233.py"] = digest((HERE/"horizon233.py").read_bytes())
    inst = json.loads(lock("instrument233.json"))
    pilot = budget(50,(2,1),[(1,3237*10**12)])
    need(pilot["radius"]<562*U//1000,"Pilot radius")
    m = below(slope(arb(1)/8,(arb(2).log()/40).cos()))
    need(m>U//10,"Parity range")
    vals = coefficients()
    rows = [compare(d) for d in inst["bob"]]
    print(vals,"ramified derivative",m/U,flush=True)
    for r in rows:
        print(r["height"],r["prime"],[(r[k]["gap"]/S,r[k]["upper"]/U)
              for k in ("promise","honest")])
    save("horizon233.json",encoded(dict(inputs=src,unit=U,scale=S,coefficients=vals,
                                      pilot=pilot,slope=m,rows=rows)),write)


if __name__=="__main__":
    run(mode())
