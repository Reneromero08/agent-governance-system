"""Bound critical-axis zeros on whole unit intervals from the same finite tape.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error count.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from math import comb, factorial
from pathlib import Path
import json
import sys
from flint import arb, ctx

from mellin import (STEP, Q, WAVE, harmonic, weights, floor, box, quadrature_error,
                    require, restrict)

N = 24


def coefficients(samples,left):
    # Taylor polynomial about left, written on x=t-left in [0,1].
    c = [arb(0) for _ in range(N+1)]
    for u,v in samples:
        y = left*u
        sn,cs = y.sin(),y.cos()
        cycle = (sn,cs,-sn,-cs)
        factor = v
        for j in range(N+1):
            c[j] += factor*cycle[j%4]
            factor *= u/(j+1)
    return [sum(c[k]*comb(j,k)/comb(N,k) for k in range(j+1)) for j in range(N+1)]


def prove(samples,left,e,ep):
    b = coefficients(samples,left)
    row = dict(left=left,bernstein=[box(z) for z in b],zeros=None)
    def result(method,margin,count,alpha=None):
        row.update(method=method,margin=floor(margin),zeros=count,twice_alpha=alpha)
        return row
    if left==0:
        # b_0=0 exactly, 1-(1-x)^N >= x. Error also vanishes at x=0.
        require(b[0].is_zero(),"origin")
        m = min(z.lower() for z in b[1:])-ep
        if m>0:
            return result("origin",m,1)
        return row
    if abs(b[0])<=e or abs(b[-1])<=e:
        return row
    if not (b[0]>e or b[0]<-e) or not (b[-1]>e or b[-1]<-e):
        return row
    sign = 1 if b[0]>e else -1
    b = [sign*z for z in b]
    m = min(z.lower() for z in b)-e
    if m>0:
        return result("constant",m,0)
    if not b[-1]<-e:
        return row
    # x(1-x)P' + (Nx-alpha)P has Bernstein coefficients (k-alpha)b_k.
    for k in range(N):
        alpha = arb(2*k+1)/2
        m = min(((alpha-j)*z).lower() for j,z in enumerate(b))-N*e-ep/4
        if m>0:
            return result("oriented",m,1,2*k+1)
    return row


def count():
    ctx.prec,ctx.threads = 512,1
    restrict({WAVE})
    r,_,groups = weights()
    F = harmonic(r,groups)
    samples = []
    for j in range(1,3*STEP+1):
        u = arb(j)/STEP
        samples.append((u,2*F(u)/STEP))
    mass = sum(abs(v)*u**(N+1) for u,v in samples)
    e = quadrature_error()+mass/factorial(N+1)
    ep = quadrature_error()+mass/factorial(N)
    rows = [prove(samples,j,e,ep) for j in range(12)]
    return dict(scale=Q,degree=N,value_error=-floor(-e),slope_error=-floor(-ep),
                lower_count=sum(row["zeros"] or 0 for row in rows),
                unresolved=[row["left"] for row in rows if row["zeros"] is None],
                rows=rows)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    old = json.loads(Path("count.json").read_bytes()) if sys.argv[1:] else None
    data = count()
    if sys.argv[1:]:
        require(data==old,"critical count drift")
        print("Continuous certificates reproduced")
    else:
        print(json.dumps(data,separators=(",",":")))
