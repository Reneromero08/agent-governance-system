"""Correct the two ill-conditioned sum coefficients on a common 0.90 grid.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh residual257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import prod,isqrt
from pathlib import Path
from bisect import bisect_left,bisect_right
from flint import arb,ctx
import frame257
from frame257 import (SITES,TICKS,ball,upper,RHO,norms,MAX,factor,powers,
                      angle,need,save,digest,encoded,mode,lock)
from atlas256 import split
from frontier255 import support
from limits257 import scale,BASE,EPS,BUDGET,price
from grade254 import load

STEP = F(9,10)
HARD = (733,853)


def envelope():
    # Every Gaussian factor of multiplicity k has |U_k(w/2)|<=k+1.
    # At m=2^j*5 the pair above 5 occurs once and cancels the anchor.
    anchor = abs(angle((2,1),64)[1])/5
    terms = dict.fromkeys(norms()[1:],F(0))
    for a in range(2,69):
        for b in range(1,min(a-1,isqrt(MAX-a*a))+1):
            n = a*a+b*b
            if n==5 or all(q%4!=1 for q in factor(n)):
                continue
            v = prod(e+1 for e in powers(a,b).values())
            need(v==prod(e+1 for e in powers(a,-b).values()),"Conjugate divisor count")
            terms[n] += 2*v*abs(angle((a,b),64)[1])/anchor
    # A single factor of norm five and any number of conjugation-
    # fixed primes retain exactly the same normalized difference.
    for n in terms:
        if n%5==0 and all(q%4!=1 for q in factor(n//5)):
            fac = Counter(factor(n//5))
            need(all(k%2==0 or q==2 for q,k in fac.items()),"Inert power")
            terms[n] = F(prod(1+(k if q==2 else k//2) for q,k in fac.items()))
    terms[25] = 8*abs(angle((2,1),64)[0])
    return {F(n,5):F(upper(ball(v)*(arb(5)/n)**3*(arb(5)/n).sqrt()),TICKS)
            for n,v in terms.items()}


def inverse():
    # Exact masses of the positive majorant, not rounded partial
    # masses subtracted from a separate bound on the infinite sum.
    B = envelope()
    mass = sum(B.values())
    need(mass<RHO,"Stability failed")
    rr = support()
    w = dict.fromkeys(rr,F(0))
    w[F(1)] = F(1)
    for r in rr:
        for t,b in B.items():
            if r*t>rr[-1]:
                break
            w[r*t] += w[r]*b
    tail = 1/(1-mass)-sum(w.values())
    need(tail>=0,"Negative tail")
    return w,tail,mass


def kernel(u):
    if u.contains(0):
        return arb(1)
    return ((SITES*u/2).sin()/(SITES*(u/2).sin()))**2


def sharpen(p,weights,tail):
    # Functional 2 cos(t log p/2) on the weighted even grid.
    # Evaluate its centered L1 noise amplification rather than using 2.
    S = norms()[1:]
    grid = [ball(STEP)*(arb(n)/5).log()/2 for n in S]
    mid = [float(t) for t in grid]
    a = grid[S.index(5*p)]
    K = kernel(a)
    eps = arb(1)/100
    pi = arb.pi()
    noise = abs(2-2*K)/SITES
    for j in range(1,SITES):
        noise += (2*abs((j*a).cos()-K))*(2*(SITES-j))/(SITES**2)
    far = (pi/(SITES*eps))**2
    need(grid[0]>0 and grid[-1]<pi and 2*pi-2*a>4*eps,"Arc separation")
    for x,y in zip(grid,grid[1:]):
        need(x<y,"Grid order")
    maxcol = abs(2+2*kernel(2*a)).sqrt()*arb(107)/100
    adj = ball(tail)*maxcol
    tail_cap = upper(adj)
    groups = []
    for r,weight in weights.items():
        if not weight:
            continue
        shift = ball(STEP)*ball(r).log()/2
        # The only possible near-zero phases are f + shift - a
        # and f + shift + a - 2*pi. Certify even the excluded edges.
        need(shift>=0 and shift<=grid[-1]+arb("1e-23"),"Support")
        sq = arb(0)
        near = 0
        for j,c in enumerate((a-shift,2*pi-a-shift)):
            lo = bisect_left(mid,float(c)-.01001)
            hi = bisect_right(mid,float(c)+.01001)
            need(grid[0]-c>-2*pi+eps and grid[-1]-c<2*pi-eps,
                 "Another winding")
            need((lo==0 or grid[lo-1]<c-eps) and (hi==len(S) or grid[hi]>c+eps),
                 "Missed neighbor")
            for i in range(lo,hi):
                if r==1 and j==0 and S[i]==5*p:
                    continue
                need(abs(grid[i]-c)<2*eps,"Overlapping arcs")
                near += 1
                sq += kernel(grid[i]-c)**2
        # Treat the residual norm as the sum of the sparse vector
        # on both disjoint arcs, plus two everywhere-small tails.
        val = sq.sqrt()+2*arb(len(S)).sqrt()*far
        adj += ball(weight)*val
        groups.append([str(r),near,upper(val)])
    # Mean removal on the nonlinear remainder. The unknown gain
    # vanishes before any use of the vector of responses.
    adj += 2*K*(arb(107)/100)/(1-ball(RHO))
    err = F(upper(noise),TICKS)+F(upper(adj),TICKS)*BUDGET
    return dict(rows=digest(encoded(groups)),near=sum(x[1] for x in groups),
                tail=tail_cap,noise=upper(noise),leak=upper(adj),error=str(err))


def run():
    ctx.prec,ctx.threads = 128,1
    old = load("limits257.json")
    before = frame257.H
    try:
        frame257.H = STEP
        gram = frame257.fejer()
    finally:
        frame257.H = before
    weights,tail,mass = inverse()
    prices = {int(p):r["upper"] for p,r in old["rows"].items()}
    checks = {}
    for p in HARD:
        v = sharpen(p,weights,tail)
        error = F(v["error"])
        initial = F(old["rows"][str(p)]["bound"]["amplification"])
        d = abs(angle(split()[p],64)[0])
        corrected = initial+(error-BUDGET)*scale(F(p))/(2*d)
        v.update(new=str(corrected),depth=price(corrected),
                 worst27=str(corrected*BASE/2**27))
        prices[p] = min(v["depth"],prices[p])
        checks[p] = v
    return dict(frame=gram,scale=TICKS,mass=str(mass),tail=str(tail),
                correction=checks,prices=prices,worst=max(prices.values()),
                lower=old["lower"])


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("frame257.py","frame257.json","atlas256.py",
        "bridge256.py","limits257.py","limits257.json","frontier255.py","transfer252.py")}
    src["residual257.py"] = digest(Path(__file__).read_bytes())
    report = run()
    print(report["frame"],report["lower"],report["worst"])
    for p,w in report["correction"].items():
        print(p,w["depth"],w["noise"]/TICKS,w["leak"]/TICKS,float(F(w["worst27"])))
    save("residual257.json",encoded(dict(inputs=src,**report)),write)
