"""Bound joint output changes and exhibit actual errors on one input cube.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil,lcm

from grade252 import LIMIT,score
from peel227 import need
from observer254 import Instrument,point
from transfer252 import TARGETS
from transfer252 import D,NOISE,U,angle,read,root

ARM = ("anchor","first","second","mixed")


def attack_basis(r):
    return [r.anchor,*r.signs,[1 if z>=0 else -1 for z in r.rows[-1]]]


def absolute(vector):
    return sum(map(abs,vector))


def secant(r,depth):
    # Independent enclosure using k=2/(X'+X0), as in audit252.
    n = F(NOISE,2**depth)
    a,b,f,g = r.rows
    S,Q,H,G = r.z
    c,s = angle((2,1),64)
    d,t = angle(TARGETS[r.p],64)
    h = t/s
    need((h,d,-c*h)==(r.h,r.k,r.l),"Angular fit")
    X = r.X
    es,ef = (n*absolute(v)/D for v in (a,f))
    dz = n*sum(abs(S.denominator*y-S.numerator*x)
               for x,y in zip(a,b,strict=True))/(D*S.denominator)
    lo,hi = root(r.rad-2*dz-es**2)[0],root(r.rad+2*dz)[1]
    need(lo>0,"Singular reference cube")
    ks = (2/(hi+X),2/(lo+X))
    rem = abs(c/d)*es*ef+max(hi-X,X-lo)*ef/abs(h)
    rem += abs(H/h)*(ks[1]*max(r.rad-X*X,es**2)/2+F(1,U))
    boxes = []
    for sign,base in zip((1,-1),r.center,strict=True):
        def l1(k):
            q = sign*k*H/h
            v = (c*H/d-S*q,q,c*S/d+sign*X/h,1/d)
            m = lcm(*(w.denominator for w in v))
            aa,bb,ff,gg = [int(w*m) for w in v]
            return F(sum(abs(aa*x+bb*y+ff*z+gg*u)
                         for x,y,z,u in zip(a,b,f,g,strict=True)),m*D)
        radius = (n*max(map(l1,ks))+rem+F(1,U))/2
        boxes.append([(base-radius)*U//1,ceil((base+radius)*U)])
    return boxes


def cost_grade(r,vectors,depth,ref):
    # Two different outward bounds. Keep both, intersect componentwise.
    sq = r.bound(depth)
    sc = secant(r,depth)
    outer = [[max(x,u),min(y,v)] for (x,y),(u,v) in zip(sq,sc,strict=True)]
    near = score(outer,ref,True)
    attacks = []
    for key,v in zip(ARM,vectors,strict=True):
        for sign in (-1,1):
            y = r.test(v,sign*F(NOISE,2**depth))
            need(all(lo<=t<=hi for (lo,hi),t in zip(outer,y,strict=True)),"Escaped bound")
            z = score(y,ref)
            attacks.append(dict(direction=key,sign=sign,pair=y,lower=z["best"],upper=z["worst"]))
    witness = max(attacks,key=lambda a:a["lower"])
    status = "miss" if witness["lower"]>LIMIT else near["state"]
    need(status!="miss" or witness["lower"]>LIMIT,"Miss requires a witness")
    return dict(state=status,square=score(sq,ref,True)["worst"],
                secant=score(sc,ref,True)["worst"],upper=near["worst"],witness=witness,
                failed=sorted({a["direction"] for a in attacks if a["lower"]>LIMIT}))


def certify(tape,ref,r):
    vectors = attack_basis(r)
    tiers = []
    for depth in range(12):
        v = cost_grade(r,vectors,depth,ref)
        tiers.append(v)
        if v["state"]=="pass":
            break
    lower = max([b+1 for b,v in enumerate(tiers) if v["state"]=="miss"]+[0])
    upper = len(tiers)-1 if tiers[-1]["state"]=="pass" else None
    # Re-render every lower witness at the original samples, then
    # re-center and pass through the point estimator, separate from r.test.
    for b,v in enumerate(tiers):
        w = v["witness"]
        z = vectors[ARM.index(w["direction"])]
        delta = w["sign"]*F(NOISE,2**b)
        y = [a+delta*t for a,t in zip(tape,z,strict=True)]
        need(point([a-y[0] for a in y],r.p,r.method)==w["pair"],"Attack tape mismatch")
    return dict(lower=lower,upper=upper,tiers=tiers)


def lookup(cost,depth):
    if depth is None:
        return "abstain"
    if cost["upper"] is not None and depth>=cost["upper"]:
        return "pass"
    if depth<cost["lower"]:
        return "miss"
    return "open"
