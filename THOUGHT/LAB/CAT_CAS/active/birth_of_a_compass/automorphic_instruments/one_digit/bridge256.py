"""Verify the identification split on exact multiplicative coefficients and grouped magnitude data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bridge256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import isqrt
from pathlib import Path
from random import Random

from atlas256 import split,norms,MAX,angle,encode,decode
from phase256 import recover,pairs
from curiosity251 import cheb
from thin256 import factor
from peel227 import lock,need,save,digest,encoded,mode


@cache
def powers(a,b):
    # Divide in the Gaussian integers. The four associates have
    # identical angular values at the requested order.
    factors = Counter()
    n = a*a+b*b
    for p in sorted(set(factor(n))):
        if p==2:
            candidate = [(1,1)]
        elif p%4==3:
            candidate = [(p,0)]
        else:
            x,y = directions()[p]
            candidate = [(x,y),(x,-y)]
        for x,y in candidate:
            d = x*x+y*y
            while (a*x+b*y)%d==0 and (b*x-a*y)%d==0:
                factors[x,y] += 1
                a,b = (a*x+b*y)//d,(b*x-a*y)//d
    need(a*a+b*b==1,"Gaussian division")
    return factors


@cache
def directions():
    return split()


def generate(seed,outer):
    rng = Random(seed)
    w = {(1,1):F(3,5)}
    for p in range(3,69,4):
        if len(factor(p))==1:
            w[p,0] = F(2,3)
    for p,(a,b) in directions().items():
        u,v = F(rng.randrange(-6,7),5),F(rng.randrange(-6,7),5)
        if p==5:
            u,v = F(7,5),F(3,5)
        shift = outer if p*5>MAX else F(0)
        w[a,b],w[a,-b] = u+shift,v+shift
    return w


def coefficients(w):
    def at(a,b):
        z = F(1)
        for pi,k in powers(a,b).items():
            z *= cheb(w[pi],k)
        return z
    C = dict.fromkeys(norms(),F(0))
    for a in range(2,69):
        for b in range(1,min(a-1,isqrt(MAX-a*a))+1):
            C[a*a+b*b] += angle((a,b),64)[1]*(at(a,b)-at(a,-b))
    return C


def solve(Y):
    # Only the recovered coefficients relative to the leading one enter.
    c,s = angle((2,1),64)
    S = Y[25]/(2*c)
    Q = (Y[125]-Y[25]**2/2-3+8*c*c)/(2*c*c-1)
    sq = 2*Q-S*S
    X = F(isqrt(sq.numerator),isqrt(sq.denominator))
    need(X>0 and X*X==sq,"Rational oriented anchor")
    result = {5:((S+X)/2,(S-X)/2)}
    diff = {}
    for p,z in directions().items():
        if p==5:
            continue
        d,t = angle(z,64)
        h = Y[p]
        D = h*s*X/t
        if 5*p<=MAX:
            T = (Y[5*p]-c*S*h)/d
            result[p] = ((T+D)/2,(T-D)/2)
        else:
            diff[p] = D
    return result,diff


def run():
    w = generate(256,F(0))
    C = coefficients(w)
    other = generate(256,F(2,25))
    need(coefficients(other)==C,"Invisible outer shifts")
    S = sorted(C)
    H = max(n for n in S if C[n])
    def grouped(s,r):
        gain = F(37 if s==4 else 43,17)
        return gain*sum(C[a]*C[b]/b**s for a,b in pairs(r,C,H))
    y,cost = recover(S,H,grouped,F)
    need(all(y.get(n,0)*C[5]==C[n] for n in S),"Recovered wave")
    y = {n:y.get(n,F(0)) for n in S}
    both,diff = solve(y)
    hidden = []
    for p,(a,b) in directions().items():
        u,v = w[a,b],w[a,-b]
        if p in both:
            need(both[p]==(u,v),"Pair inversion")
        else:
            need(diff[p]==u-v and other[a,b]-u==other[a,-b]-v==F(2,25),"Shift")
            hidden.append((u,v))
    message,k = encode(hidden)
    recovered = decode(message,list(diff.values()))
    error = max(abs(x-y) for u,v in zip(hidden,recovered,strict=True)
                for x,y in zip(u,v,strict=True))
    need(error<=F(3,100),"Additional information")
    return dict(seed=256,top=H,nonzero=sum(bool(v) for v in C.values()),
                grouped_operations=cost,anchor=list(map(str,both[5])),
                pairs=len(both)-1,differences=len(diff),shift="2/25",
                extra_bits=(k-1).bit_length(),final_error=str(error),
                signed=digest(encoded([str(y[n]) for n in S])))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("atlas256.py","phase256.py","thin256.py",
            "transfer252.py","curiosity251.py","atlas256.json","phase256.json")}
    src["bridge256.py"] = digest(Path(__file__).read_bytes())
    record = run()
    print(record)
    save("bridge256.json",encoded(dict(inputs=src,**record)),write)
