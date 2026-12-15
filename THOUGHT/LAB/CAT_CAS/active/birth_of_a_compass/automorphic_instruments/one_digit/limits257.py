"""Bracket the one-slice worst-case precision on each inner prime using actual pairs of Gaussian models.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh limits257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from collections import Counter
from functools import cache
from pathlib import Path
from math import isqrt
from flint import ctx,arb
from atlas256 import split,MAX,EPS
from bridge256 import powers
from transfer252 import angle
from curiosity251 import cheb
from frame257 import RHO,ball
from peel227 import need,digest,encoded,save,mode,lock

BASE = F(95,10**7)
DEN = 10**30
AMPLIFY = F(9,2)
# Extra 1/50 allocated to stopping error in the projected solve.
BUDGET = F(113,25)


def hi(x):
    return F(int((x*DEN).upper().ceil().unique_fmpz()),DEN)


@cache
def scale(r):
    return hi(ball(r)**3*ball(r).sqrt())


def price(z):
    b = 0
    while BASE*z>EPS*2**b:
        b += 1
    return b


def bound(z):
    # Error multipliers per unit of log uncertainty. Clipping S and X
    # cannot increase their error relative to the true clipped values.
    c,s = angle((2,1),64)
    d,t = angle(z,64)
    p = sum(v*v for v in z)
    S = scale(F(5))/(2*abs(c))
    X = F(5,2)*(2*scale(F(25))+8*abs(6*c*c-1)*S)/abs(2*c*c-1)
    H,G = scale(F(p,5)),scale(F(p))
    diff = 4*abs(s/t)*H+20*X
    total = (G+abs(c)*(4*H+20*abs(t/s)*S))/abs(d)
    factor = BUDGET*(diff+total)/2
    upper = price(factor)
    return dict(price=upper,amplification=str(factor),anchor=str(X),
                contrast=str(diff),total=str(total),worst=str(BASE*factor/2**upper))


@cache
def atoms():
    out = []
    for a in range(2,69):
        for b in range(1,min(a-1, isqrt(MAX-a*a))+1):
            n = a*a+b*b
            f = powers(a,b)
            g = powers(a,-b)
            live = {x*x+y*y for (x,y),k in f.items() if k%2}
            if len(live-{5})>1:
                continue
            out.append((n,angle((a,b),64)[1],f,g,live-{5}))
    return out


def two(z,left,right):
    # With all other prime parameters zero, odd powers at any other
    # Gaussian prime vanish. Enumerate every surviving angular term.
    p = sum(q*q for q in z)
    def model(choice):
        a,b,u,v = choice
        need(max(map(abs,choice))<=2 and a-b>=F(1,5),"Outside class")
        w = {(2,1):a,(2,-1):b,z:u,(z[0],-z[1]):v}
        def at(f):
            prod = F(1)
            for pi,k in f.items():
                prod *= cheb(w.get(pi,F(0)),k)
            return prod
        coeff = Counter()
        for n,h,f,g,live in atoms():
            if not live or p in live:
                coeff[n] += h*(at(f)-at(g))
        return {n:r/coeff[5] for n,r in coeff.items() if n>5 and r}
    first,second = model(left),model(right)
    need(max(abs(x-y) for x,y in zip(left[2:],right[2:]))>2*EPS,"Separation")
    def mass(c):
        return sum(abs(v)*scale(F(5,n)) for n,v in c.items())
    m = max(mass(first),mass(second))
    gap = mass({n:first.get(n,0)-second.get(n,0) for n in first.keys()|second.keys()})
    need(0<gap and m<=RHO,"Missing signal or impossible mass")
    cap = gap/(2*(1-m))
    j = 0
    while cap<=BASE/2**j:
        j += 1
    need(j==0 or cap<=BASE/2**(j-1),"No common transcript")
    return dict(left=list(map(str,left)),right=list(map(str,right)),
                mass=str(m),gap=str(gap),common=str(cap),price=j)


def lower(z):
    e = F(30001,10**6)
    a = F(1,2)
    same = two(z,(a,-a,e,e),(a,-a,-e,-e))
    flip = two(z,(F(2),F(-2),e,-e),(F(2),F(-2),-e,e))
    # Hold (u-v)/X fixed as X changes. S and u+v stay zero.
    x,y = F(1,10),F(1031,10000)
    r = F(1939,100)
    tilt = two(z,(x,-x,r*x,-r*x),(y,-y,r*y,-r*y))
    return dict(common=same,swap=flip,anchor=tilt)


def run():
    ctx.prec,ctx.threads = 192,1
    base = {}
    for p,z in split().items():
        if p==5 or 5*p>MAX:
            continue
        up = bound(z)
        tests = lower(z)
        win = max(tests,key=lambda k:tests[k]["price"])
        lo = tests[win]["price"]
        need(lo<=up["price"],"Impossible interval")
        base[p] = dict(upper=up["price"],lower=lo,gap=up["price"]-lo,
                       obstruction=win,worlds=tests,bound=up)
    need(len(base)==73,"Completeness")
    return dict(rows=base,gaps=Counter(r["gap"] for r in base.values()),
                upper=max(r["upper"] for r in base.values()),
                lower=max(r["lower"] for r in base.values()))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("frame257.json","frame257.py","atlas256.py",
           "bridge256.py","transfer252.py","curiosity251.py")}
    src["limits257.py"] = digest(Path(__file__).read_bytes())
    data = run()
    print(data["gaps"],data["lower"],data["upper"])
    print([(p,x["lower"],x["upper"],x["obstruction"]) for p,x in data["rows"].items()
           if x["gap"]>3 or x["upper"]>=data["upper"]-1 or p<=97])
    save("limits257.json",encoded(dict(inputs=src,**data)),write)
