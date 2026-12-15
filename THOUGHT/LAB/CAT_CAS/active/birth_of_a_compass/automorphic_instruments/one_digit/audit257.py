"""Cross-check all opposing worlds by direct multiplication and integer square roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import cache
from math import comb,isqrt
from pathlib import Path

from atlas256 import split,MAX,EPS
from bridge256 import powers
from limits257 import BASE
from frame257 import angle,DELTA,RHO,TICKS
from grade254 import load
from peel227 import save,mode,lock,need,digest,encoded

SOURCE = ("limits257.json","residual257.json","outer257.json","frame257.json",
          "joint257.json","bridge256.py","atlas256.py","limits257.py","frame257.py",
          "instrument257.py","joint257.py","outer257.py","residual257.py")


@cache
def damp(n):
    # Independent upper rounding at 45 decimal places.
    k = 10**45
    x = isqrt(k*k*5**7//n**7)
    if x*x*n**7<k*k*5**7:
        x += 1
    need((x-1)**2*n**7<k*k*5**7<=x*x*n**7,"Damping")
    return F(x,k)


@cache
def poly(x,k):
    return sum((-1)**j*comb(k-j,j)*x**(k-2*j) for j in range(1+k//2))


def factors():
    # No support test. Include both conjugates at every norm.
    out = []
    for a in range(2,69):
        for b in range(1,min(a-1,isqrt(MAX-a*a))+1):
            n = a*a+b*b
            f,g = powers(a,b),powers(a,-b)
            flip = {(x,y if x==y else -y):k for (x,y),k in f.items()}
            need(flip==g,"Conjugate factorization")
            s = angle((a,b),64)[1]
            out += [(n,s,tuple(f.items())),(n,-s,tuple(g.items()))]
    return out


def audit(z,row,atoms,half):
    @cache
    def coeff(values):
        a,b,u,v = values
        need(a-b>=F(1,5) and max(map(abs,values))<=2,"Domain")
        w = {(2,1):a,(2,-1):b,z:u,(z[0],-z[1]):v}
        raw = defaultdict(F)
        for n,s,pool in atoms:
            r = 1
            for pi,e in pool:
                r *= poly(w.get(pi,0),e)
                if not r:
                    break
            if r:
                raw[n] += r*s
        return {n:x/raw[5] for n,x in raw.items() if n>5 and x}
    def mass(d):
        return sum(damp(n)*abs(x) for n,x in d.items())
    x,y = (tuple(map(F,row[t])) for t in ("left","right"))
    if half:
        x,y = [(*t[:2],t[2]/2,t[3]/2) for t in (x,y)]
        need(abs((x[2]-x[3])-(y[2]-y[3]))>2*EPS,"Difference")
    else:
        need(max(abs(x[k]-y[k]) for k in (2,3))>2*EPS,"Ordered weights")
    c,d = coeff(x),coeff(y)
    m = max(mass(c),mass(d))
    gap = mass({n:c.get(n,0)-d.get(n,0) for n in c.keys()|d.keys()})
    need(0<m<=F(row["mass"])<=RHO and 0<gap<=F(row["gap"])/(1+half),"Mass")
    cap = gap/(2*(1-m))
    need(cap<=F(row["common"])/(1+half),"Common transcript bound")
    depth = row["price"]+half
    need(base(depth)<cap and (depth==0 or cap<=base(depth-1)),f"Lower depth {z} {depth}")
    return depth,cap


def base(b):
    return BASE/2**b


def run():
    atoms = factors()
    proof = load("residual257.json")
    original = load("limits257.json")
    outer = load("outer257.json")
    need(proof["frame"]["step"]=="9/10" and F(proof["mass"])<RHO and
         F(proof["frame"]["upper"],TICKS)<DELTA,"Frame")
    high = {}
    low = {}
    counts = Counter()
    for p,z in split().items():
        if p==5:
            continue
        i = str(p)
        if 5*p<=MAX:
            v = original["rows"][i]
            lo = max(audit(z,r,atoms,False) for r in v["worlds"].values())
            counts["pairs"] += len(v["worlds"])
            k = proof["prices"][i]
            factor = F(proof["correction"][i]["new"] if i in proof["correction"]
                       else v["bound"]["amplification"])
            if p==733:
                need(lo[1]<=F(112,10**15),"Lean bound")
        else:
            v = outer["rows"][i]
            lo = audit(z,v["doubled"],atoms,True)
            counts["contrast"] += 1
            k = v["upper"]
            factor = F(v["multiplier"])
            if p==3701:
                need(lo[1]<=F(864,10**17),"Lean bound")
        need(lo[0]==v["lower"]<=k and base(k)*factor<=EPS<base(k-1)*factor,"Price")
        high[p],low[p] = k,lo[0]
    for branch,b in ((True,27),(False,31)):
        ps = [p for p in high if (5*p<=MAX)==branch]
        need(max(high[p] for p in ps)==max(low[p] for p in ps)==b,"No meeting point")
    need(len(high)==306 and max(high[p]-low[p] for p in high)<=3,"Directions")
    return dict(counts=dict(counts),atoms=len(atoms),pairs=73,contrasts=233,
                bracket=dict(Counter(high[p]-low[p] for p in high)))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    src["audit257.py"] = digest(Path(__file__).read_bytes())
    out = run()
    print(out)
    save("audit257.json",encoded(dict(inputs=src,**out)),write)
