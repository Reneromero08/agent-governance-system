"""Audit coupled noise, challenge the anchor and price finer log precision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh precision252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
import json
from math import ceil,lcm
from pathlib import Path

from grade252 import LIMIT,score
from peel227 import digest,encoded,lock,mode,need,save
from transfer252 import D,NOISE,TARGETS,U,discover,line,moments,read,root,width

# Retrospective reserve, rounded up from the largest recorded clean
# endpoint error (.011334). No justification for another archive.
BUDGET = F(18,1000)
SOURCE = ("dense251.txt","transfer252.py","sealed252.json","grades252.json",
          "grade252.py","quiet251.py","curiosity251.py")


def combine(weights,vectors):
    m = lcm(*(a.denominator for a in weights))
    k = [int(x*m) for x in weights]
    z = [sum(b*w for b,w in zip(k,v,strict=True)) for v in zip(*vectors,strict=True)]
    return F(sum(map(abs,z)),m*D),[1 if x>=0 else -1 for x in z]


def plus(pair,y):
    return [(pair+y)/2,(pair-y)/2]


class Reader:
    def __init__(self,p,x):
        (a,b),(q,d) = moments()
        f,g = line(p/5),line(p)
        self.rows = a,q,f,g
        self.z = S,Q,H,G = (read(a,x,b),read(q,x,d),read(f,x),read(g,x))
        self.h,self.k,self.l = h,k,l = discover(p,64)
        self.R = H/h
        self.T = (G-l*S*self.R)/k
        self.rad = 2*Q-S*S
        self.X = X = root(self.rad)[0]
        self.center = plus(self.T,X*self.R)
        self.errors = [width(w)/NOISE for w in self.rows]
        self.gap_slope,self.anchor = combine((-S,F(1)),(a,q))
        self.slopes = []
        self.signs = []
        for sign in (1,-1):
            weights = ((-l*self.R/k-sign*self.R*S/X)/2,
                       sign*self.R/(2*X),(-l*S/k+sign*X)/(2*h),1/(2*k))
            amount,signs = combine(weights,self.rows)
            self.slopes.append(amount)
            self.signs.append(signs)

    def radius(self,noise):
        # Put the exact joint first variation together before taking
        # absolute values. Bound the remainder without independence.
        es,_,ef,_ = [t*noise for t in self.errors]
        slope = self.gap_slope*noise
        low = self.rad-2*slope-es*es
        if low<=0:
            return None
        dx = max(self.X-root(low)[0], root(self.rad+2*slope)[1]-self.X)
        # Error of replacing the actual root change by (dq-S ds)/X.
        rem = (self.rad-self.X**2+es**2+dx**2)/(2*self.X)+F(1,U)
        r = (abs(self.l/self.k)*es*ef/abs(self.h)+abs(self.R)*rem+
             dx*ef/abs(self.h)+F(1,U))/2
        return [noise*g+r for g in self.slopes]

    def cost(self):
        for b in range(12):
            radius = self.radius(F(NOISE,2**b))
            if radius is not None and max(radius)<=BUDGET:
                return b
        raise ValueError("Precision exhausted")

    def bound(self,b=0):
        v = self.radius(F(NOISE,2**b))
        if v is None:
            return None
        return [[(x-r)*U//1,ceil((x+r)*U)] for x,r in zip(self.center,v,strict=True)]

    def test(self,signs,noise):
        delta = [noise*read(row,signs) for row in self.rows]
        S,Q,H,G = [x+y for x,y in zip(self.z,delta,strict=True)]
        if 2*Q<=S*S:
            return None
        R = H/self.h
        T = (G-self.l*S*R)/self.k
        return [round(U*t) for t in plus(T,R*root(2*Q-S*S)[0])]


def audit(reader,ref,b):
    box = reader.bound()
    worst = score(box,ref,True)
    repair = score(reader.bound(b),ref,True)
    out = dict(shared=worst,repair=repair,bits=reader.cost(),x=round(reader.X*U))
    if worst["state"]=="pass":
        return out
    attacks = {}
    for tag,v in zip(("anchor","first","second"),[reader.anchor]+reader.signs,strict=True):
        for sign in (1,-1):
            z = reader.test(v,sign*NOISE)
            if z and box:
                need(all(a<=u<=h for u,(a,h) in zip(z,box,strict=True)),"Invalid bound")
            attacks[tag+str(sign)] = dict(pair=z,**score(z,ref))
    out["attacks"] = attacks
    return out


def run(write):
    tape = [list(map(int,r.split())) for r in lock("dense251.txt").splitlines()]
    sealed = json.loads(lock("sealed252.json"))["rows"]
    grades = json.loads(lock("grades252.json"))["rows"]
    rows = []
    for x,f,g in zip(tape,sealed,grades,strict=True):
        readers = {str(p):Reader(p,x) for p in TARGETS}
        b = max(v.cost() for v in readers.values())
        results = {}
        for p,v in readers.items():
            need([round(z*U) for z in v.center]==f["terms"][p]["primary"]["pair"],"Replay")
            results[p] = audit(v,g[p]["reference"],b)
        rows.append(dict(bits=b,results=results))
    counts = {}
    for p in ("13","17","29"):
        v = [r["results"][p] for r in rows]
        def fails(x,prefix):
            return any(a["state"]=="miss" for k,a in x.get("attacks",{}).items()
                       if k.startswith(prefix))
        counts[p] = dict(shared=Counter(s["shared"]["state"] for s in v),
                         failures=[j for j,s in enumerate(v) if fails(s,"")],
                         anchor=[j for j,s in enumerate(v) if fails(s,"anchor")],
                         repair=Counter(s["repair"]["state"] for s in v),
                         worst=max(s["repair"]["worst"] for s in v))
        print(p,counts[p])
    costs = [r["bits"] for r in rows]
    print("bits",Counter(costs),sum(costs),"packet-bits")
    data = {k:digest(lock(k)) for k in SOURCE}
    data["precision252.py"] = digest(Path(__file__).read_bytes())
    save("precision252.json",encoded(dict(inputs=data,summary=counts,bits=costs,rows=rows)),write)


if __name__=="__main__":
    run(mode())
