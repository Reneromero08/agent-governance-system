"""Independent midpoint and curvature tests plus arithmetic cross-checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""

import hashlib
from math import comb, isqrt
from pathlib import Path
import json
import sys


def need(test,message):
    if not test:
        raise ValueError(message)


def load(p,digest):
    raw = Path(p).read_bytes()
    need(hashlib.sha256(raw).hexdigest()==digest,p)
    return json.loads(raw)


def overlap(x,y):
    return all(a<=d and c<=b for (a,b),(c,d) in zip(x,y,strict=True))


def arithmetic(pair):
    even = load("even.json","5e136ef061810906f796893e191482452b111bd5b0a498d7dbc4dfd509cd7993")
    odd = load("../picard_mellin/wave.json","d4d47dd9cf7e43db01a4be9048853bac33246dc65da5189cd3d75141387aac1a")
    gas = load("../picard_transport/transport.json","081096dd9aa6d723618bb61db0678344e2db60e04b961d7d7dd8f64513f70ab4")
    need(odd["scale"]==even["scale"] and pair["scale"]==gas["scale"],"units")
    table = {(a,b):(l,r) for a,b,l,r in odd["modes"]}
    def W(x,y):
        if x*y==0 or abs(x)==abs(y):
            return (0,0)
        l,r = table[tuple(sorted((abs(x),abs(y)),reverse=True))]
        return (l,r) if x*y*(abs(x)-abs(y))>0 else (-r,-l)
    def test(x,y,l,r,lower):
        a,b = W(2*x-y,2*y+x)
        c,d = W(2*x+y,2*y-x)
        if lower and (2*x+y)%5==0:
            m,n = W((2*x+y)//5,(2*y-x)//5)
            a,b = a+m,b+n
        if lower and (2*x-y)%5==0:
            m,n = W((2*x-y)//5,(2*y+x)//5)
            c,d = c+m,d+n
        return a-d<=2*r and b-c>=2*l
    modes = [z for z in even["rows"] if 5*(z[0]**2+z[1]**2)<=484]
    ok = sum(test(*z,True) for z in modes)
    sham = sum(test(*z,False) for z in modes)
    hits = [[overlap(pair[k],gas["angular"][j]) for j in ("plus","minus")]
            for k in ("plus","minus")]
    return dict(eligible=len(modes),overlap=ok,without_lower=sham,angular=hits)


def evaluate(b,x,den):
    # Direct integer binomial sums at one rational location.
    n = len(b)-1
    weights = [comb(n,k)*x**k*(den-x)**(n-k) for k in range(n+1)]
    return [sum(w*z[j] for w,z in zip(weights,b,strict=True)) for j in (0,1)]


def deriv(b):
    n = len(b)-1
    return [(n*(u-r),n*(v-l)) for (l,r),(u,v) in zip(b,b[1:])]


def tubes(b,e,h,parts):
    # Taylor at the midpoint with the convex-hull bound on P''.
    den = 2*parts
    db = deriv(b)
    second = max(abs(x) for v in deriv(db) for x in v)
    power = den**(len(b)-1)
    for k in range(1,den,2):
        a,c = evaluate(b,k,den)
        l,r = evaluate(db,k,den)
        d = max(abs(l),abs(r))
        loss = d+power*e+((power*second)//(2*den**2))
        slope = h+((second+den-1)//den)
        yield ((a-loss)//power,-((-c-loss)//power),
               l*den//power-slope,-((-r*den)//power)+slope)


def independent(data):
    e,h = data["value_error"],data["slope_error"]
    N = 256
    def sign(l,r):
        return int(l>0)-int(r<0)
    def mag(z):
        return max(z[0],-z[1],0)
    lower = []
    outcomes = {}
    for name,a,b in (("plus",1,1),("minus",1,-1),("odd",0,1),("even",1,0)):
        tape = []
        for panel in data["rows"]:
            combo = [(a*l+min(b*x,b*y),a*r+max(b*x,b*y))
                     for (l,r),(x,y) in zip(panel["even"],panel["odd"],strict=True)]
            tape.extend(tubes(combo,e,h,N))
        if name=="even":
            lower = [isqrt(mag(x)**2+mag(y)**2) for x,y in zip(tape,odd,strict=True)]
        if name=="odd":
            odd = tape
        fixed = [(i,sign(l,r)) for i,(l,r,u,v) in enumerate(tape) if sign(l,r)]
        need(fixed and fixed[-1][0]==len(tape)-1,"right endpoint")
        if name=="odd":
            fixed.insert(0,(-1,-1))  # exact zero with positive derivative
        else:
            need(fixed[0][0]==0,"left endpoint")
        intervals = []
        for (i,s),(j,t) in zip(fixed,fixed[1:]):
            if s==t:
                need(j==i+1 or all(sign(u,v)==sign(*tape[i+1][2:])!=0
                                   for l,r,u,v in tape[i+1:j]),"unresolved same sign")
                continue
            need(j>i+1 and all(sign(u,v)==t for l,r,u,v in tape[i+1:j]),"slope")
            intervals.append([i+1,j])
        outcomes[name] = intervals
    return dict(divisor=N,lower=min(lower),roots=outcomes)


def run():
    data = load("pair.json","b27905a30f373a0b06228e5fe176c51a6df79344d1cfff57586b83e6f636dd25")
    record = load("segment.json","8eec1d6b542813dfde48a32ef4a661576b7f1ced1d24c34ec76f839e47707945")
    check = independent(data)
    need(record["complete"] and check["lower"]>0,"primary or secondary inconclusive")
    for k,boxes in check["roots"].items():
        need(overlap(boxes,[(r["lo"],r["hi"]) for r in record["roots"][k]]),"root check")
    return dict(arithmetic=arithmetic(data),independent=check)


if __name__=="__main__":
    result = run()
    if sys.argv[1:]==["--check"]:
        need(result==json.loads(Path("audit.json").read_bytes()),"audit drift")
        print("Midpoint verification and comparison reproduced")
    else:
        need(len(sys.argv)==1,"usage [--check]")
        print(json.dumps(result,separators=(",",":")))
