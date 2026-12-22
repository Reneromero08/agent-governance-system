"""Independent direct spatial sums at both ends. No transform calculation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from math import gcd
from secrets import SystemRandom

def visible(q):
    return [j for j in range(1,q//2+1) if gcd(q,j)==1]

def key():
    if "--check" in sys.argv:
        cases=get("secret")
    else:
        rng=SystemRandom()
        cases=[]
        for q in range(5,36,2):
            a=visible(q)
            rng.shuffle(a)
            cases.append([q,a])
        rng.shuffle(cases)
    need(sorted(x for x,r in cases)==list(range(5,36,2)) and
         all(sorted(r)==visible(x) for x,r in cases),"cohort")
    record("secret",cases)
    return cases

def sensors(q,labels,y):
    a=pi*y/q
    ratio=2*(-a*421).exp()
    tail=211*(-a*211**2).exp()/(1-ratio)
    need(ratio<1 and tail*mesh<arb("0.01"),"series remainder")
    def scalar(j):
        x=sum(s*n*(-a*n*n).exp() for s,r in [(1,j),(-1,q-j)] for n in range(r,211,q))
        z=x*mesh
        u=int(z.mid().floor().unique_fmpz())
        need(abs(z-u)+tail*mesh<2,"scalar")
        return u
    return [scalar(j) for j in labels]

def paired(q,r,ys):
    return [[sensors(q,r,y) for y in ys],[sensors(q,r,1/y) for y in ys]]

if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="panels":
        record(stage,[paired(q,r,grid(len(r))) for q,r in key()])
    elif stage=="spatial":
        offers=[]
        answers=[]
        for (q,r),row in zip(get("secret"),get("law"),strict=True):
            x,y=paired(q,r,new())
            offers.append([x,[[v[i] for i in row["ask"]] for v in y]])
            answers.append(y)
        record("spatial",offers)
        record("back",answers)
    elif stage=="tips":
        record("tips",[[sensors(q,r,arb(y)) for y in [8,9]] for q,r in get("secret")])
    else:
        raise ValueError(stage)
