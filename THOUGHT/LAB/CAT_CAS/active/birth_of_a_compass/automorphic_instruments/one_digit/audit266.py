"""Verify every correction by exact arithmetic and cover the nonlinear remainder.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import ceil
import numpy as np
from judge265 import Frame,integer
from wall264 import guards,GRID as D,SAFE
from odd266 import antipodes
from repair266 import SRC as BASE
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock

SRC = BASE+tuple("""
repair266.json odd266.py audit266.py fan262.py jet263.py sites262.py
gain263.py coherent262.py offer262.py
""".split())
H = 4386*D**2//10000


def setup(t):
    A = np.c_[integer(Frame()),np.full(10240,D,dtype=np.int64)]
    need(digest(A.tobytes())==t["rows"] and A.shape==(10240,140),"Rows")
    q = t["objective"]
    need(len(q)==140 and all(type(j)==int for j in q) and
         q[-1]==0 and sum(map(abs,q))<=100*D,"Objective")
    return A,np.array(q,dtype=np.int64)


def response(A,c,q):
    need(len(q)==140 and all(type(j)==int for j in q) and
         max(map(abs,q[:-1]))<=D and abs(q[-1])<=143*D,"Box")
    v = np.asarray(q,dtype=np.int64)
    return A@v,int(c@v)-H


def verify(A,c,rows,step):
    z,surplus = response(A,c,step["q"])
    need(surplus>0 and np.max(abs(z))>SAFE,"Direction")
    # Scale each positive signed violation by the best exact
    # slack per unit of objective loss among the safe vectors.
    # Only extrema need to be tested. No trust in LP contacts.
    low = None
    use = {}
    for j in np.flatnonzero(abs(z)>SAFE).tolist():
        sign = 1 if z[j]>0 else -1
        delta = abs(int(z[j]))-SAFE
        best = num = 0
        den = 1
        for i,(y,debit) in rows.items():
            n = SAFE-sign*int(y[j])
            if n*den>num*debit:
                best,num,den = i,n,debit
        need(num>0,"No correction")
        ratio = F(surplus*num,den*delta)
        if low is None or ratio<low[0]:
            low = (ratio,j,best)
        use[int(j)] = best
    budget,j,best = low
    need(abs(budget*D-step["budget"])<=1,"Proposal mismatch")
    return dict(credit=str(budget),scaled=budget.numerator*D//budget.denominator,
                lower=ceil(budget),binding=j,witness=best,used=len(set(use.values())),
                exposed=len(use),policy=digest(encoded(use)))


def arm(A,c,curve,points):
    rows = {}
    out = []
    count = 0
    for step in curve:
        while count<step["used"]:
            q = points[count]["point"]
            if q is not None:
                y,slack = response(A,c,q)
                need(np.max(abs(y))<=SAFE and slack<0,"Unsafe correction")
                rows[count] = (y,-slack)
            count += 1
        out.append(verify(A,c,rows,step))
    need(count==len(points),"Proposals")
    requests = points[2:]+curve[2:]
    return dict(progress=out,accepted=len(rows),attempted=count,
                rounds=sum(len(r["log"]) for r in requests),
                issues=sum(len(r["issues"]) for r in requests))


def run():
    t = load("repair266.json")
    check(t["inputs"])
    A,c = setup(t)
    fee = antipodes(t["angle"],t["objective"],F(H,D**2))
    arms = {name:arm(A,c,[t["start"]]+p["curve"],p["points"])
            for name,p in t["paths"].items()}
    f,r = [arms[name]["progress"][-1] for name in ("feedback","uniform")]
    summary = dict(credit=f["scaled"],control=r["scaled"],beats=F(f["credit"])>F(r["credit"]),
                   lower=f["lower"],nine=f["lower"]>=9)
    need(digest(A.tobytes())==t["rows"],"Restoration")
    print("Uniform nonlinear bound",fee,"Additive proof",summary,flush=True)
    return dict(summary=summary,arms=arms,guards=guards(),nonlinear=fee)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("audit266.json",encoded(dict(inputs=src,**run())),write)
