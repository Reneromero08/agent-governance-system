"""Allocate the correction precision using only the stored guides and a conditional local envelope.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh budget214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json
from math import isqrt

import numpy as np

from band214 import HERE, finish, options, path, pins, require
from shift212 import P
from sparse214 import S, normal, shifted_ratio

N = 4096
SCALE = 10**18
RHO = Q(5,10**8)
LIMIT = Q(1,4000000)
MENU = tuple(p for p in P if 31<=p<=157)
SRC = ("budget214.py","FOLD214.md","sparse214.py","shift212.py","queue214.py","sparse.json","queue.json")


def ceil(x):
    require(x>=0,"Negative charge")
    return Q(-((-x.numerator*SCALE)//x.denominator),SCALE)


def sqrt_up(x):
    require(x>0,"Degenerate norm")
    i = isqrt(x.numerator*SCALE**2//x.denominator)
    return Q(i+1,SCALE)


def eighth_down(x):
    return Q(isqrt(isqrt(isqrt(x*SCALE**8))),SCALE)


def bound(p):
    return 1+eighth_down(p)+Q(1,SCALE)


def charges():
    primes = [p for p in range(2,N+1) if all(p%q for q in range(2,isqrt(p)+1))]
    require(tuple(p for p in primes if 31<=p<=157)==MENU,"Missing cutoff")
    kept,omitted = {},{}
    for p in primes:
        x = sqrt_up(Q(1,p**5))
        c = bound(p)
        l = 1-c*x-x*x
        require(l>0,"Envelope crosses a pole")
        delta = Q(1,10**6) if p<=31 else Q(3,100)
        kept[p] = ceil(2*delta*x/l)
        omitted[p] = ceil(2*x*(c+2*x)/l)
    tail = ceil(Q(96,11)/(N*eighth_down(N**3)))
    table = {}
    for p in MENU:
        a = sum(v for q,v in kept.items() if q<=p)
        b = tail+sum(v for q,v in omitted.items() if q>p)
        require(0<a+b<1,"No useful bound")
        table[str(p)] = dict(kept=str(a),omitted=str(b),tail=str(tail),D=str((a+b)/(1-a-b)))
    return table


def norm2(pair):
    return sum(Q(x)**2 for x in pair)


def pair(z):
    return [float(z.real),float(z.imag)]


def candidate(raw,term,d):
    w = pair(complex(*raw)-complex(*term))
    gain = sqrt_up(norm2(term)/norm2(w))
    b = RHO+d*gain
    require(b<1,"No finite bound")
    return dict(term=term,w=w,gain=str(gain),b=str(b),relative=str(b/(1-b)),passes=b<(1-b)*LIMIT)


def budget(row,table):
    if row["abstained"]:
        return dict(packet=row["packet"],abstained=True)
    weights = row["fit"]["weights"]
    s = S[-1]
    r = row["r"]
    z = s-1j*row["omega"]
    a = np.exp(normal(s,r)-normal(z,r))
    for p,u in zip(P,weights):
        if p<=157:
            require(abs(Q(u))<=1+eighth_down(p),"Fitted coefficient outside envelope")
    results = {}
    for p in MENU:
        term = pair(a*shifted_ratio(weights[:P.index(p)+1],z))
        results[str(p)] = candidate(row["forecasts"]["raw"][-1],term,Q(table[str(p)]["D"]))
    for p,k in (("31","short"),("157","primary")):
        require(results[p]["term"]==row["terms"][k] and results[p]["w"]==row["forecasts"][k][-1],
                "Original endpoints changed")
    chosen = next((p for p in MENU if results[str(p)]["passes"]),None)
    return dict(packet=row["packet"],abstained=False,chosen=chosen,candidates=results)


def run(write):
    src = pins(*SRC)
    table = charges()
    def raw(k):
        return json.loads((HERE/path(k+".json")).read_bytes())
    rows = [budget(v,table) for v in raw("sparse")["rows"]]
    q = raw("queue")
    add = budget(q["addition"]["sparse"],table) if q["addition"] else None
    print("Conditional cutoffs",Counter(r["chosen"] for r in rows if not r["abstained"]),
          "supplement",add["chosen"] if add else None)
    finish("budget.json",src,write,rows=rows,supplement=add,charges=table,rho=str(RHO),epsilon=str(LIMIT),
           scope="Uses the frozen fit. The error budget needs two empirical premises. No wave reference in this step.")


if __name__=="__main__":
    run(options(__doc__).write)
