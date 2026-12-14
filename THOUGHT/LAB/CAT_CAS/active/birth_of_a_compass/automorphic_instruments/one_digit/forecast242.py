"""Freeze integer Gram warnings with no access to the gas or reference weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from itertools import combinations
import numpy as np
from bound235 import load,pins
from peel227 import need,save,mode,encoded,digest

PLAN = "SPATIAL_PLAN242.md"
SOURCE = (PLAN,"forecast242.py","sample242.json","sample242.py","bound235.py","peel227.py")
SIZES = {"new":45760,"mixed":425700}
BUDGETS = (1000,100)


def triples(g):
    need(g in SIZES,"Panel")
    if g=="new":
        return combinations(range(66),3)
    return (t for t in combinations(range(152),3) if t[0]<86<=t[-1])


def indices(g):
    t = np.array(list(triples(g)),dtype=np.int16)
    need(t.shape==(SIZES[g],3),"Enumeration")
    return t


def views(g):
    packet = load("sample242.json")
    rows = packet["rows"][-33:] if g=="new" else packet["rows"]
    yield "spectral",np.repeat([int(r["seed"].replace(".","")) for r in rows],2)
    for h,d in enumerate(packet["heights"]):
        for kind in ("amp","unit","one"):
            vectors = np.array([r["values"][kind][h] for r in rows],dtype=np.int64)
            # Physical lift pairs have opposite odd signals. No sign labels
            # enter the score function. Reverse both rows together freely.
            yield kind+str(d),np.stack([vectors,-vectors],axis=1).reshape(2*len(rows),-1)


def distance(v):
    # Use absolute spectral distance in billionths. Squaring would overflow
    # int64 and is monotone for all rankings and threshold comparisons.
    if v.ndim==1:
        yield "",abs(v[:,None]-v)
        return
    need(v.shape[1]<=4 and np.max(abs(v))<10**8,"Integer range")
    gram = v@v.T
    d = np.diag(gram)
    offset = d[:,None]+d
    yield "+",offset-2*gram
    yield "|",offset-2*abs(gram)


def score(d,t):
    i,j,k = t.T
    a,b,c = d[i,j],d[i,k],d[j,k]
    return np.maximum(np.minimum(a,b),np.minimum(np.maximum(a,b),c))


def checksum(a):
    return digest(a.astype("<i8",copy=False).tobytes())


def issue(values):
    n = len(values)
    need(values.min()>=0,"Negative score")
    reports = {}
    for b in BUDGETS:
        k = (n+b-1)//b
        threshold = int(np.partition(values,k-1)[k-1])
        hit = np.flatnonzero(values<=threshold)
        reports[str(b)] = dict(limit=k,cut=threshold,warn=len(hit),ids=checksum(hit))
    return dict(digest=checksum(values),budget=reports)


def panel(g):
    t = indices(g)
    for label,v in views(g):
        for suffix,d in distance(v):
            yield label+suffix,score(d,t)


def run(write):
    out = {}
    for g in SIZES:
        out[g] = {key:issue(x) for key,x in panel(g)}
        need(len(out[g])==31,"Controls")
        print(g,"tied warnings at 0.1 percent",
              [(k,r["budget"]["1000"]["warn"]) for k,r in out[g].items()])
    save("forecast242.json",encoded(dict(inputs=pins(*SOURCE),panels=out)),write)


if __name__=="__main__":
    run(mode())
