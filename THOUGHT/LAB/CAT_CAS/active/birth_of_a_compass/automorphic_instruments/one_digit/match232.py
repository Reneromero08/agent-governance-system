"""Test whether exact distance preservation and cross-frame retrieval imply ordered transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh match232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from math import isqrt
from peel227 import HERE,digest,encoded,save,mode,need

# All distances in integer ticks on the saved logs. Remove a free
# additive offset from each transcript before comparing orientations.
TICKS = 10**14


def centered(v):
    n = len(v)
    total = sum(v)
    return [n*x-total for x in v]


def squared(x,y):
    return sum((a-b)**2 for a,b in zip(x,y,strict=True))


def matches(inputs):
    gallery = list(map(centered,inputs))
    n = len(gallery[0])
    flipped = [v[::-1] for v in gallery]
    # Check exact distance preservation and both directions of retrieval.
    cost = [[squared(v,u) for u in gallery] for v in flipped]
    need(all(cost[i][j]==cost[j][i] and squared(x,y)==squared(flipped[i],flipped[j])
             for i,x in enumerate(gallery) for j,y in enumerate(gallery)),"Distance identity")
    winners = []
    margins = []
    for i,row in enumerate(cost):
        (best,j),(second,_) = sorted((v,k) for k,v in enumerate(row))[:2]
        need(best<second,"Tied nearest neighbor")
        winners.append(j)
        # Round the root mean square gap down to a multiple of 1e-9.
        # Every numerator had n times the centered difference.
        low = isqrt(second*10**18//(n**3*TICKS**2))
        high = isqrt(best*10**18//(n**3*TICKS**2))+1
        margins.append(low-high)
    return dict(winners=winners,margins=margins,minimum=min(margins),
                correct=sum(i==j for i,j in enumerate(winners)),
                cyclic=sum((i+1)%len(gallery)==j for i,j in enumerate(winners)))


def run(write):
    src = {k:digest((HERE/k).read_bytes()) for k in
           ("match232.py","grade232.json","panel232.json","peel227.py")}
    panel,grade = [json.loads((HERE/(k+"232.json")).read_bytes()) for k in ("panel","grade")]
    need(panel["ticks"]==TICKS and grade["unit"]==10**12,"Resolution")
    gaps = {name:min(max(a[0]-b[1],b[0]-a[1],0) for d,a,b in refs)
            for name,refs in grade["refs"].items()}
    need(min(gaps.values())>6*10**10,"Target overlap")
    out = {}
    for key,idx in panel["index"].items():
        fresh = [[r[i] for i in idx] for r in panel["fresh"]]
        wave = [[r[i] for i in idx] for views in panel["pairs"] for r in views]
        direct = max(abs(u-v) for a,b in zip(wave[::2],wave[1::2],strict=True)
                     for u,v in zip(a,reversed(b),strict=True))
        block = dict(fresh=matches(fresh),single=matches(wave[::2]),both=matches(wave),
                     reflected_log_ticks=direct)
        for name,k in (("fresh",48),("single",6),("both",12)):
            x = block[name]
            need(x["winners"]==[i^int(name=="both") for i in range(k)],"Unexpected retrieval")
            need(x["minimum"]>42000,"Retrieval stability")
        out[key] = block
        print(key,[(k,block[k]["correct"],block[k]["minimum"]) for k in ("fresh","single","both")])
    save("match232.json",encoded(dict(inputs=src,margin_unit=10**9,gap_unit=10**12,
                                     gaps=gaps,results=out)),write)


if __name__=="__main__":
    run(mode())
