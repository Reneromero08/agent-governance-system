"""Test fixed orientation bits without choosing a common row.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh median234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

from fractions import Fraction as Q
import json
from collections import Counter
from flint import arb,ctx
from blind234 import balances,differences,sign
from peel227 import HERE,digest,encoded,mode,need,save

# Retrospective one-bit comparisons on the frozen observations.
SRC = ("bound234.json","panel234.json","blind234.json","grade234.json",
       "blind234.py","peel227.py","median234.py")


def statistics(x):
    b = balances(x)
    return dict(median=Q(b[-1],2),extremes=Q(b[0],2),mean=Q(sum(x),len(x)))


def predict(x,y,t):
    a,b = statistics(x),statistics(y)
    def bit(x):
        return 1 if x>=0 else -1
    # Alice spends exactly one bit, even on ties. Only Bob abstains.
    return {k:[bit(a[k])*sign(s*v) if abs(v)>t else 0 for s in (1,-1)] for k,v in b.items()}


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest((HERE/k).read_bytes()) for k in SRC}
    d,p,b,g = [json.loads((HERE/k).read_bytes()) for k in SRC[:4]]
    archive = [dict(alice=balances(v["x"])[-1],bob=balances(v["y"])[-1],price=v["t"],
                    result=predict(v["x"],v["y"],v["t"])) for v in b["old"]]
    print(archive)
    summary = {}
    for r,key in enumerate(("low","high")):
        u,v = d["designs"][key]["readers"]
        t = (u["ceiling"]+v["ceiling"])*10**6
        for j,s in enumerate(("clean","stress")):
            counts = {k:Counter() for k in ("fresh","picard","mirror")}
            for i,(a,z) in enumerate(p["panels"]):
                x,y = differences(u,a,2*r)[j],differences(v,z,2*r)[j]
                pair = predict(x,y,t)
                table = counts["fresh" if i<84 else "picard" if i<148 else "mirror"]
                for method,ans in pair.items():
                    need(ans in ([1,-1],[0,0]),"Unsafe one-bit rule")
                    table[method] += int(ans==[1,-1])
                # Does the actual true statistic, with the reference
                # interval uncertainty, force Bob to answer under any errors?
                refs = g["references"][i]
                lo,hi = [statistics(y) for y in zip(*refs,strict=True)]
                for k in lo:
                    if max(lo[k],-hi[k])>t+v["ceiling"]*10**6:
                        need(pair[k]==[1,-1],"Missed guarantee")
                        table[k+"_forced"] += 1
            summary[key+"_"+s] = counts
            print(key,s,counts)
    save("median234.json",encoded(dict(inputs=src,twice_unit=2*10**12,
          archive=archive,counts=summary)),write)


if __name__=="__main__":
    run(mode())
