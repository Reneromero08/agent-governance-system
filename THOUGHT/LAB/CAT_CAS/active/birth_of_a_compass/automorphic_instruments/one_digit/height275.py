"""Test for height dependence across the entire two-input grammar.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from collections import Counter
from itertools import combinations
from grade275 import (read, add, interval, gap, ETA, E, ctx, need, mode, save, encoded)


def run():
    ctx.prec,ctx.threads = 192,1
    data = read("taps")
    names,raw = data["taps"],data["single"]
    worlds = raw+[add(x,y) for x,y in combinations(raw,2)]
    # Require both ports nonzero for all 2926 worlds under the design charge.
    safe = []
    forbidden = 0
    for i,j in combinations(range(80),2):
        margin = min(abs(abs(s[i])-abs(s[j])) for s in worlds)
        if margin>2*(ETA+2):
            safe.append((i,j))
        else:
            need(margin<2*(ETA-2),"undecided zero crossing")
            forbidden += 1
    def classify(i,j):
        h,a,b,k = names[i]
        g,c,d,l = names[j]
        if a!=c:
            return "different_norm"
        if (k<0)!=(l<0):
            return "different_branch"
        if h==g:
            return "same_height"
        if (b,k)==(d,l):
            return "same_site"
        return "different_site"
    counts = Counter(classify(i,j) for i,j in safe)
    rows = []
    for edge in read("extend")["edges"]:
        a,b = edge["pair"]
        k = edge["single"]
        mixed = add(raw[a],raw[b])
        single = raw[k]
        res = Counter()
        highest = [-10**30,None,None]
        inner = [-10**30,None,None]
        for i,j in safe:
            code = classify(i,j)
            if gap(*[interval(s[i],s[j],ETA+2) for s in (mixed,single)])>0:
                res[code] += 1
            if code=="same_height":
                x,y = [interval(s[i],s[j],2) for s in (mixed,single)]
                bound = max(x[1]-y[0],y[1]-x[0])
                if bound>highest[0]:
                    highest = [bound,i,j]
                # The smaller input box lies inside every permissible true
                # box. Move each endpoint in by two log ticks and use
                # continuity of the contrast on the box to certify overlap.
                lo,hi = [interval(s[i],s[j],ETA-2) for s in (mixed,single)]
                upper_gap = gap(lo,hi)+4
                if upper_gap>inner[0]:
                    inner = [upper_gap,i,j]
        rows.append(dict(sum=[a,b],single=k,witnesses=dict(res),upper_same=highest,
                         nominal_overlap=highest[0]<2*E,
                         max_inward_gap=inner,all_same_overlap=inner[0]<0))
        print(a,b,k,dict(res),highest)
    print(dict(counts))
    need(len(rows)==12,"weak edges")
    b = next(r for r in rows if r["sum"]==[1,3] and r["single"]==3)
    need(b["all_same_overlap"] and counts["same_height"]==682,"height obstruction")
    return dict(settings=dict(counts),forbidden=forbidden,weak=rows)


if __name__=="__main__":
    create = mode()
    save("height275.json",encoded(run()),create)
