"""Bound all possible anonymous overlaps on a closed share interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import json

from design282 import Q, check, pin, save
from verify280 import panel,S
from verify281 import RAW

START, END = Q(1,100), Q(99,100)
TOL = 6*S//10000
PANELS = [(5,5),(5,7),(7,7)]
FILES = ["PLAN285.md","bound285.py","frozen284.json","access283.json","verify283.py",
         "verify280.py","verify281.py","design282.py","design283.py"]


def archive():
    check(pin("PLAN285.md")=="708480c79ad27e0d8a46953e348a1ff7a43675f80d318198cd6e3350280ccbfc","plan")
    check(pin("frozen284.json")=="f55360e1eb387eebd35fc2e1c36d8e672d862ae15a833d5a6ab193ca2b7fc2da","freeze")
    d = json.loads(Path("frozen284.json").read_bytes())
    check(all(pin(k)==v for k,v in d["inputs"].items()),"archive dependencies")
    bank = panel()
    def build(keys):
        result = []
        for i in range(76):
            boxes = [tuple(x*S for x in bank[i][1][tuple(k)]) for k in keys]
            check(all(x.denominator==1 for pair in boxes for x in pair),"integer endpoints")
            result.append([tuple(map(int,pair)) for pair in boxes])
        return result
    return build(d["addresses"]),build(RAW)


@lru_cache(maxsize=60000)
def matching(rows):
    # Maximum number of disjoint overlaps. A bit names a monitor slot.
    occupied = {}
    def place(i,seen):
        mask = rows[i]
        while mask:
            bit = mask & -mask
            mask -= bit
            if bit in seen:
                continue
            seen.add(bit)
            if bit not in occupied or place(occupied[bit],seen):
                occupied[bit] = i
                return True
        return False
    return sum(place(i,set()) for i in range(len(rows)))


def span(a,b,c):
    # The convex mixture of boxes a and b must touch c expanded by TOL.
    lo,hi = START,END
    for slope,rhs in ((b[0]-a[0],c[1]+TOL-a[0]),(a[1]-b[1],a[1]+TOL-c[0])):
        if slope>0:
            hi = min(hi,Q(rhs,slope))
        elif slope<0:
            lo = max(lo,Q(rhs,slope))
        elif rhs<0:
            return None
    return (lo,hi) if lo<=hi else None


def sweep(a,b):
    enter,leave = defaultdict(list),defaultdict(list)
    enter[START] = []
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        for j,c in enumerate(a):
            region = span(u,v,c)
            if region is not None:
                l,h = region
                enter[l].append((i,1<<j))
                leave[h].append((i,1<<j))
    rows = [0]*len(a)
    for w in sorted(enter.keys()|leave.keys()):
        for i,m in enter[w]:
            rows[i] |= m
        # Removing edges cannot increase any bound. Include both ends at ties.
        if w in enter:
            yield w,tuple(rows)
        for i,m in leave[w]:
            rows[i] ^= m
    check(not any(rows),"unfinished sweep")


@lru_cache(maxsize=None)
def capacities(g,m):
    n = len(g)
    nu = matching(g)
    nonempty = sum(bool(x) for x in g)
    # One monitor column may be replaced. A paired fault also replaces
    # its corresponding main row. Other edges remain untouched.
    both = 0
    for k in range(m):
        rest = tuple(x & ~(1<<k) for j,x in enumerate(g) if j!=k)
        both = max(both,min(n,matching(rest)+1+int(k<n)))
    return dict(raw=nu,monitor=min(n,nu+1),paired=both,
                row_monitor=min(n,nonempty+1),row_paired=min(n,nonempty+2),
                labelled=sum((x>>i)&1 for i,x in enumerate(g)))


def large_control(a,b):
    # A coarser certified upper bound. Union over each of ten share slabs
    # BEFORE counting reachable rows. Sorted protected interval endpoints
    # implement an exact range-overlap query.
    boxes = sorted((100*(l-TOL),100*(h+TOL)) for l,h in a)
    left = [l for l,h in boxes]
    peak = []
    for _,h in boxes:
        peak.append(max(peak[-1],h) if peak else h)
    best = 0
    for k in range(0,100,10):
        start,stop = max(k,1),min(99,k+10)
        total = 0
        for (l,h),(u,v) in zip(a,b,strict=True):
            lo = 100*l+(u-l)*(start if u>=l else stop)
            hi = 100*h+(v-h)*(stop if v>=h else start)
            j = bisect_right(left,hi)-1
            total += j>=0 and peak[j]>=lo
        best = max(total,best)
    return best


def run():
    bank,wide = archive()
    hist = defaultdict(Counter)
    losses = defaultdict(list)
    maxima = {}
    graphs = {m:set() for m in (5,7)}
    cases = 0
    for i,j in permutations(range(76),2):
        best = {}
        for w,full in sweep(bank[i],bank[j]):
            cases += 1
            for n,m in PANELS:
                g = tuple(r&((1<<m)-1) for r in full[:n])
                graphs[m].add(g)
                scores = capacities(g,m)
                for metric,v in scores.items():
                    for horizon in (("1pct","range") if w==START else ("range",)):
                        key = f"{n}x{m}_{horizon}_{metric}"
                        if key not in best or v>best[key][0]:
                            best[key] = (v,w,g,n)
        for key,(v,w,g,n) in best.items():
            hist[key][v] += 1
            if key not in maxima or v>maxima[key][0]:
                maxima[key] = (v,i,j,str(w),g)
            # Labelled is the raw diagonal count, plus at most one false match.
            if key.endswith("_raw"):
                continue
            if v+int(key.endswith("_labelled"))>=n-1:
                losses[key].append((i,j,str(w)))
        hist["46x46_slab_rows"][large_control(wide[i],wide[j])] += 1
    for key,h in sorted(hist.items()):
        check(sum(h.values())==5700,"panel")
        print(key,max(h),len(losses.get(key,[])),maxima.get(key,[])[:4])
    return dict(inputs={f:pin(f) for f in FILES},events=cases,hist=dict(hist),
                unresolved=dict(losses),peaks=maxima,graphs={m:sorted(v) for m,v in graphs.items()})


if __name__=="__main__":
    save("bound285.json",run())
