"""Keep the same latent coefficient in the main and protected paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shared285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from collections import Counter, defaultdict
from itertools import permutations
from bound285 import archive, capacities, span, PANELS, Q, TOL, START, END, pin, check, save


def events(a,b):
    entries = defaultdict(list)
    exits = defaultdict(list)
    entries[START] = []
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        for j,c in enumerate(a):
            if i==j:
                # (1-w)A+wB - A = w(B-A). Never draw two A's.
                gap = max(0,u[0]-v[1],v[0]-u[1])
                if gap*START>TOL:
                    continue
                l,h = START,min(END,Q(TOL,gap)) if gap else END
            else:
                # Fast rejection across the whole unit segment.
                if max(u[1],v[1])+TOL<c[0] or min(u[0],v[0])-TOL>c[1]:
                    continue
                region = span(u,v,c)
                if region is None:
                    continue
                l,h = region
            entries[l].append((i,1<<j))
            exits[h].append((i,1<<j))
    rows = [0]*len(a)
    for w in sorted(entries.keys() | exits.keys()):
        for i,m in entries[w]:
            rows[i] |= m
        if w in entries:
            yield w,tuple(rows)
        for i,m in exits[w]:
            rows[i] ^= m
    check(not any(rows),"unfinished events")


def run():
    bank,wide = archive()
    hist = defaultdict(Counter)
    misses = defaultdict(list)
    witnesses = {}
    graphs = {m:set() for m in (5,7)}
    for i,j in permutations(range(76),2):
        best = {}
        for w,full in events(bank[i],bank[j]):
            for n,m in PANELS:
                g = tuple(r & ((1<<m)-1) for r in full[:n])
                graphs[m].add(g)
                for metric,v in capacities(g,m).items():
                    for label in (["1pct","range"] if w==START else ["range"]):
                        key = f"{n}x{m}_{label}_{metric}"
                        if key not in best or best[key][0]<v:
                            best[key] = (v,w,g,n)
        for key,(v,w,g,n) in best.items():
            hist[key][v] += 1
            if key not in witnesses or v>witnesses[key][0]:
                witnesses[key] = (v,i,j,str(w),g)
            if key.endswith("_raw"):
                continue
            if v+int(key.endswith("_labelled"))>=n-1:
                misses[key].append((i,j,str(w)))
        # Full-bank control. Only need an upper bound on simultaneous rows.
        # Accumulate the union of reachable rows within each share slab.
        busy = [0]*10
        for u,(l,h) in enumerate(wide[i]):
            r,t = wide[j][u]
            diag = max(0,l-t,r-h)
            for k in range(10):
                start,stop = max(1,k*10),min(99,k*10+10)
                if start*diag<=100*TOL:
                    busy[k] += 1
                    continue
                lo = 100*(l-TOL)+(r-l)*(start if r>=l else stop)
                hi = 100*(h+TOL)+(t-h)*(stop if t>=h else start)
                if any(v!=u and lo<=100*y and hi>=100*x
                       for v,(x,y) in enumerate(wide[i])):
                    busy[k] += 1
        hist["46x46_slab_rows"][max(busy)] += 1
    for key,h in sorted(hist.items()):
        check(sum(h.values())==5700,"panel")
        print(key,max(h),len(misses.get(key,[])),witnesses.get(key,[])[:4])
    check(not misses.get("5x5_range_labelled"),"Study 283 baseline")
    return dict(inputs={f:pin(f) for f in ("shared285.py","bound285.json","bound285.py")},
                hist=dict(hist),unresolved=dict(misses),peaks=witnesses,
                graphs={m:sorted(v) for m,v in graphs.items()})


if __name__=="__main__":
    save("shared285.json",run())
