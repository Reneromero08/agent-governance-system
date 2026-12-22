"""Same fixed-list problem with bounded feasibility search.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
import policy
from policy import bits
def cover(tabs):
    # Candidate thresholds at every left endpoint of a separation interval.
    menu=[(i,t) for i,row in enumerate(tabs) for t in sorted(set(v[1] for v in row))]
    rows=[]
    for a,b in combinations(range(len(tabs[0])),2):
        usable=0
        for j,(i,t) in enumerate(menu):
            x,y=tabs[i][a],tabs[i][b]
            if x[1]<=t<y[0] or y[1]<=t<x[0]:
                usable|=1<<j
        need(usable,"indistinguishable")
        rows.append(usable)
    minimal=[]
    for r in sorted(set(rows),key=lambda r:(r.bit_count(),r)):
        if not any(m&r==m for m in minimal):
            minimal.append(r)
    target=(1<<len(minimal))-1
    columns={1<<j:sum(1<<i for i,r in enumerate(minimal) if (r>>j)&1) for j in range(len(menu))}
    keep=[]
    for b,s in sorted(columns.items(),key=lambda t:-t[1].bit_count()):
        if not any(s&columns[c]==s for c in keep):
            keep.append(b)
    mask=sum(keep)
    minimal=[t&mask for t in minimal]
    def greedy(t):
        chosen=0
        while t:
            c=max(keep,key=lambda b:(columns[b]&t).bit_count())
            t&=~columns[c]
            chosen|=c
        return chosen
    @lru_cache(None)
    def solve(t,limit):
        if not t:
            return 0
        if limit<=0:
            return None
        options=[minimal[b.bit_length()-1] for b in bits(t)]
        packing=[]
        used=0
        for r in sorted(options,key=int.bit_count):
            if not used&r:
                packing.append(r)
                used|=r
                if len(packing)>limit:
                    return None
        # If every remaining question is needed for a disjoint pair,
        # no threshold outside that union can participate.
        if len(packing)==limit:
            options=[r&used for r in options]
        choices=min(options,key=int.bit_count)
        for c in sorted(bits(choices),key=lambda b:-(columns[b]&t).bit_count()):
            other=solve(t&~columns[c],limit-1)
            if other is not None:
                return other|c
        return None
    sol=greedy(target)
    while True:
        smaller=solve(target,sol.bit_count()-1)
        if smaller is None:
            break
        sol=smaller
    need(all(sol&r for r in rows),"cover")
    return [list(menu[b.bit_length()-1]) for b in bits(sol)],len(minimal),solve.cache_info().misses
if __name__=="__main__":
    policy.cover=cover
    guard(["model"],"policy")
    save("policy",[policy.decide(m) for m in load("model")])
