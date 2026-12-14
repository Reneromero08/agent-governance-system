"""Exhaust the five-vertex test universe separately from the public challenge.

FRAME: readout
OFF-FRAME: independent scalar scoring and exhaustive calibration only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
from itertools import combinations

from family import Family
from exchange import run
from wiring import extract,require,translate


def exhaustive(codes):
    candidates = list(combinations(range(5),2))
    count = readings = ambiguous = 0
    for z in range(1<<len(candidates)):
        edges = [(a,b,1) for i,(a,b) in enumerate(candidates) if z>>i&1]
        for repeat in (1,2):
            g = 5,{0:0,1:1},edges*repeat
            jobs,legs = translate(g,[0])
            slots = run(jobs,codes[-1])[0]
            flow = extract(legs,slots)
            family = Family(g,[0],flow)
            cost = {x:sum(int((x>>a ^ x>>b)&1)*c for a,b,c in g[2])
                    for x in range(32) if x&3==1}
            optimum = min(cost.values())
            expected = {x for x in cost if cost[x]==optimum}
            live = {x for x in range(32) if family.condition(x,31^x)==(x,x)}
            require(expected==live and len(slots)-len(legs[1])+len(legs[0])==optimum,
                    "Exhaustive disagreement")
            ambiguous += len(live)>1
            count += 1
            for k in range(5):
                for direction in (0,1):
                    subset = [x for x in live if x>>k&1==direction]
                    actual = family.condition(direction<<k,(1-direction)<<k)
                    require(actual==((min(subset),max(subset)) if subset else None),
                            "Restriction mismatch")
                    readings += 1
    return dict(graphs=count,ambiguous=ambiguous,membership=32*count,conditioning=readings)
