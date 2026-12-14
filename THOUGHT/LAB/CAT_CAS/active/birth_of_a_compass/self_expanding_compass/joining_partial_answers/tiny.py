"""Check first-hit optimality by enumerating every recipe on small maps and reject incompatible targets.

FRAME: readout
OFF-FRAME: independent evaluation of previously sealed minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from collections import Counter
from itertools import product

from forge import Family,Recipe,check,combine
from plan_search import depths,execute,choose


def exhaustive(code):
    counts = Counter()
    for m in range(6):
        options = depths(m,128,128,code)
        for A in product(range(4),repeat=m):
            counts["maps"] += 1
            fam = Family(A,2)
            size = [0,m,len(fam.pivots),len(fam.free)]
            for target in range(1,4):
                possible = [x for x in range(1<<m) if combine(A,x)==target]
                # This admission check does not assume feasibility.
                word = target
                cols = [A[j] for j in fam.pivots]
                admissible = any(combine(cols,i)==word for i in range(1<<len(cols)))
                check(admissible==bool(possible),"Admission error")
                if not possible:
                    counts["incompatible"] += 1
                    continue
                counts["targets"] += 1
                moves = [sum(1<<t for t in fam.generator(j)) for j in range(len(fam.free))]
                r = Recipe(A,fam,max(possible,key=int.bit_count),target,moves,size)
                best = min(x.bit_count() for x in possible)
                for choice in options:
                    plan = dict(path="prefix",**choice)
                    result = execute(r,plan,code,128,128)
                    z = result["mask"]
                    check(z and z.bit_count()==best,"Not optimal")
                    counts["depths"] += 1
                    cap = result["visits"]-1
                    retry = execute(r,dict(plan,reach=0),code,cap,128)
                    check(retry["mask"] is None and retry["visits"]==cap,"Bad exhaustion")
                    counts["tight"] += 1
    return dict(counts)
