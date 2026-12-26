"""Post-score ablation. Let each row choose its own involution.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from discover import *
from itertools import product
from collections import Counter


def test(panel):
    real,groups,blocks=census(panel)
    rows=sorted(i for (i,) in (g for g in groups if len(g)==1))
    selections=[]
    for i in rows:
        n,perms=pairings(groups[(i,)][1],50000)
        need(n==len(perms) and n>0,"incomplete")
        selections.append(list(map(tuple,perms)))
    need(prod(map(len,selections))<=2000000,"budget")
    counts=Counter()
    commuting=Counter()
    examples=[]
    for choice in product(*selections):
        generators=set(choice)
        k=str(len(generators))
        counts[k]+=1
        if all(commute(a,b) for a,b in combinations(generators,2)):
            commuting[k]+=1
            examples.append(choice)
    return dict(rows=rows,by_distinct=dict(counts),commuting=dict(commuting),
                choices=[[list(x) for x in row] for row in examples],
                blanks=sum(z==FULL for row in panel for z in row))


if __name__=="__main__":
    guard(["panel0","panel1"],"ablation")
    out=[test(load("panel"+str(i))) for i in range(2)]
    for r in out:
        print({k:v for k,v in r.items() if k!="choices"})
    save("ablation",out)
