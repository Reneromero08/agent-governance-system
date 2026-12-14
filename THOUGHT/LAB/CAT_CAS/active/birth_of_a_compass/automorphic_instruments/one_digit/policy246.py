"""Post-score question. Compress the anonymous boundary records into decision trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh policy246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter
from functools import lru_cache

from blind246 import subsets
from grade246 import saved
from learn246 import FILE
from bound235 import pins
from peel227 import save,encoded,mode,need

POLICY = "policy246.json"


def solve(frontier,actions):
    # The policy sees only abstract addresses, the discovered minimal
    # clearing masks and their frequencies. Discard already clear rows.
    freq = Counter(tuple(row[0]) for row in frontier if 0 not in row[0])
    universe = sum(1<<k for k in actions)
    probes = sorted(subsets(universe))
    rows = sorted(freq)
    feasible = {m:frozenset(i for i,r in enumerate(rows) if any(m&a==a for a in r))
                for m in probes}
    ordered = sorted(probes,key=lambda k:len(feasible[k]))
    nested = all(feasible[a]<feasible[b] for a,b in zip(ordered,ordered[1:]))
    choices = [{a for a in r if a.bit_count()==min(t.bit_count() for t in r)} for r in rows]

    def optimize(full):
        @lru_cache(None)
        def node(possible):
            common = set.intersection(*(choices[i] for i in possible))
            if full and len(possible)==1:
                return 0,0,dict(family=rows[next(iter(possible))])
            if not full and common:
                return 0,0,dict(recommend=min(common))
            cost = sum(freq[rows[i]] for i in possible)
            best = None
            for s in probes:
                yes = possible&feasible[s]
                no = possible-yes
                if yes and no:
                    a,b = node(no),node(yes)
                    key = (1+max(a[0],b[0]),cost+a[1]+b[1],s)
                    if best is None or key<best[0]:
                        best = key,dict(ask=s,no=a[2],yes=b[2])
            need(best,"Indistinguishable profiles")
            return best[0][0],best[0][1],best[1]
        worst,total,tree = node(frozenset(range(len(rows))))
        return dict(worst=worst,train_queries=total,tree=tree)

    return dict(frequency=[[r,freq[r]] for r in rows],order=ordered,nested=nested,
                cheapest=optimize(False),complete=optimize(True))


def policy():
    data = saved()
    models = {}
    for n in (7,14):
        s = data["sessions"]["full"+str(n)]
        models[str(n)] = solve(s["frontier"],s["actions"])
        print(n,models[str(n)])
    return dict(inputs=pins("policy246.py",FILE,"blind246.py"),models=models)


if __name__=="__main__":
    write = mode()
    save(POLICY,encoded(policy()),write)
