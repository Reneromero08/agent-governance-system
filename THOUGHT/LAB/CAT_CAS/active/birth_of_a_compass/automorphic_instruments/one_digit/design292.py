"""Anonymous calibration bench. Seal both designs without opening the archive.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from itertools import permutations
from random import Random
from design282 import check, save, pin
from learn292 import learn

SLOTS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def rig(seed):
    rng = Random(seed)
    def shuffled(v):
        return rng.sample(v,len(v))
    route = list(permutations(range(3)))
    return [route[0]]+shuffled(route[1:]),shuffled(range(6)),shuffled(range(6))


def table(seed):
    routes,slots,keys = rig(seed)
    def response(route,slot):
        i,j = SLOTS[slot]
        hits = [route[i],route[j],3+i,3+j]
        return [hits.count(k) for k in keys]
    return [[response(r,j) for j in slots] for r in routes]


def run():
    plans = []
    for seed in [292,1292]:
        groups = table(seed)
        design = learn(groups)
        print(seed,design)
        plans.append(dict(seed=seed,table=groups,design=design))
    check(plans[0]["table"]!=plans[1]["table"],"different rigs")
    save("seal292.json",dict(sources={p:pin(p) for p in ("PLAN292.md","design292.py","learn292.py")},
                              plans=plans))


if __name__=="__main__":
    run()
