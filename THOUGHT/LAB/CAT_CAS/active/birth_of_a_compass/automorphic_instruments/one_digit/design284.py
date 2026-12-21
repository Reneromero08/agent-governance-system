"""Search arithmetic diagrams without opening any coefficient table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design284.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover coefficient addresses using Hecke identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: anonymous signed monitor channels on the fixed archive
"""
from itertools import combinations, permutations
import json
from pathlib import Path

from design282 import check, pin, save


def stabilizer(n, edges):
    # Relation 1 -> 2 is directed (square minus one). Product inputs commute.
    def signature(p):
        return {(min(p[i], p[j]), max(p[i], p[j]), p[k]) for i,j,k in edges}

    target = signature(range(n))
    return [p for tail in permutations(range(2,n))
            if signature(p := (0,1)+tail)==target]


def run():
    base = list(map(tuple,json.loads(Path("choice283.json").read_bytes())["coordinates"]))
    check(base[:2]==[(1,1),(2,0)],"ramified anchors")
    menu = {}
    for j,(u,v) in enumerate(base[2:],2):
        check((u+v)%2,"coprimality")
        for i,(a,b) in enumerate(((u+v,u-v),(2*u,2*v))):
            if a*a+b*b<=625:
                check((a,b) not in base and (a,b) not in menu,"distinct")
                menu[a,b] = i,j
    trials = []
    for size in range(3):
        for extra in combinations(sorted(menu),size):
            edges = [(*menu[m],k) for k,m in enumerate(extra,len(base))]
            stabilizes = stabilizer(len(base)+size,edges)
            trials.append(dict(extra=extra,edges=edges,stabilizer=stabilizes))
    wins = [t for t in trials if len(t["stabilizer"])==1]
    check(wins,"no rigid diagram")
    return dict(trials=trials,addresses=base+list(wins[0]["extra"]),products=wins[0]["edges"],
                inputs={k:pin(k) for k in ["PLAN284.md","design284.py","choice283.json",
                    "access283.json","design282.py","verify283.py","verify280.py","verify281.py",
                    "design283.py","infer279.py"]+[f"partner280_{i}.json" for i in range(3)]})


if __name__=="__main__":
    obj = run()
    print(obj["addresses"],obj["products"])
    for trial in obj["trials"]:
        print(trial["extra"],len(trial["stabilizer"]))
    save("frozen284.json",obj)
