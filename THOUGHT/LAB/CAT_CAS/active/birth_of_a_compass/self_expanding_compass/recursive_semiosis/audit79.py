"""Check the query via exhaustive projection and sets of possible predictions.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from pathlib import Path
import json
from direct79 import project
from run79 import scene,capture,require,BANKS


def audit(rows,pool):
    scores = dict.fromkeys(pool,0)
    for j in range(6):
        models = []
        for m,d in project(rows,j):
            regions = {}
            for u in range(256):
                regions[u&m] = regions.get(u&m,0) | (1<<u)
            possible = [sum(v for k,v in regions.items() if d.get(k,b)==b) for b in (0,1)]
            models.append((m,d,regions,possible))
        for u in pool:
            ambiguity = []
            for bit in (0,1):
                either = [0,0]
                for m,d,regions,p in models:
                    k = u&m
                    if d.get(k,bit)==bit:
                        either[bit] |= p[bit]
                        either[1-bit] |= p[1-bit] & ~regions[k]
                if any(either):
                    ambiguity.append((either[0]&either[1]).bit_count())
            scores[u] += 256-max(ambiguity)
    return max(scores,key=scores.get),list(scores.values()).count(max(scores.values()))


root = Path(__file__).resolve().parent
logs = json.loads((root/"plans79.json").read_bytes())
for name,base in BANKS.items():
    unique = correct = failed = changed_ok = changed_bad = 0
    for i,run in enumerate(logs[name]):
        world,order = scene(base+i)
        best,ties = audit(capture(world,order[:16]),order[16:192])
        unique += ties==1
        require(best==run["active"],"query mismatch")
        rows = capture(world,order[:16]+[run["active"]])
        fits = [project(rows,j) for j in range(6)]
        for k,p in enumerate(run["plans"]["compass"]):
            targets = order[192+2*k:194+2*k]
            choice = None
            for j,models in enumerate(fits):
                replies = [{d.get(x&m) for m,d in models} for x in targets]
                if replies in ([{0},{1}],[{1},{0}]):
                    choice = [j,next(iter(replies[0]))]
                    break
            require(choice==p,"polarity or choice")
            if p is not None:
                j,z = p
                ok = [world[x][j]^z for x in targets]==[0,1]
                correct += ok
                failed += not ok
                if p!=run["plans"]["erase"][k]:
                    changed_ok += ok
                    changed_bad += not ok
    print(name,correct,failed,changed_ok,changed_bad,unique)
