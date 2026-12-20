"""Independent product-state walk of all second experiments.

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register
"""
from pathlib import Path
from random import Random
from itertools import permutations
import json


def draw(g, paths):
    if paths:
        code = [g.randrange(3) for _ in range(g.randint(2,4))]
        def advance(i,k):
            j = i - int(i>0)
            return j+2 if i!=1 and j<len(code) and code[j]==k else 1
        return advance,lambda i:int(i==len(code)+1)
    edges = [g.randrange(7) for _ in range(21)]
    lights = [g.randrange(2) for _ in range(7)]
    return lambda i,k:edges[3*i+k],lights.__getitem__


def walk(machine, maps):
    step, light = machine
    level = {():[0,1,0,1]}
    for _ in range(4):
        level = {w+(k,):[step(v,maps[j//2][k]) for j,v in enumerate(state)]
                 for w,state in level.items() for k in range(3)}
        for word,state in level.items():
            yield list(word),list(map(light,state))


def check(ok):
    if not ok:
        raise ValueError("failed independent check")


data = json.loads(Path(__file__).with_name("episodes.json").read_text())
for name,base in [("paths78",78000),("tables78",79000)]:
    rows = data["details"][name]["episodes"]
    index = {(r["seed"],r["pulse"],tuple(r["map"])):r for r in rows}
    check(len(index)==len(rows)==384)
    forced = changed = solved = 0
    for seed in range(base,base+64):
        g = Random(seed)
        a,b = draw(g,base==78000),draw(g,base==78000)
        for k in range(3):
            maps = [m for m in permutations(range(3)) if m[k]==2]
            pair = [index[seed,k,m] for m in maps]
            w,bits = next(((u,y[::2]) for u,y in walk(a,maps) if y[0]!=y[2]),
                          ([],[None,None]))
            trials = list(walk(b,maps))
            check(len(trials)==120)
            allowed = []
            for j,row in enumerate(pair):
                check(row["A"]==w and row["bit"]==bits[j])
                valid = [(u,y[j*2]) for u,y in trials if y[0+2*j]!=y[1+2*j]
                         and (w or y[:2]==y[2:])]
                check((row["B"],row["zero"])==(valid or [([],None)])[0])
                allowed.append({tuple(u) for u,z in valid})
                solved += 2*bool(valid)
            necessary = all(allowed) and allowed[0].isdisjoint(allowed[1])
            check(all(e["forced"]==necessary for e in pair))
            forced += necessary
            changed += all(allowed) and pair[0]["B"]!=pair[1]["B"]
    check(forced==data["details"][name]["counts"]["forced_pairs"])
    print(name,solved,changed,forced)
