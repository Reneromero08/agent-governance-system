"""Retrospectively enumerate the allowed acquisition rules and one larger grammar.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs
"""
from collections import Counter
from itertools import product
import json

from worlds import LEVELS, ROOT, distract
from plan_inquiry import Planner, menu
from repeat import FRESH, check, cli, ident, read, record
from inquiry_core import WORDS

FROZEN = "97986205d867ea7ae453b6f8e8be095eecf02a1019f422426a235a7f31f83496"


def root_cannot_work(device,ix):
    # A branch with more than two distinct targets for one context
    # cannot be finished by a single additional binary observation.
    if ix is None:
        return False
    q = device.questions[ix]
    targets = {}
    for (context,action),bit in zip(device.roles,q[3],strict=True):
        targets.setdefault((context,bit),set()).add(action)
    return max(map(len,targets.values())) > 2**(device.budget-q[2])


def run(write):
    data = read("fresh.holo",FRESH,FROZEN)
    extra = [w for w in product(range(-2,3),range(-2,3),range(-2,3),range(-1,3))
             if w not in WORDS]
    language = list(WORDS)+extra
    check(len(language)==500 and len(WORDS)==108,"Different grammar")
    counts = [[0]*len(LEVELS) for _ in language]
    patterns = ((1,1,1,1),)
    reports = []
    for ix,lev in enumerate(LEVELS):
        rows = [row for row in data["plans"] if row["kind"]=="regular" and row["level"]==lev]
        check(len(rows)==128,"Wrong sample")
        outcomes = Counter()
        masks = []
        for row in rows:
            world = distract(row["seed"],lev)
            check(ident(vars(world))==row["world"],"Different world")
            d = menu(world)
            planner = Planner(d)
            known = row["results"]["current"]
            check(planner.build((0,1,-1,1),patterns)==known,"Greedy replay changed")
            if not known["success"]:
                outcomes["miss"] += 1
                outcomes["bad_root"] += int(root_cannot_work(d,known["tree"][1]))
            good = 0
            for i,w in enumerate(language):
                ans = planner.build(w,patterns)
                if ans["success"]:
                    counts[i][ix] += 1
                    good |= 1<<i
            outcomes["some_old"] += int(bool(good & ((1<<108)-1)))
            outcomes["some_wider"] += int(bool(good))
            masks.append(hex(good))
        panel = dict(counts=dict(outcomes),old=max(x[ix] for x in counts[:108]),
                     wider=max(x[ix] for x in counts),membership=ident(masks))
        reports.append(panel)
        print(lev,panel,flush=True)
    for n in (108,500):
        high = max(map(sum,counts[:n]))
        ties = [w for w,s in zip(language[:n],counts[:n],strict=True) if sum(s)==high]
        print(n,high,len(ties),ties[:6],flush=True)
    record("language.json",None,dict(parent=FROZEN,programs=language,
           reports=reports,solved=counts,levels=LEVELS),write)


if __name__=="__main__":
    run(*cli(0))
