"""Distinguish changes in the nuisance choices from changes in the budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, repeat discovery after outside transfer at fixed resources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh synthetic decks and affine devices with frozen native programs
"""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"learning_to_inquire"))
from panels_inquiry import ALL, draw, ODD

LEVELS = (0,1,2,4,6)
TAPS = tuple(ODD[sum(1 << (2*j+((w>>j)&1)) for j in range(4))] for w in range(16))


def distract(seed,count):
    base = draw(3,seed)
    if not count:
        return base
    r = Random(9799*seed+303)
    # Only overwrite cheap columns that disagree on duplicate labels.
    def noisy(column):
        assigned = {}
        return any(assigned.setdefault(k,x)!=x for k,x in zip(base.roles,column,strict=True))
    slots = [i for i,d in enumerate(base.decks) if base.prices[i]==1 and noisy(d)]
    decks = list(base.decks)
    for column in r.sample(slots,count):
        chosen = set()
        for g in (0,1):
            options = []
            for pair in combinations(range(4),2):
                group = [j for j,(ctx,y) in enumerate(base.roles) if ctx==g and y in pair]
                if len(group)>6:
                    options.append(group)
            best = min(map(len,options))
            row = r.choice([group for group in options if len(group)==best])
            chosen.update(r.sample(row,6))
        mask = r.choice(TAPS)
        decks[column] = tuple(mask if j in chosen else ALL^mask for j in range(len(base.roles)))
    return replace(base,decks=tuple(decks))


def pilot():
    from plan_inquiry import Planner, menu
    for count in LEVELS:
        got = [0,0,0]
        for i in range(32):
            planner = Planner(menu(distract(6179000+1000*count+i,count)))
            for k,w in enumerate(((1,0,0,0),(1,1,-1,0),(0,1,-1,1))):
                got[k] += planner.build(w,((1,1,1,1),))["success"]
        print(count,got,flush=True)


if __name__=="__main__":
    pilot()
