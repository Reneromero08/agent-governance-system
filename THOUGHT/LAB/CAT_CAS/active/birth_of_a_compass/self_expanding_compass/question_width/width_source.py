"""Infer constraints from inherited comparisons and generate fresh public sources.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"revising_signs"
sys.path.insert(0,str(OLD))
from native_revision import reopen
from revision import baseline,check,compile_table,digest,draw,groups,ident,start
from learn_order import Scores
from sign_functions import fastmenu,inputs
from sign_worlds import ALL,scaled
from prior_menus import TAPS,Device

ANCESTOR = "68c5fff28ea90e147572405ac06e96973addd453d699cc732f393d205d13ec01"
PARTS = ("all","context","name","context_and_name")
LAWS = [(p,r) for p in PARTS for r in ("constant","balanced")]


@lru_cache(None)
def parent():
    return reopen(ANCESTOR)


def cells(w):
    blocks = {}
    for name,key in zip(PARTS,(lambda g,y:0,lambda g,y:g,lambda g,y:y,lambda g,y:(g,y)),strict=True):
        bins = defaultdict(list)
        for i,row in enumerate(w.roles):
            bins[key(*row)].append(i)
        blocks[name] = list(bins.values())
    return blocks


def facts(w,col):
    layout = cells(w)
    def holds(cell,kind):
        n = sum(int(col[i]) for i in cell)
        return n in (0,len(cell)) if kind=="constant" else 2*n==len(cell)
    return [int(all(holds(c,kind) for c in layout[part])) for part,kind in LAWS]


def reconstruct():
    p,(chosen,active) = parent()
    examples = []
    for row in p["development"]:
        w = draw(2,row["seed"])
        check(ident(vars(w))==row["device"],"Old source drift")
        for group in row["trials"]:
            for result in group.values():
                z = compile_table(w,result["choice"]["action"])
                out = result["outcome"]
                check(ident(vars(z))==out["world"],"Lost paid trial")
                votes = int(Scores(z).predictions(0)[active].sum())
                examples.append(dict(world=out["world"],facts=facts(w,inputs(z)[0]),
                                     votes=votes,won=out["won"],use=result["success"]))
    good = [r for r in examples if r["use"]]
    bad = [r for r in examples if not r["use"]]
    check(good and bad and len(examples)==160,"No basis for induction")
    stable = [i for i in (0,1) if all(r["won"][i] for r in examples)]
    check(len(stable)==1,"No unique empirical anchor")
    laws = [j for j in range(len(LAWS)) if all(r["facts"][j] for r in good)
            and any(not r["facts"][j] for r in bad)]
    votes = min(r["votes"] for r in good)
    check(votes>0 and laws,"Inadequate self-model")
    errors = [r["world"] for r in bad if all(r["facts"][j] for j in laws)]
    return dict(laws=laws,stable=stable[0],threshold=votes,receipts=examples,
                witnesses=errors,good=len(good),bad=len(bad))


def locked(seed,n):
    rng = Random(seed)
    names = [rng.sample(range(4),4) for _ in range(n)]
    rows = [(g,x,k) for g in range(n) for x in range(4) for k in range(2)]
    rng.shuffle(rows)
    tables = [170,204,240]+[rng.randint(1,254) for _ in range(7)]
    rng.shuffle(tables)
    decks = []
    for f in tables:
        tap = rng.choice(TAPS)
        decks.append(tuple(tap if f>>(x+4*k)&1 else tap^ALL for g,x,k in rows))
    return Device(tuple(decks),(1,)*len(decks),tuple((g,names[g][x]) for g,x,k in rows),2)


def challenges():
    for level,n in enumerate((4,8,16,8,8)):
        for i in range(64 if level<3 else 32):
            seed = 862000000+10000*level+i
            w = locked(seed,n) if level==4 else scaled(seed,n,level!=3)
            yield level,seed,n,w
