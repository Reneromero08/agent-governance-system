"""Deterministic earlier development and disjoint flow transfer, with no verifier labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from itertools import combinations
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
LAST = HERE.parent/"choosing_a_counterexample"
sys.path.insert(0,str(LAST))
import student
from committee import HYPOTHESES,check,proposals,summary
from populations import batch,random_graph,valid

PARENT = "75ac1e604941b912ac8d896c9283b02a9a22937c3e386f1c36dce3851090ebe0"
QEC = HERE.parents[4]/"FORMULA/baselines/v4/qec_precision_sweep/v8/code/sweep.py"
BUILDER = "76dedc1163ca9e3264a9c366dd654382353175317e53b3fce9ecf5d6b091f1ec"
CALIBRATION = (3,"x","depol")
UNSEEN = [(d,b,m) for d in (5,7,9,11) for b in ("x","z") for m in ("depol","meas")]


def toggled(x,ids):
    y = list(x)
    for i in ids:
        y[i] ^= 1
    return tuple(y)


def changes(flags):
    for k in (1,2):
        for indices in combinations(range(len(flags)),k):
            yield indices,toggled(flags,indices)


def marking(g,program,code):
    arms,_ = proposals(g,[program],code)
    flags, = arms
    return flags


def fresh():
    for n in (13,23,43,89):
        rng = Random(245733+n)
        for i in range(32):
            _,base = random_graph(n-2,rng,1+i%3,3+i%5)
            rows = [(a,n-1 if b==n-3 else b) for a,b in base]
            rows.extend([(n-3,n-2),(n-2,n-3)])
            yield valid(n,rows)


def trials(anchor,seed):
    # An isolated two-cycle can be toggled independently in these test graphs.
    rng = Random(seed)
    yield "identity",anchor
    yield "cycle",toggled(anchor,[-2,-1])
    sites = list(range(len(anchor)))
    for k in (1,2,3,5,10):
        yield f"change_{k}",toggled(anchor,rng.sample(sites,min(k,len(sites))))
    rng.shuffle(sites)
    yield "permutation",tuple(anchor[i] for i in sites)
    yield "reversal",tuple(reversed(anchor))
    yield "empty",(0,)*len(anchor)
    yield "all",(1,)*len(anchor)
