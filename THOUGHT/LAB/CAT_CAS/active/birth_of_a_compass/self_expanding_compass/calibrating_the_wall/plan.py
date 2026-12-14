"""Carry the set of feasible repairs. Only the selected calibration cell is read.

FRAME: bridge
CONSTRUCTION INPUTS: public normalized shape, public descriptions or single-cell calibration replies
VERIFICATION INPUTS: hidden world, realized readings and solvability stay with the independent scorer
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an affordable question and certify it despite missing calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent finite calibration tasks plus a separate experimenter-supplied masking model
"""
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"distinguishing_the_wall"))
from decision_span import question


def choices(n,budget):
    for width in range(1,min(n,budget)+1):
        yield from combinations(range(n),width)


def translate(pub):
    # The ordering of the opaque probe names is the only address space.
    keys = pub["probes"]
    models = pub["public_models"]
    if pub["gain_unknown"]:
        rows = [[Q(models["1"][s])-Q(models["0"][s]),1] for s in keys]
        return rows,[1,0],Q(pub["tol"])
    if "active_triple" in pub:
        rows = [[int(a==b) for b in keys] for a in keys]
        return rows,[int(a in pub['active_triple']) for a in keys],None
    rows = [[int(models["1"][s]!=models["0"][s])] for s in keys]
    return rows,[1],None


def public(rows,target,tol,budget):
    for subset in choices(len(rows),budget):
        selected = [rows[i] for i in subset]
        result = question(selected,target)
        if "decoder" not in result:
            continue
        weights = list(map(Q,result["decoder"]))
        if tol is None:
            if all(w.denominator==1 for w in weights):
                return subset
        elif 2*tol*sum(map(abs,weights)) < 1:
            return subset
    return ()


def candidate_set(partial,budget,tol):
    # For each decoder and column, one free entry suffices to choose the
    # sum. Different columns use disjoint unknowns. A hole always leaves
    # some completion that invalidates this particular decoder.
    n,d = len(partial),len(partial[0])
    for group in choices(n,budget if tol is None else min(2,budget)):
        gaps = []
        for j in range(d):
            free = [(i,j) for i in group if partial[i][j] is None]
            if free:
                gaps.extend(free)
                continue
            col = [partial[i][j] for i in group]
            if tol is None:
                ok = sum(col)%2 == (j==0)
            else:
                x = col[0]-sum(col[1:])
                ok = abs(x)>2*len(group)*tol if j==0 else x==0
            if not ok:
                break
        else:
            yield group,gaps


def next_move(table,budget,tol,strategy):
    live = list(candidate_set(table,budget,tol))
    if not live:
        return "refuse",(),0
    group,missing = min(live,key=lambda z:len(z[1]))
    if not missing:
        return "release",group,len(live)
    if strategy=="candidate":
        move = missing[0]
    elif strategy in ("row","column"):
        unknown = [(i,j) for i,row in enumerate(table) for j,x in enumerate(row) if x is None]
        move = min(unknown,key=lambda ij:ij if strategy=="row" else ij[::-1])
    else:
        raise ValueError("Unknown policy")
    return "buy",move,len(live)
