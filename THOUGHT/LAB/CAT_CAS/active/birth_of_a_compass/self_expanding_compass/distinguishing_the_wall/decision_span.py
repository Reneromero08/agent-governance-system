"""Decide which information is missing using exact sums and return a witness for each cheaper failed question.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
"""
from fractions import Fraction as Q
from itertools import combinations


def dot(row,x):
    return sum(a*b for a,b in zip(row,x,strict=True))


def subtract(a,b,c):
    return [x-c*y for x,y in zip(a,b,strict=True)]


def question(rows,target):
    # Track how each pivot is expressed in the supplied observations.
    basis = {}
    def reduce(row,weights):
        for k in sorted(basis):
            v,w = basis[k]
            factor = row[k]
            if factor:
                weights = subtract(weights,w,factor)
                row = subtract(row,v,factor)
        return row,weights

    for i,r in enumerate(rows):
        v,w = reduce(list(map(Q,r)),[Q(i==j) for j in range(len(rows))])
        k = next((k for k,c in enumerate(v) if c),None)
        if k is not None:
            basis[k] = ([x/v[k] for x in v],[x/v[k] for x in w])
    residual,w = reduce(list(map(Q,target)),[Q(0)]*len(rows))
    free = next((j for j,x in enumerate(residual) if x),None)
    if free is None:
        return dict(rank=len(basis),decoder=[str(-x) for x in w])

    # Construct two opposite target values on the same all-zero transcript.
    x = [Q(0)]*len(target)
    x[free] = 1/residual[free]
    for j in sorted(basis,reverse=True):
        x[j] = -dot(basis[j][0],x)
    return dict(rank=len(basis),direction=list(map(str,x)))


def diagnose(memory,raw,sensors,target):
    # These are operator matrices only. The algorithm sees no hidden
    # input, expected label, harmonic index, or per-world outcomes.
    m = question(memory,target)
    r = question(raw,target)
    complete = question(raw+sensors,target)
    record = dict(memory=m,raw=r,complete=complete,purchases=[],failed=[])
    if "decoder" in m:
        return dict(record,decision="ready")
    if "decoder" in r:
        return dict(record,decision="recover")
    if "direction" in complete:
        return dict(record,decision="inaccessible")
    for cost in range(1,len(sensors)+1):
        for choice in combinations(range(len(sensors)),cost):
            answer = question(raw+[sensors[j] for j in choice],target)
            if "decoder" in answer:
                record.update(decision="measure",purchases=list(choice),after=answer)
                return record
            record["failed"].append([list(choice),answer])
    raise ArithmeticError("Complete operator could not be reproduced")
