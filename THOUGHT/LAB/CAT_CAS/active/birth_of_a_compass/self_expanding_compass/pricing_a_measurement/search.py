"""Measure two complete searches on translations of a sensor's equivalent recipe family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import namedtuple
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"constructing_a_sensor"))
from spaces import check,Span,combine,dual,indices,interpret,parity,read
from families import Family

Recipe = namedtuple("Recipe","responses family incumbent target moves dimensions")


def represent(problem,expr,period):
    n,D,N,A = problem
    offer = read(n,D,N,A,expr,period)
    check(offer["status"]=="ready","No unique target")
    initial = int(offer["basis"][0]["taps"],16)
    silent = dual(D,n)
    responses = [sum(parity(a,v)<<i for i,v in enumerate(silent)) for a in A]
    family = Family(responses,period)
    target = combine(responses,initial)
    moves = [sum(1<<i for i in family.generator(j)) for j in range(len(family.free))]
    check(target and all(not combine(responses,x) for x in moves),"Bad translation")
    return Recipe(responses,family,initial,target,moves,
                  [0,len(A),len(family.pivots),len(moves)])


def cheaper(a,b):
    return min((a,b),key=lambda t:(t.bit_count(),t))


def translated(recipe,budget):
    best = current = recipe.incumbent
    visits = 0
    for j in range(1<<len(recipe.moves)):
        if visits>=budget:
            return [visits,None]
        if j:
            current ^= recipe.moves[(j&-j).bit_length()-1]
        visits += 1
        best = cheaper(current,best)
    return [visits,best]


def tabulate(recipe,budget):
    table = {0:0}
    visits = 0
    order = recipe.family.pivots+[j for j,_ in recipe.family.free]
    for j in order:
        for value,mask in tuple(table.items()):
            if visits>=budget:
                return [visits,None]
            visits += 1
            y = value^recipe.responses[j]
            option = mask|(1<<j)
            table[y] = cheaper(table[y],option) if y in table else option
    return [visits,table[recipe.target]]


def by_weight(recipe,budget):
    visits = 0
    for k in range(1,recipe.incumbent.bit_count()+1):
        for support in combinations(range(len(recipe.responses)),k):
            if visits==budget:
                return [visits,None]
            visits += 1
            word = 0
            for j in support:
                word ^= recipe.responses[j]
            if word==recipe.target:
                return [visits,sum(1<<j for j in support)]
    raise ValueError("Lost known solution")


def grammar():
    # Each feature can be the exponent or part of an affine multiplier.
    for power in range(4):
        for factor in range(4):
            for c in ((0,) if factor==0 else (-1,1)):
                for bias in range(-2,3):
                    for offset in range(-2,3):
                        yield [power,factor,c,bias,offset]


def evaluate(program,dims):
    p,f,c,b,k = program
    return (c*dims[f]+b)*(1<<dims[p])+k


def forecast(alternatives,dims):
    predictions = {evaluate(t,dims) for t in alternatives}
    check(len(predictions)==1,"Conflicting models of work")
    value, = predictions
    check(value>0,"Bad bill")
    return value
