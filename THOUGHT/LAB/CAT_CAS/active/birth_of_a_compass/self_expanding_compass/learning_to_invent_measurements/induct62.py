"""Seek a reusable instrument by making pairs that fool earlier instruments.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from machine62 import emit


def read(rows,sites,cost):
    cost["probe_simulations"] += len(rows)
    return sum(((row&sites).bit_count()&1)<<i for i,row in enumerate(rows))


def failure(rows,m,k,cost):
    # There is no target decoder in this process. Can any two changes
    # induce identical answers to the proposed experiments?
    names = {}
    for depth in range(k+1):
        for item in combinations(range((1<<m)-1),depth):
            sites = sum(1<<x for x in item)
            label = read(rows,sites,cost)
            cost["sets"] += 1
            if label in names:
                return [names[label],sites]
            names[label] = sites
    return None


def learn(seed=6200177):
    population = list(range(256))
    Random(seed).shuffle(population)
    trace = []
    cost = Counter()
    for k in (1,2,3):
        for m in (3,4,5):
            probes = {c:emit(c,m,k) for c in population}
            cost["program_runs"] += len(probes)
            cost["site_gates"] += len(probes)*(2*k-1)*((1<<m)-1)
            passed = []
            while population:
                code = population[0]
                cost["auditions"] += 1
                pair = failure(probes[code],m,k,cost)
                if pair is None:
                    passed.append(population.pop(0))
                    continue
                a,b = pair
                before = len(population)
                population = [c for c in population if read(probes[c],a,cost)!=read(probes[c],b,cost)]
                trace.append([m,k,code,a,b,before-len(population)])
                if code in population:
                    raise AssertionError("unrefuted")
            population = passed
            if not population:
                raise ValueError("grammar exhausted")
            cost["survived_"+str(m)+"_"+str(k)] = len(population)
    return dict(code=population[0],survivors=population,trace=trace,cost=cost)


if __name__=="__main__":
    if sys.stdin.read().strip()!="[]":
        raise ValueError("no external examples")
    print(json.dumps(learn()))
