"""Plan from unresolved interpretations. No physical assignment or target input.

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
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"learning_which_question_to_ask"))
from ask77 import name

MAPS = tuple(permutations(range(3)))
WORDS = tuple(w for n in range(1,5) for w in product(range(3), repeat=n))


def calibrate(bits):
    return tuple(i for i,m in enumerate(MAPS) if tuple(int(x==2) for x in m)==bits)


def predict(machine, i, start, word):
    table, lamps = machine
    for key in word:
        start = table[start][MAPS[i][key]]
    return lamps[start]


@lru_cache(None)
def distinct(left, right, program):
    # A terminal experiment is one setting. Overlap gives distance zero.
    d = int(left.isdisjoint(right))
    labels,_ = name(np.array([[0,d],[d,0]]),0,program)
    return labels[0]!=labels[1]


def plan(machine, alternatives, program):
    # Alternatives are two groups of possible (assignment, start) pairs.
    for n,word in enumerate(WORDS,1):
        left,right = [frozenset(predict(machine,i,s,word) for i,s in group)
                      for group in alternatives]
        if distinct(left,right,program):
            return word, next(iter(left)), n
    return (), None, len(WORDS)


def first(machine, ids, program):
    return plan(machine, [[(i,0)] for i in ids], program)


def second(machine, ids, program):
    return plan(machine, [[(i,s) for i in ids] for s in (0,1)], program)


def update(machine, ids, word, bit):
    return tuple(i for i in ids if not word or predict(machine,i,0,word)==bit)
