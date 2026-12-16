"""Learn to rank present failures using practice transitions alone.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from itertools import product
import numpy as np
import json
import sys

FIXED = dict(first=(0,0,0,0,0,0),current=(1,0,0,0,0,0),
             static=(0,1,0,0,0,0),guard=(0,0,1,0,0,0),
             blend=(1,0,1,0,0,0),peak=(0,0,0,0,0,1))
NAMES = tuple(FIXED)+("learned",)


def rank(feat,weights):
    return sum(x*y for x,y in zip(feat,weights,strict=True))


def select(batch,weights):
    return [max(range(len(rows)),key=lambda i:rank(rows[i],weights)) for rows in batch]


def fit(data):
    # The first maximum wins every exact tie. Rank by total number
    # of eliminated plans on later tables of independent practice tasks.
    repertoire = list(product(range(-1,3),repeat=6))
    W = np.asarray(repertoire,dtype=np.int64)
    score = np.zeros(len(W),dtype=np.int64)
    for features,values in data:
        a = W@np.asarray(features,dtype=np.int64).T
        score += np.asarray(values,dtype=np.int64)[a.argmax(axis=1)]
    best = sorted(range(len(W)),key=lambda i:(-int(score[i]),sum(map(abs,repertoire[i])),i))
    i = best[0]
    return dict(weights=list(repertoire[i]),n=len(data),tried=len(W),maximum=int(score[i]),
                ties=int(sum(score==score[i])),floor=int(min(score)))


if __name__=="__main__":
    job,data = json.load(sys.stdin)
    print(json.dumps(fit(data) if job=="fit" else select(data,job)))
