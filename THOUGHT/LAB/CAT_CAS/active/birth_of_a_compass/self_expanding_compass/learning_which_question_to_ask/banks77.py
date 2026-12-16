"""Calibration observations. The receiver only gets disjointness masks.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from base64 import b64encode
from random import Random
from zlib import compress
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np

sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"discovering_the_reset"))
from world76 import symmetric,circle,signed,value


def training():
    r = Random(770001)
    return [([r.randrange(1<<m) for i in range(r.randint(4,8))],m,f)
            for m in range(2,8) for f in range(3) for j in range(2)]


def encode(masks,width,f):
    return [len(masks),width,f,b64encode(compress(masks.astype("<u2").tobytes(),3)).decode()]


def binary(words):
    x = np.asarray(words,dtype="<u2")
    return x[:,None]^x[None,:]


def intervals(lo,hi):
    n,m = lo.shape
    out = np.zeros((n,n),dtype="<u2")
    for k in range(m):
        right = hi[:,k,None]<lo[None,:,k]
        out |= (right|right.T).astype("<u2")<<k
    return out


def instruments(library,seed):
    # Semi-random candidate bank, fixed before the learned planner.
    # Keep the first 12 nonconstant, distinct anonymous comparisons.
    # Count rejected settings too. No response collected from the target.
    rng = Random(seed)
    decks = defaultdict(list)
    for w in sorted(set(tuple(w) for w in library)):
        decks[max(w)+1].append(w)
    for kind,(m,inv) in [("signed",signed()),("clock",circle(11)),("perm",symmetric(4))]:
        for width in (2,3,4):
            for rep in range(2):
                ids = rng.sample(decks[width],12)
                rows = [0]*len(ids)
                seen = set()
                trials = []
                for attempt in range(1,241):
                    a,b = rng.choices(range(len(m)),k=2)
                    alphabet = [0,a,b,inv[a],inv[b],m[a][b],m[b][a]]
                    x,y = [rng.choices(alphabet,k=width) for _ in range(2)]
                    column = tuple(int(value(w,x,m)==value(w,y,m)) for w in ids)
                    normalized = tuple(k^column[0] for k in column)
                    if not any(normalized) or normalized in seen:
                        continue
                    for i,c in enumerate(column):
                        rows[i] |= c<<len(trials)
                    trials.append([x,y])
                    seen.add(normalized)
                    if len(trials)==12:
                        break
                # A narrow clock can run out of useful distinct settings.
                # Preserve and charge this bank as drawn.
                assert trials
                yield dict(kind=kind,width=width,rep=rep,ids=ids,rows=rows,
                           trials=trials,attempts=attempt)


def paths(n,which):
    # Two orders with no common adjacent pair. Each slot has its
    # own bounded error. Three physical copies per retained order.
    assert n>=4 and n%2==0
    orders = [list(range(n)),list(range(2,n,2))+[0]+list(range(n-1,0,-2))]
    if n==4:
        orders[1] = [2,0,3,1]
    assert not set(map(frozenset,zip(orders[0],orders[0][1:]))) & set(
        map(frozenset,zip(orders[1],orders[1][1:])))
    lo = np.array([[orders[k].index(i) for k in which for _ in range(3)] for i in range(n)])
    return lo,lo+1


def public_cases(banks):
    for i,item in enumerate(banks):
        for f in range(4):
            yield ["group",i,f],binary(item["rows"]),len(item["trials"]),f
    for n in (4,12,64,128):
        for which in [[0],[1],[0,1]]:
            lo,hi = paths(n,which)
            yield ["paths",n,which],intervals(lo,hi),lo.shape[1],1
