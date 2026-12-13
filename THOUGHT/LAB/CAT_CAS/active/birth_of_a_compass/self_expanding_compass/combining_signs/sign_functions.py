"""Generate functions of three public signs and collect equivalent truth tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from functools import lru_cache
from itertools import combinations,permutations
from pathlib import Path
from random import Random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"order_of_a_probe"
sys.path.insert(0,str(PREVIOUS))
from learn_order import check,digest,expression,ident,start
from order_weights import reopen
from prior_menus import ALL,ODD,acquire,fastmenu,inspect
from offer_order import SIMPLE

PIN = "450d9e36e764c3d9b2c748f049be1aa3e01555d9f83a579ae5fd20662fa4da09"


@lru_cache(None)
def baseline():
    return reopen(PIN)


def canonical(f):
    return min(f,255-f)


def essential(f):
    return all(any((f>>x ^ f>>(x^d))&1 for x in range(8)) for d in (1,2,4))


def variants(f):
    out = set()
    for perm in permutations(range(3)):
        places = [sum(((x>>j)&1)<<k for k,j in enumerate(perm)) for x in range(8)]
        for mask in range(8):
            variant = sum((f>>(z^mask)&1)<<x for x,z in enumerate(places))
            out.add(canonical(variant))
    return tuple(sorted(out))


@lru_cache(None)
def groups():
    return tuple(sorted({variants(f) for f in range(128) if essential(f)}))


def inputs(w):
    return np.asarray([[s<0 for s in q[3]] for q in fastmenu(w).questions],dtype=np.uint8)


def catalogue(w):
    x = inputs(w)
    labels = [(k,t) for k,group in enumerate(groups()) for t in group]
    tables = np.array([t for k,t in labels],dtype=np.uint8)
    ids,cols = [],[]
    for a,b,c in combinations(range(len(x)),3):
        code = x[a]+2*x[b]+4*x[c]
        cols.append((tables[:,None]>>code)&1)
        ids.extend((g,t,a,b,c) for g,t in labels)
    arr = np.vstack(cols)
    keep = np.flatnonzero(arr.max(axis=1)!=arr.min(axis=1))
    return np.asarray(ids)[keep],arr[keep]


def compile_table(w,action,verify=False):
    g,t,a,b,c = action
    check(t in groups()[g] and 0<=a<b<c<len(w.decks),"Wrong truth table")
    src = fastmenu(w).questions
    mask = src[a][1]
    col = []
    for k in range(len(w.roles)):
        x = sum(int(src[i][3][k]<0)<<j for j,i in enumerate((a,b,c)))
        col.append(ODD[mask] if t>>x&1 else ODD[mask]^ALL)
    check(len(set(col))==2,"Constant constructed question")
    z = replace(w,decks=(tuple(col),)+w.decks,prices=(1,)+w.prices)
    if not verify:
        return z
    rng = Random(ident([vars(w),action]))
    evidence = []
    for k in range(len(w.roles)):
        signs = [acquire(w.decks[i][k],src[i][1],rng.getrandbits(128)) for i in (a,b,c)]
        test = acquire(col[k],mask,rng.getrandbits(128))
        value = sum(int(v<0)<<j for j,(v,receipt) in enumerate(signs))
        check(test[0]==128-256*(t>>value&1),"Incorrect constructed sign")
        evidence.append([signs,test])
    return z,dict(inputs=3*len(col),checks=len(col),receipts=ident(evidence))


def divided(w):
    ob = inspect(w)
    _,state,_,_ = start()
    yes = ob.extra & state[1]
    check(0<yes<state[1],"Nondividing example")
    return ob
