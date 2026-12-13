"""Detect training collisions and fit a family of predictions from public partition scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"remembering_evidence"))
from prior_menus import PARENT,OLDER,check,digest,fastmenu,ident,start
from remember_policy import parent
from challenge import Builder,lineage,propose,rewire
from evidence_value import COEFF

TOTAL = 2*27*27*2


def expression(i):
    j,reverse = divmod(int(i),2)
    q,b = divmod(j,27)
    tie,a = divmod(q,27)
    check(0<=tie<=1,"Invalid index")
    return ("last" if tie else "first",COEFF[a].tolist(),COEFF[b].tolist(),reverse)


def conflict_groups(rows):
    bins = defaultdict(list)
    for k,row in enumerate(rows):
        for j,((side,addresses),scores,out) in enumerate(zip(
                row["actions"],row["features"],row["outcomes"],strict=True)):
            key = (k,side,tuple(sorted(addresses)),tuple(scores))
            bins[key].append((j,addresses,out["won"]))
    found = []
    for key,items in bins.items():
        for t in range(2):
            if {v[t] for j,a,v in items}=={0,1} and all(v[1-t] for j,a,v in items):
                found.append(dict(key=key,rows=items,target=t))
    return len(bins),found


def training(body,rows):
    for i,row in enumerate(rows):
        worlds,actions = propose(row["seed"],((2,0),(4,3))[i%2])
        check(ident(actions)==ident(row["actions"]),"Different addresses")
        for j,(action,receipt) in enumerate(zip(actions,row["outcomes"],strict=True)):
            w = rewire(worlds,action)
            check(ident(vars(w))==receipt["world"],"Wrong training device")
            yield (i,j),w,receipt["won"]
    recent = [r for episode in body["development"] for step in episode["purchases"] for r in step]
    for j,(w,r) in enumerate(zip(start()[2],recent,strict=True)):
        check(ident(vars(w))==r["world"],"Different recent deployment")
        yield (-1,j),w,r["won"]


class Scores:
    """Only one and two-question partition counts. No trees or execution."""
    def __init__(self,w):
        d = fastmenu(w)
        b = Builder(d,lineage()[3])
        self.n = n = len(d.questions)
        one = np.zeros((n,3),np.int64)
        best = np.full((n,27),np.iinfo(np.int64).min)
        lengths = [0,0]
        for a,v,p in b.options(b.live,2,2):
            lengths[len(a)-1] += 1
            if len(a)==1:
                one[a[0]] = v
            else:
                value = COEFF@v
                for i in a:
                    best[i] = np.maximum(best[i],value)
        check(lengths==[n,n*(n-1)//2] and n>=2,"Incomplete public menu")
        scores = one@COEFF.T
        self.tied = scores==scores.max(axis=0)
        self.gap = best<best.max(axis=0)

    def predictions(self,shift):
        check(0<=shift<self.n,"Rotation")
        order = np.roll(np.arange(self.n),-shift)
        first = order[self.tied[order].argmax(axis=0)]
        last = order[::-1][self.tied[order[::-1]].argmax(axis=0)]
        loss = self.gap[np.stack((first,last))]
        return np.stack((loss,~loss),axis=-1).ravel()


@lru_cache(None)
def fit_programs():
    body = parent()
    rows = json.loads(body["parent"])["geometry"]["coordinates"]["data"]["records"]
    bins,groups = conflict_groups(rows)
    check(len(rows)==16,"Different archive")
    targets = {c["target"] for c in groups}
    if len(targets)!=1:
        return dict(groups=groups,bins=bins,active=[],trigger=False)
    target, = targets
    collisions = {(c["key"][0],j) for c in groups for j,_,_ in c["rows"]}
    retained = []
    errors = np.zeros(TOTAL,np.int64)
    totals = [[0,0],[0,0]]
    for key,w,won in training(body,rows):
        if not won[1-target]:
            continue
        miss = int(not won[target])
        predictions = Scores(w).predictions(0)
        errors += predictions!=miss
        totals[int(key[0]==-1)][miss] += 1
        if key in collisions:
            retained.append((key,miss,predictions))
    winners = np.flatnonzero(errors==errors.min()).tolist()
    witness = [dict(key=key,miss=miss,votes=int(v[winners].sum())) for key,miss,v in retained]
    check(len(witness)==len(collisions),"Missing paired records")
    return dict(bins=bins,groups=groups,trigger=True,target=target,totals=totals,
                mistakes=int(errors.min()),losses=errors.tolist(),witness=witness,
                active=winners,expressions=[expression(j) for j in winners])
