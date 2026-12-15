"""Grow adversaries from a policy's own choices. Select the next policy on the accumulated school.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
from collections import Counter
from pathlib import Path
from itertools import product
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here),str(here.parent/"combining_contradictions"),
                str(here.parent/"generating_challengers")]
from game57 import play,attack,reconstruct


def programs():
    for scope,search,confirm,order in product(range(3),range(3),range(2),range(2)):
        if (scope and order) or (scope==2 and search):
            continue
        yield (scope,search,confirm,order)


def decode(data):
    if tuple(data) not in programs():
        raise ValueError("program")
    return tuple(data)


def fit(records,grammar):
    spec,level = grammar
    work = Counter()
    worlds,certs = reconstruct(records,level,spec,work)
    first = len(worlds)
    if not first:
        raise ValueError("empty reconstruction")
    index = {w:i for i,w in enumerate(worlds)}
    rows = {k:[] for k in [None,*programs()]}
    def test():
        for k,scores in rows.items():
            for w in worlds[len(scores):]:
                scores.append(play(w,k,spec,work))
        table = []
        for k,scores in rows.items():
            good = sum(z==1 for z,n,t in scores)
            bad = sum(z==-1 for z,n,t in scores)
            paid = sum(n for z,n,t in scores)
            table.append([k,good,bad,paid])
        work["scores"] += 6*len(worlds)*len(rows)
        # One wrong release erases three exact wins. Prefer cheaper equivalent policies.
        best = min(table[1:],key=lambda a:(3*a[2]-a[1],a[2],a[3],a[0]))[0]
        return best,table
    tables,edits = [],[]
    chosen,table = test()
    tables.append(table)
    clean = chosen
    target = None
    attacked = set()
    # Exhaust the current champion's unseen counterexamples. Switch to
    # its successor on the enlarged pool. Stop at closure or the lesson budget.
    while len(worlds)<4*first:
        before = len(worlds)
        for i,(status,paid,seen) in enumerate(rows[target]):
            if (target,i) in attacked or status!=1:
                continue
            attacked.add((target,i))
            found = attack(worlds[i],seen,work)
            if not found or found[0] in index:
                continue
            child,what = found
            index[child] = len(worlds)
            edits.append([i,target,*what])
            worlds.append(child)
            if len(worlds)==4*first:
                break
        if before==len(worlds) and chosen==target:
            break
        if before!=len(worlds):
            chosen,table = test()
            tables.append(table)
            for offset in range(before,len(worlds)):
                base,policy,*_ = edits[offset-first]
                status,paid,seen = rows[policy][offset]
                if status!=-1 or (paid,seen)!=rows[policy][base][1:]:
                    raise ValueError("attack was visible")
        target = chosen
    return dict(program=decode(chosen),clean=clean,first=first,total=len(worlds),rounds=len(tables),
                attempts=len(attacked),lifts=sum(r>1 for _,_,r,t,n in edits),certificates=certs,
                tables=tables,edits=edits,work=dict(work))


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))
