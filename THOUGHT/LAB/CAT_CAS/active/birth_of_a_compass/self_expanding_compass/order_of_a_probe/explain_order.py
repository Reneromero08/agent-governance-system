"""Audit the predictive family against development evidence without opening the evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from itertools import combinations,product
import json

from learn_order import check,ident,parent,training
from order_weights import cli,reopen,save
from bound_value import counts

PIN = "450d9e36e764c3d9b2c748f049be1aa3e01555d9f83a579ae5fd20662fa4da09"


def independent(w):
    """Evaluate all rules from pair bucket cardinalities and endpoint sets."""
    _,single,joint = counts(w)
    n = len(single)
    pairs = list(combinations(range(n),2))
    ends = []
    targets = []
    def dot(v,x):
        return v[0]*x[0]+v[1]*x[1]+v[2]*x[2]
    for c in product((-1,0,1),repeat=3):
        a = list(map(lambda x:dot(c,x),single))
        b = list(map(lambda x:dot(c,x),joint))
        best = max(b)
        ends.append({j for edge,s in zip(pairs,b,strict=True) if s==best for j in edge})
        targets.append((a.index(max(a)),n-1-a[::-1].index(max(a))))
    return [int((t[side] not in row)^neg) for side in (0,1) for t in targets
            for row in ends for neg in (0,1)]


def explain(write):
    body,active = reopen(PIN)
    learned = body["training"]
    anchor = parent()
    rows = json.loads(anchor["parent"])["geometry"]["coordinates"]["data"]["records"]
    errors = [0]*len(learned["losses"])
    failures = []
    buckets = defaultdict(list)
    totals = 0
    for key,w,won in training(anchor,rows):
        if not won[1-learned["target"]]:
            continue
        totals += 1
        miss = int(not won[learned["target"]])
        all_votes = independent(w)
        buckets[ident(all_votes)].append((key,miss))
        for i,q in enumerate(all_votes):
            errors[i] += int(q!=miss)
        wrong = [i for i in active if all_votes[i]!=miss]
        if wrong:
            failures.append(dict(key=key,world=ident(vars(w)),won=won,wrong=wrong))
    check(errors==learned["losses"] and
          [i for i,v in enumerate(errors) if v==min(errors)]==active,"Prediction mismatch")
    conflicts = [r for r in buckets.values() if len({v for k,v in r})>1]
    floor = sum(min(sum(v for k,v in r),sum(1-v for k,v in r)) for r in conflicts)
    print("Conditional",totals,"min",min(errors),"failures",[(q["key"],len(q["wrong"]))
          for q in failures],"distinct",len(buckets),"contradictions",len(conflicts),"floor",floor)
    save("residual.json",dict(reader=PIN,losses=ident(errors),failures=failures,
                              signatures=len(buckets),totals=totals,conflicts=conflicts,
                              irreducible=floor),write)


if __name__=="__main__":
    explain(*cli(0))
