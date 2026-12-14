"""Derive the optimum from the physical rows, the graph, or an independently checked hidden bound.

FRAME: readout
OFF-FRAME: scalar verification of frozen search and storage certificates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from functools import reduce
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from operator import xor

import networkx as nx

from cursors import check
from streams import prepare,GENERATED
from independent import Eliminate,algebra,translated_rows


def add(rows,mask):
    check(0<=mask<1<<len(rows),"Out of range")
    return reduce(xor,(word for i,word in enumerate(rows) if (mask>>i)&1),0)


def bounded(A,t,witness):
    bound = len(witness)
    check(1<=bound<=6 and len(set(witness))==bound and
          add(A,sum(1<<j for j in witness))==t,"Bad upper bound")
    # Every subset shorter than the witness splits into <=2 and <=3.
    # Overlap can only shorten the represented set by cancellation.
    # In particular a matching shorter pair is never a false upper bound.
    table = {}
    count = 0
    for k in range(min(bound,3)):
        for z in combinations(A,k):
            table.setdefault(reduce(xor,z,0),k)
            count += 1
    best = bound
    for k in range(max(1,bound-2)):
        for z in combinations(A,k):
            count += 1
            a = table.get(reduce(xor,z,t))
            if a is not None and a+k<best:
                best = a+k
    return best,count


def bills(m,rank,tier,initial,optimum,words,target):
    limit,s = tier["budget"],tier["slots"]
    prev,arms = tier["previous"],tier["arms"]
    check(limit==65536 and set(arms)==({"parent","learned","once","fixed","direct"}
          if s==4096 else {"parent","learned"}),"Unmatched controls")
    parent = arms["parent"]
    if prev["path"]=="prefix":
        a,b = prev["write"],prev["scan"]
        prefix = lambda n: sum(comb(m,i) for i in range(1,n+1))
        check(prev["reach"]==min(m,a+b) and prefix(a)==prev["build"]<=s
              and prev["price"]==prefix(a)+prefix(b)<=limit and
              parent["peak"]<=prev["build"],"Inaccurate prefix bill")
    else:
        prices = {"translate":1<<(m-rank),"table":sum(1<<min(i,rank) for i in range(m))}
        check(prices[prev["path"]]==prev["price"]==parent["visits"] and
              prev["reach"]==initial,"False exact price")
    if optimum<=prev["reach"]:
        check(parent["mask"] and parent["visits"]<=prev["price"],"Broken guarantee")
    for label,r in arms.items():
        mask,p = r["mask"],r["plan"]
        check(0<=r["peak"]<=s and 0<r["visits"]<=limit,"Resource breach")
        if mask is None:
            check(r["visits"]==limit,"Unfinished without exhausting budget")
        else:
            check(mask.bit_count()==optimum and add(words,mask)==target,"False certificate")
        if p is None:
            if label!="direct":
                check(r==parent,"Fallback mismatch")
            continue
        check(label in ("learned","fixed","once"),"Wrong policy")
        reach = total = 0
        ops,history = p["operations"],r["log"]
        check(0<len(history)<=len(ops)<initial,"Bad schedule length")
        for k,(price,a,b) in enumerate(ops,1):
            check(0<=a<k and a+b==k and total<=limit,"Malformed operation")
            x,y = comb(m,a),comb(m,b)
            groups = (x+s-1)//s if a else 0
            check(price==(x+groups*y if a else y),"Unpriced scan")
            if label=="once":
                check(groups<=1,"Repeat leak")
            if label=="fixed" and a:
                check(a==k//2,"Unbalanced control")
            total += price
            if total<=limit:
                reach,bill = k,total
            if k<=len(history):
                used,passes,slots = history[k-1]
                check(0<=used<=price and 0<=slots<=s and 0<=passes<=groups,"Impossible visit")
                if k<len(history) or (mask is not None and optimum>k):
                    check(used==price and passes==groups and slots==(min(x,s) if a else 0),
                          "Skipped lower cost")
                if not a:
                    check(not slots and not passes,"Direct scan used an index")
                elif passes:
                    preceding = (passes-1)*(s+y)
                    take = min(s,x-(passes-1)*s)
                    check(preceding<=used<=preceding+take+y and
                          slots==(s if passes>1 else min(take,used)),"Miscalculated batch")
                    if mask is not None and optimum==k:
                        check(used>preceding+take,"Hit before probe")
        if reach==initial-1:
            reach = initial
        check(reach==p["reach"]>prev["reach"] and p["complete_bill"]==bill
              and sum(item[0] for item in history)==r["visits"]
              and max(item[2] for item in history)==r["peak"],"False guarantee or total")
        check(len(history)==(len(ops) if mask is None else min(optimum,initial-1)),
              "Missing exclusion")
        check(optimum>reach or mask is not None,"Lost a covered optimum")


def judge(c,i,task,row):
    problem,witness = prepare(c,i,task)
    raw = json.dumps(problem,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    check(sha256(raw).hexdigest()==row["source"],"Different instance")
    n,D,N,A = problem
    m = len(A)
    words,target = translated_rows(n,D,A,row["initial"])
    rank = Eliminate(words).rank()
    R,M = row["responses"],row["moves"]
    check(target and all((target&z).bit_count()%2==0 for z in N)
          and all((v&z).bit_count()%2==0 for v in D for z in N)
          and Eliminate(D).rank()+Eliminate(N).rank()==n-1,"Unstable target")
    check([0,m,rank,m-rank]==row["dimensions"] and len(R)==m and Eliminate(R).rank()==rank
          and len(M)==m-rank==Eliminate(M).rank() and add(R,row["initial"])==row["target"]
          and all(not add(words,v) and not add(R,v) for v in M),"Different solution family")
    kind,pair,g = task
    examined = 0
    if g is not None:
        optimum = nx.shortest_path_length(g,*pair)
    elif kind=="bounded":
        optimum,examined = bounded(words,target,witness)
    else:
        optimum = algebra(words,target)
    initial = row["initial"].bit_count()
    check(0<optimum<=initial,"Wrong starting point")
    regimes = [512,2048,4096,65536] if kind in GENERATED else [4096]
    check(set(row["trials"])==set(map(str,regimes)),"Lost tier")
    for s in regimes:
        tier = row["trials"][str(s)]
        check(tier["slots"]==s,"Different memory")
        bills(m,rank,tier,initial,optimum,words,target)
    return dict(group=kind,minimum=optimum,initial=initial,examined=examined,taps=m)
