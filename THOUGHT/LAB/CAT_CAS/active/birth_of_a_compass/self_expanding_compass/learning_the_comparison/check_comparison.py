"""Audit the acquired comparisons and projections independently of the forward policy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from itertools import combinations
from random import Random

import numpy as np

from instruments import check,ident,programs
from comparison_controls import proposals
from comparison_sources import panel,development
from check_bank import words,reconstruct
from new_panels import raw_pair
from ceiling import analyze
from reader_bank import realize

PAIRS = [(a,b) for a in range(10) for b in range(10) if a!=b and (a<6 or b<6)]


def predicate(term,x):
    args = [*x,0,1,2,3]
    return not any(args[PAIRS[i][0]]>args[PAIRS[i][1]] for i in term)


def descriptions(w,cap):
    rows = np.asarray(words(w),dtype=np.uint16)
    order = sorted(range(1,1024),key=int.bit_count)
    bits = np.bitwise_count(np.asarray(order,dtype=np.uint16)[:,None]&rows[None,:])%2
    keys = [int.from_bytes(bytes(x),"little") for x in
            np.packbits(bits^bits[:,0:1],axis=1,bitorder="little")]
    groups,cells = defaultdict(list),defaultdict(list)
    for i,role in enumerate(w.roles):
        groups[role[0]].append(i)
        cells[role].append(i)
    good = 2*bits.sum(axis=1)==len(rows)
    even = np.logical_and.reduce([2*bits[:,idx].sum(axis=1)==len(idx) for idx in groups.values()])
    single = np.logical_and.reduce([(bits[:,idx]==bits[:,idx[:1]]).all(axis=1)
                                    for idx in cells.values()])
    flags = (2*good+8*even+64*single).tolist()
    tables = list(zip(order,keys,flags,strict=True))
    result,cache = [],{}
    for width,laws,guard in programs():
        rule = sum(1<<k for k in laws)
        if (width,rule) not in cache:
            chosen = [(key,f) for m,key,f in tables if key and m.bit_count()<=width and f&rule==rule]
            unique = dict(chosen)
            d = len(unique)
            cache[width,rule] = [cap,d,len(chosen)-d]+[
                sum(f>>j&1 for f in unique.values()) for j in (1,3,6)]
        result.append(cache[width,rule])
    return result,ident(tables),[0]+[m for m,_,f in tables if f&64]


def audit_source(case,row,policies):
    w = panel(case,0)
    public = set(words(w))
    hidden = [panel(case,k) for k in (1,2)]
    x,y = hidden
    check(all(not public.intersection(words(h)) for h in hidden),"Reused calibration input")
    if case[1]==3:
        check(x.decks==y.decks,"Twin partition mismatch")
        labels = defaultdict(set)
        for (g,a),(h,b) in zip(x.roles,y.roles,strict=True):
            check(g==h and a!=b,"False twin")
            labels[g].add((a,b))
        check(len(labels)==case[2] and all(len(s)==12 for s in labels.values()),"Missing obstruction")
    else:
        check(set(words(x)).isdisjoint(words(y)),"Repeated evaluation input")
    desc,digest,pure = descriptions(w,case[3])
    check(desc==row["rows"] and digest==row["catalogue"] and
          ident([desc,row["choices"],row["votes"]])==row["lock"],"Broken search seal")
    for mode,(universe,rules) in policies.items():
        votes = [sum(predicate(t,desc[j]) for t in rules) for j in universe]
        winner = universe[votes.index(max(votes))]
        check(row["choices"][mode]==winner and row["votes"][mode]==votes,"Vote mismatch")
    for a,p in proposals(row).items():
        check(len(p.get("bank",[]))<=case[3],"Budget exceeded")
        if a!="branch":
            v = desc[row["choices"][a]]
            check((p["distinct"],p["aliases"])==(v[1],v[2]),"Projection count changed")
    return dict(raw=[raw_pair(z) for z in (w,x,y)],space=pure,
                words=[ident(words(z)) for z in (w,x,y)])


def audit_queries(body):
    cases = development()
    desc = [descriptions(panel(c,0),c[3])[0] for c in cases]
    reports = {}
    for mode,item in body["learners"].items():
        universe = item["universe"]
        width = len(universe)
        inputs = [v[j] for v in desc for j in universe]
        check(inputs==item["inputs"],"Development features changed")
        shuffled = list(range(len(inputs)))
        Random(891890001).shuffle(shuffled)
        # Enumerate truth vectors independently with the high bit of
        # each integer marking the first development opportunity.
        atoms = []
        for j in range(len(PAIRS)):
            atoms.append(int("".join(str(int(predicate([j],r))) for r in inputs),2))
        full = (1<<len(inputs))-1
        rows = defaultdict(list)
        for length in range(4):
            for clause in combinations(range(len(atoms)),length):
                expected = full
                for k in clause:
                    expected &= atoms[k]
                rows[expected].append(list(clause))
        def flag(i):
            return 1<<(len(inputs)-1-i)
        seen = 0
        targets = 0
        available = list(shuffled)
        for trial in item["trials"]:
            errs = {v:((v^targets)&seen).bit_count() for v in rows}
            best = min(errs.values())
            rivals = [v for v in rows if errs[v]==best]
            if mode=="random":
                chosen = available[0]
            else:
                def worst(i):
                    total = sum(bool(flag(i)&v) for v in rivals)
                    return max(total,len(rivals)-total)
                chosen = min(available,key=worst)
            i,j = divmod(chosen,width)
            check(trial["slot"]==chosen and trial["program"]==universe[j],"Invalid acquisition")
            available = [q for q in available if q//width!=i]
            response = []
            for k,r in enumerate(trial["outcomes"],1):
                hidden = panel(cases[i],k)
                z,_ = realize(hidden,trial["pick"])
                check(reconstruct(hidden,trial["pick"])==(words(z) if z else None),"Receipt disconnect")
                if z:
                    outcome = analyze(z)([0,1,2])[1]
                    check(outcome==r["outcome"]["won"],"False training outcome")
                    response.append(sum(outcome)==1 and outcome.index(1)==trial["pick"]["anchor"])
                else:
                    response.append(False)
            check(bool(trial["won"])==all(response),"Wrong feedback")
            seen |= flag(chosen)
            if all(response):
                targets |= flag(chosen)
        err = min(((v^targets)&seen).bit_count() for v in rows)
        family = [c for v,terms in rows.items() if ((v^targets)&seen).bit_count()==err for c in terms]
        size = min(map(len,family))
        active = sorted(t for t in family if len(t)==size)
        check(item["survivors"]==len(family) and item["shortest"]==active and
              item["minimum_error"]==err,"Hypothesis family changed")
        reports[mode] = dict(error=err,shortest=len(active),vectors=len(rows),survivors=len(family))
    return reports
