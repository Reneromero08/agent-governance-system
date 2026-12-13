"""After binding, check the minimum width independently of linear projection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from itertools import combinations

from width_source import check
from support_audit import solve
from ceiling import analyze


def minimum(w):
    # Use the earlier retrospective cell search only here. It never
    # enters question construction. Its answer space is all binary
    # functions on the selected inputs, without a search budget.
    m = len(w.decks)
    original = analyze(w)(list(range(m)))[1]
    check(m==10 and original[1],"Missing independent fixed pair")
    if not original[0]:
        return dict(width=1,subsets=0,base=original)
    words = [sum(int(v==col[0])<<j for j,(v,col) in enumerate(zip(row,w.decks,strict=True)))
             for row in zip(*w.decks,strict=True)]
    pool = []
    for g in sorted(set(k for k,y in w.roles)):
        slots = [[i for i,r in enumerate(w.roles) if r==(g,y)] for y in range(4)]
        check(all(len(c)==2 for c in slots),"Inapplicable exact bound")
        options = []
        for u,v in combinations(range(4),2):
            yes = slots[u]+slots[v]
            no = [i for y,c in enumerate(slots) if y not in (u,v) for i in c]
            # The second question must serve both selected answers.
            mask = sum(1<<i for i,col in enumerate(w.decks) if
                       {col[j] for j in slots[u]}.isdisjoint({col[j] for j in slots[v]}))
            options.append((yes,no,mask))
        pool.append(options)
    checked = 0
    for size in range(1,m+1):
        for indices in combinations(range(m),size):
            checked += 1
            column = solve(pool,words,indices)
            if column is None:
                continue
            z = replace(w,decks=(tuple(column),)+w.decks,prices=(1,)+w.prices)
            check(analyze(z)(list(range(m+1)))[1]==[0,1],"Incorrect verifier witness")
            return dict(width=size,subsets=checked,base=original)
    return dict(width=None,subsets=checked,base=original)
