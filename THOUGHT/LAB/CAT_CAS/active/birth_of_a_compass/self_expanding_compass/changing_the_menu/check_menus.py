"""Bound changes to the diagnostic interface by unrestricted search after commitments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from dataclasses import replace
from itertools import combinations

from menu_shapes import check,ident
from menu_operations import content
from oracle_width import minimum
from ceiling import analyze


def cuts(w):
    # Enumerate two-input truth tables directly on physical deck
    # equalities. Fix the first output to zero to quotient sign.
    base = [bytes(x!=col[0] for x in col) for col in w.decks]
    result = dict.fromkeys(base,0)
    for a,b in combinations(base,2):
        parity = bytes(x^y for x,y in zip(a,b,strict=True))
        if any(parity):
            result.setdefault(parity,1)
    for a,b in combinations(base,2):
        for table in (2,4,8,14):
            column = bytes((table>>((x<<1)+y))&1 for x,y in zip(a,b,strict=True))
            if any(column):
                result.setdefault(column,2)
    rebuilt = {bytes(x^c[0] for x in c):level for level,_,c in content(w)}
    check(rebuilt==result,"Truth table language mismatch")
    return result


def exact(w,columns):
    # For each possible first question only questions splitting at
    # most as many conflicts are legal tails. Putting it first breaks
    # any ties. The order of the last two questions cannot affect
    # either success predicate.
    if len(columns)<3:
        return dict(size=len(columns),tested=0,witness=None)
    pairs = [(i,j) for i,j in combinations(range(len(w.roles)),2)
             if w.roles[i][0]==w.roles[j][0] and w.roles[i]!=w.roles[j]]
    def unresolved(c,bit):
        return sum(1<<k for k,(i,j) in enumerate(pairs) if c[i]==c[j]==bit)
    branches = [(unresolved(c,0),unresolved(c,1)) for c in columns]
    misses = [left|right for left,right in branches]
    tests = 0
    for h,(x,y) in enumerate(branches):
        m = misses[h]
        tails = [i for i,b in enumerate(misses) if i!=h and b.bit_count()>=m.bit_count()
                 and b&m]  # A perfect pair with h would make both planners succeed.
        for a,b in combinations(tails,2):
            tests += 1
            u,v = misses[a],misses[b]
            wait = (not x&u or not x&v) and (not y&u or not y&v)
            fixed = not u&v
            if wait==fixed:
                continue
            ids = [h,a,b]
            device = replace(w,decks=tuple(tuple(columns[i]) for i in ids),prices=(1,1,1))
            signs = [int(wait),int(fixed)]
            check(analyze(device)([0,1,2])[1]==signs,"Invalid witness")
            return dict(size=len(columns),tested=tests,witness=dict(ids=ids,outcome=signs))
    return dict(size=len(columns),tested=tests,witness=None)


def bounds(w,level):
    if level==5:
        # One replica sign, no access to the required answer.
        for g in {a for a,b in w.roles}:
            answers = {}
            for i,(a,b) in enumerate(w.roles):
                if a==g:
                    answers.setdefault(tuple(col[i] for col in w.decks),set()).add(b)
            check(len(answers)==2 and all(len(v)==4 for v in answers.values()),"Informative replica")
        add = dict(base=[0,0],width=None,subsets=0)
    else:
        add = minimum(w)
    if level==4:
        return dict(append=add)
    catalogue = cuts(w)
    references = [exact(w,[c for c,k in catalogue.items() if k<=i]) for i in range(3)]
    return dict(append=add,catalogue=ident([list(c) for c in catalogue]),levels=references)
