"""Select an instruction before invoking the matcher, and supply a constructive comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to compare discovery procedures through trials selected by disagreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import product
from random import Random

from instruments import (Instrument,abstain,check,diagnose,ident,primitives,
                         programs,select,value)
from reader_bank import words_for


def conditional(bank):
    # An untrained control using the public calibration relation alone.
    # Find balanced h, then different second sensors if useful. Only
    # within-cell-constant products may enter its three-slot circuit.
    groups = {}
    for i,(g,y) in enumerate(bank.w.roles):
        groups.setdefault(g,{})[y] = i
    words = words_for(bank.w)
    cuts = {m:[(x&m).bit_count()%2 for x in words]
            for m,key,flags in bank.reader.table if key and flags>>6&1}
    bill = dict(candidates=len(cuts),first=0,second=0)
    for first,col in cuts.items():
        bill["first"] += 1
        if any(sum(col[i] for i in cell.values())!=2 for cell in groups.values()):
            continue
        selected = [first]
        for reply in (0,1):
            pairs = [[i for i in cell.values() if col[i]==reply] for cell in groups.values()]
            for m,c in cuts.items():
                bill["second"] += 1
                if all(c[a]!=c[b] for a,b in pairs):
                    selected.append(m)
                    break
        if len(selected)!=3:
            continue
        support = list(dict.fromkeys(selected))
        actions = [[0,0,0]]
        for reply,m in enumerate(selected[1:]):
            codes = [j for j,fn in enumerate(primitives()) if
                     len({value(fn,x,y)^int(x==reply and y) for x,y in product((0,1),repeat=2)})==1]
            check(codes and support.index(m)>0,"No conditional form")
            actions.append([codes[0],0,support.index(m)])
        check(len(support)<=bank.capacity,"Constructive control too wide")
        return dict(kind="mask",bank=support,action=actions,anchor=0,bill=bill)
    return abstain("no_branch",bill=bill)


def fixed(j):
    return "fixed_"+str(j)


def choose_all(w,cap,policies):
    instance = Instrument(w,cap)
    reason = diagnose()
    tied = reason["family"]
    rows = [instance.describe(j) for j in range(len(programs()))]
    fits = [j for j in tied if 0<rows[j][1]<=cap and not rows[j][2]]
    eligible = fits or tied
    choices = {fixed(j):j for j in tied}
    choices.update(parent=reason["incumbent"],least=reason["smallest"],
                   small=min(eligible,key=lambda j:rows[j][1]),
                   large=max(eligible,key=lambda j:rows[j][1]),
                   guess=Random(instance.reader.key+7101).choice(tied))
    votes = {}
    for name,(universe,terms) in policies.items():
        choices[name],votes[name] = select(universe,terms,rows)
    # No offer construction until all selections are fixed.
    commitment = ident([rows,choices,votes])
    unique = {str(j):instance.launch(j) for j in sorted(set(choices.values()))}
    simple = conditional(instance)
    check(ident([rows,choices,votes])==commitment,"Selection drift")
    return dict(source=ident(vars(w)),capacity=cap,rows=rows,choices=choices,
                programs=unique,branch=simple,votes=votes,lock=commitment,
                catalogue=ident(instance.reader.table))


def proposals(row):
    return {**{a:row["programs"][str(j)] for a,j in row["choices"].items()},
            "branch":row["branch"]}
