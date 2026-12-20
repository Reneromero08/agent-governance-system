"""Exhaustive rival using projection dictionaries. No learner imports.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from fractions import Fraction


def project(rows,j):
    fits = []
    for m in sorted(range(256),key=int.bit_count):
        if fits and m.bit_count()>fits[0][0].bit_count():
            break
        table = {}
        for x,v in rows:
            if table.setdefault(x&m,v[j])!=v[j]:
                break
        else:
            fits.append((m,table))
    return fits


def predict(fits,x):
    votes = {table.get(m&x) for m,table in fits}
    return votes.pop() if len(votes)==1 else None


def ask(rows,pool):
    laws = [project(rows,j) for j in range(6)]
    return max(pool,key=lambda x:sum(predict(l,x) is None for l in laws))


def tree(rows,j,states):
    total = sum(v[j] for _,v in rows)
    if total in (0,len(rows)):
        return {x:rows[0][1][j] for x in states}
    options = []
    for bit in range(8):
        groups = [[row for row in rows if (row[0]>>bit)&1==s] for s in (0,1)]
        if all(groups):
            score = sum(Fraction(t*(len(g)-t),len(g)) for g in groups
                        for t in [sum(v[j] for _,v in g)])
            options.append((score,bit,groups))
    _,bit,groups = min(options)
    return {x:value for s,g in enumerate(groups)
            for x,value in tree(g,j,[v for v in states if (v>>bit)&1==s]).items()}


def rivals(rows):
    states = range(256)
    laws = [project(rows,j) for j in range(6)]
    near = [min(rows,key=lambda row:(x^row[0]).bit_count())[1] for x in states]
    return dict(raw=[[predict(l,x) for x in states] for l in laws],
                first=[[predict(l[:1],x) for x in states] for l in laws],
                nearest=list(zip(*near)),
                tree=[tree(rows,j,states) for j in range(6)])
