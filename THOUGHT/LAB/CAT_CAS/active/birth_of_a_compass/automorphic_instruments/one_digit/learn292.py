"""Infer moving inputs and buy measurements in the missing directions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from fractions import Fraction as Q
from itertools import combinations, product
from collections import Counter


def span(rows):
    # Express every row in terms of the original instrument records.
    pivots = {}
    def reduce(x,c):
        for j,(a,b) in pivots.items():
            if x[j]:
                q = x[j]
                x = [l-q*r for l,r in zip(x,a,strict=True)]
                c = [l-q*r for l,r in zip(c,b,strict=True)]
        return x,c
    for i,row in enumerate(rows):
        x,c = reduce(list(map(Q,row)),[Q(i==k) for k in range(len(rows))])
        if any(x):
            j = next(k for k,v in enumerate(x) if v)
            pivots[j] = ([v/x[j] for v in x],[v/x[j] for v in c])
    def express(target):
        x,c = reduce(list(target),[0]*len(rows))
        return None if any(x) else [-v for v in c]
    return len(pivots),express


def learn(groups):
    passive = groups[0]
    n = len(passive[0])
    fixed = [i for i in range(n) if all(p[i]==q[i] for g in groups[1:]
             for p,q in zip(passive,g,strict=True))]
    # Relative nuisance response for each output against output zero.
    targets = [[r[i]-passive[0][i] if i in fixed else 0 for i in range(n)]
               for r in passive]
    menu = [(g,j) for g in range(1,len(groups)) for j in range(len(groups[g]))]
    # A rational pivot basis can conceal integer expressions on redundant rows.
    # Enumerate short representatives once, independently of the slot ordering.
    short = {}
    for c in product((-1,0,1),repeat=len(passive)):
        y = tuple(sum(a*b for a,b in zip(c,col)) for col in zip(*passive))
        short[y] = min(short.get(y,(len(passive)+1,())),(sum(map(abs,c)),c))
    sizes = []
    best = None
    for cost in range(3):
        hist = Counter()
        for commands in combinations(menu,cost):
            rank,solve = span(passive+[groups[g][j] for g,j in commands])
            expr = [solve(v) for v in targets]
            if None in expr:
                hist["insufficient"] += 1
                continue
            for i,row in enumerate(expr):
                extra = row[len(passive):]
                y = tuple(t-sum(v*groups[g][s][j] for v,(g,s) in zip(extra,commands))
                          for j,t in enumerate(targets[i]))
                if y in short:
                    expr[i] = list(short[y][1])+extra
            flat = [q for row in expr for q in row]
            denom = max(v.denominator for v in flat)
            switches = len({g for g,j in commands})
            hist["one_route" if switches==1 else "multi_route"] += 1
            key = (cost,switches,denom,max(map(abs,flat)),sum(map(abs,flat)),commands)
            if best is None or key<best[0]:
                best = key,rank,expr
        sizes.append(dict(hist))
    if best is None or best[0][2]!=1:
        raise ValueError("no integral design in budget")
    key,rank,expr = best
    return dict(stationary=fixed,needs=targets,counts=sizes,purchases=key[-1],
                raw_rank=span(passive)[0],rank=rank,relative_rank=span(targets)[0],
                powers=[list(map(int,v)) for v in expr])
