"""Expose price defects using only the incumbent and interventions invisible to the public sensors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import Counter
from itertools import combinations,permutations
from random import Random

from search import (Span,check,combine,dual,interpret,parity,represent,
                    translated,tabulate,evaluate,grammar)
from seek import closure,quiet


def tiny():
    for n in range(1,4):
        bases = {}
        for size in range(n+1):
            for choice in combinations(range(1,1<<n),size):
                key = tuple(closure(choice))
                bases.setdefault(key,list(choice))
        for D in bases.values():
            for N in bases.values():
                if len(D)+len(N)!=n-1 or any(not quiet(D,u) for u in N):
                    continue
                for A in permutations(range(1,1<<n),n):
                    if len(closure(A))==1<<n:
                        yield [n,D,N,list(A)]


def diagnose(program,period):
    counts = Counter()
    examples = {}
    for problem in tiny():
        n,D,N,A = problem
        recipe = represent(problem,program,period)
        initial = recipe.incumbent
        raw = combine(A,initial)
        options = []
        proposed = set(interpret(program,n,dict(D=D,N=N,A=A)))
        for mask in range(1<<len(A)):
            row = combine(A,mask)
            if all(parity(row,x)==parity(raw,x) for x in range(1<<n) if quiet(D,x)):
                options.append((mask.bit_count(),row.bit_count(),row,mask))
        cost,_,row,best = min(options)
        least = min(y for x,y,z,m in options)
        on_raw = min(x for x,y,z,m in options if y==least)
        on_basis = min(x for x,y,z,m in options if z in proposed)
        a,b = [f(recipe,1000)[1] for f in (translated,tabulate)]
        check(a==b and a.bit_count()==cost and best,"Minimum failed")
        counts.update(cases=1,initial=initial.bit_count(),minimum=cost,
                      overpaid=int(initial.bit_count()>cost),raw_gap=int(on_raw>cost),
                      basis_gap=int(on_basis>cost),ordered_basis=on_basis,raw_policy=on_raw)
        flags = ["basis" if on_basis>cost else "basis_ok",
                 "raw" if on_raw>cost else "raw_ok"]
        if initial.bit_count()>cost:
            key = "_".join(flags)
            counts[key] += 1
            examples.setdefault(key,dict(problem=problem,mask=initial,best=best,
                billed=initial.bit_count(),minimum=cost,basis=on_basis,min_raw=on_raw,
                difference=raw^row))
    return dict(counts=dict(counts),examples=examples)


def random_case(r,b,seed):
    rng = Random(seed)
    n = r+2
    # Two detector coordinates and r more bits. Hide all coordinates
    # using elementary row operations, including every tap and the target.
    basis = [1<<j for j in range(n)]
    for _ in range(6*n):
        i,j = rng.sample(range(n),2)
        basis[i] ^= basis[j]
    D = basis[:2]
    A = [z^combine(D,rng.randrange(4)) for z in basis[2:]]
    A.extend(rng.randrange(1,1<<n) for _ in range(b))
    rng.shuffle(A)
    x = combine(basis[2:],rng.randrange(1,1<<r))
    N = dual(D+[x],n)
    return [n,D,N,A]


def learn(program,period):
    models = [list(grammar()),list(grammar())]
    stats = Counter()
    data = []
    for r in range(1,8):
        for b in range(0,8):
            raw = random_case(r,b,911713+r*41+b)
            recipe = represent(raw,program,period)
            runs = [solver(recipe,1<<16) for solver in (translated,tabulate)]
            check(runs[0][1] and runs[0][1]==runs[1][1],"Exact searches disagree")
            for k,(count,mask) in enumerate(runs):
                stats[("changes","responses")[k]] += count
                models[k] = [t for t in models[k] if evaluate(t,recipe.dimensions)==count]
            data.append(dict(shape=recipe.dimensions,bills=[v for v,_ in runs],
                             survivors=list(map(len,models))))
    check(all(models),"Language inadequate")
    return dict(log=data,models=models,grammar=len(list(grammar())),training=dict(stats))
