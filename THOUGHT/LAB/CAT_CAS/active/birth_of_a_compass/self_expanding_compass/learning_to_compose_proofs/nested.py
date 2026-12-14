"""Exact independent coverage of subspaces containing the embedded parent.

FRAME: calibration
CONSTRUCTION INPUTS: six inherited basis rows
VERIFICATION INPUTS: minimal dependence by rank, all lifts, coordinate actions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from itertools import permutations
from collections import Counter
from boolean_tables import solve, check_tables
from lift_fifth import inherited, span, columns
from relations import parts, pack_word, basis, need


def rref(vectors):
    out = []
    for v in vectors:
        for x in out:
            v = min(v, x^v)
        need(v>0,"row rank")
        out = sorted([min(x,x^v) for x in out]+[v],reverse=True)
    return tuple(out)


def obstruction(w):
    p = parts(w,5)
    return sum(x!=0 for x in p)==len(basis(p))+1


def all_lifts(start):
    # Lowest binary representatives are linear, since they clear all
    # pivots. Every higher space has a unique least next representative.
    # y and y+x are both required in the current domain before extending.
    k = span(start)
    piv = {x.bit_length()-1 for x in rref(start)}
    reps = span([1<<i for i in range(25) if i not in piv])
    need(len(k)*len(reps)==1<<25 and not any(map(obstruction,k)),"bad start")
    pool = {x for x in reps[1:] if all(not obstruction(x^y) for y in k)}
    stats = Counter()
    best = []
    depth = -1

    def visit(chosen,remaining):
        nonlocal depth
        n = len(chosen)
        stats[n] += 1
        if n>depth:
            best.clear()
            depth = n
        if n==depth:
            best.append(chosen)
        for x in sorted(remaining):
            child = {y for y in remaining if x < y < (x^y) and (x^y) in remaining}
            visit(chosen+[x],child)

    visit([],pool)
    return [stats[i] for i in range(depth+1)],best


def automorphisms(start):
    space = set(span(start))
    labels = [parts(x,5) for x in start]
    images = [set(parts(x,5)[j] for x in space) for j in range(5)]
    perms = [p for p in permutations(range(5)) if
             all(len(images[i])==len(images[j]) for i,j in enumerate(p))]
    # All input changes on the old four-dimensional hyperplane.
    def changes(seq):
        if len(seq)==16:
            yield seq
            return
        for x in range(1,16):
            if x not in seq:
                yield from changes(seq+[x^y for y in seq])
    for m in changes([0]):
        if not any({m[x] for x in images[p[0]]}==images[0] for p in perms):
            continue
        for p in perms:
            if not all({m[x] for x in images[p[i]]}==images[i] for i in range(5)):
                continue
            if all(pack_word([m[row[j]] for j in p],5) in space for row in labels):
                # A free shift of the fifth basis vector completes the
                # change of variables without changing the old geometry.
                for last in range(16,32):
                    yield p+(5,), m+[last^x for x in m]


def classify(start,best):
    transforms = list(automorphisms(start))
    all_spaces = {rref(start+bs):bs for bs in best}
    need(len(all_spaces)==len(best) and transforms, "bad quotient")
    remaining = set(all_spaces)
    classes = []
    while remaining:
        rep = min(remaining)
        add = all_spaces[rep]
        labels = [parts(x,5) for x in add]
        orbit = set()
        for p,m in transforms:
            moved = [pack_word([m[row[j]] for j in p],5) for row in labels]
            orbit.add(rref(start+moved))
        need(rep in orbit and orbit <= remaining,"uncovered or duplicate image")
        remaining.difference_update(orbit)
        ranks = sorted(len(basis([parts(x,5)[j] for x in rep])) for j in range(6))
        classes.append(dict(size=len(orbit), extra=add, profile=ranks))
    return len(transforms),classes


def check_nested(greedy):
    start = inherited()
    counts,best = all_lifts(start)
    s = 25-len(start)-len(best[0])
    need(rref(greedy) in {rref(start+extra) for extra in best},"greedy outside best")
    print("all extensions",counts,flush=True)
    size,classes = classify(start,best)
    print("symmetries",size,"classes",[a["size"] for a in classes],flush=True)
    for c in classes:
        cols = columns(span(start+c["extra"]),5)
        sol = solve(cols,5,s,5)
        c["check"] = check_tables(cols,5,s,sol["polys"]) if sol is not None else None
        c["polynomials"] = sol["polys"] if sol else None
    print("verified orbits",sum(c["check"] is not None for c in classes),flush=True)
    return dict(counts=counts, minimum=s, transformations=size, classes=classes)
