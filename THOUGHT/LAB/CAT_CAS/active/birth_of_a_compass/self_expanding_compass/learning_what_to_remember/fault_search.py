"""Search conditional probe trees using only the two recovered device tables.

FRAME: bridge
CONSTRUCTION INPUTS: learned device tables, unknown support and one-error rule
VERIFICATION INPUTS: separate symbolic leaf checker and exhaustive metered error injection
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
"""
from functools import lru_cache
from evidence import check
from sensor_program import predicted,indices


def possible(n,laws):
    # The sensors agree on singleton worlds. Keep one copy.
    return sorted(((s,d) for s in range(1,1<<n) for d in laws
                   if s.bit_count()!=1 or d==laws[0]),key=lambda r:r[0].bit_count())


def construct(n,laws,budget):
    worlds = possible(n,laws)
    count = len(worlds)
    all_rows = (1<<count)-1
    small = (1<<(n*n))-1
    check(sum(s.bit_count()<=2 for s,_ in worlds)==n*n,'Wrong classification')
    larger = all_rows^small
    qs = range(1,(1<<n)-1)
    ones = {q:sum(predicted(d,s,q)<<i for i,(s,d) in enumerate(worlds)) for q in qs}
    work = [0,0,0,0]
    def volume(clean,past,t):
        # Distinct small worlds need disjoint leaves, including
        # different devices on the same pair by the collision lemma.
        weight = (1+t)*(clean&small).bit_count()+(past&small).bit_count()
        return weight+(1+t if clean&larger else int(bool(past&larger)))

    @lru_cache(maxsize=131072)
    def solve(clean,past,unused,t):
        work[0] += 1
        live = clean|past
        if not live&small:
            return 0
        if live.bit_count()==1:
            return worlds[live.bit_length()-1][0]
        if not t or volume(clean,past,t)>1<<t:
            return None
        plans = []
        for q in indices(unused):
            work[1] += 1
            ok = ones[q]
            a = clean&~ok,(past&~ok)|(clean&ok)
            b = clean&ok,(past&ok)|(clean&~ok)
            if (clean,past) in (a,b):
                continue
            wa,wb = volume(*a,t-1),volume(*b,t-1)
            if max(wa,wb)>1<<(t-1):
                work[2] += 1
                continue
            worst = max((t*c.bit_count()+d.bit_count()) for c,d in (a,b))
            plans.append((max(wa,wb),worst,q,a,b,wa,wb))
        for _,_,q,a,b,wa,wb in sorted(plans):
            work[3] += 1
            first,second = (a,b) if wa>=wb else (b,a)
            left = solve(*first,unused^(1<<q),t-1)
            if left is None:
                continue
            right = solve(*second,unused^(1<<q),t-1)
            if right is not None:
                return [q,left,right] if wa>=wb else [q,right,left]
        return None
    tree = solve(all_rows,0,sum(1<<q for q in qs),budget)
    stats = dict(steps=work,hits=solve.cache_info().hits,initial=volume(all_rows,0,budget))
    return tree,stats
