"""Construct a lower bound from disjoint regions of possible separating questions.

FRAME: bridge
CONSTRUCTION INPUTS: live worlds and unused error credits, learned partial sensor evaluations
VERIFICATION INPUTS: independent truth functions, complete forecasts and a separation bound
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds
"""
from itertools import product
from evidence import check
from build_query import extend,live


def projections(m):
    # First small target with maximal remaining error allowance.
    center = next((i for i,a in enumerate(m.start) if a&m.small),None)
    if center is None:
        return None
    bits = m.start[center]&m.small
    j = (bits&-bits).bit_length()-1
    s = m.names[j//4]
    active,rest = [],0
    for i,col in enumerate(m.incidence):
        if s>>i&1:
            active.append(col)
        else:
            rest |= col
    check(1<=len(active)<=2,'Nonlocal anchor')
    # If the rival is not forced to agree with the center then
    # include this entire cylinder as a possible disagreement.
    cells = []
    for choice in product((0,1),repeat=len(active)):
        features = (0,0,0,0)
        for x,z in zip(active,choice,strict=True):
            features = extend(features,x,z)
        no,yes = m.votes(features,rest)
        check(((no^yes)>>j)&1,'Ambiguous anchor')
        agrees = yes if (yes>>j)&1 else no
        cells.append(live(m.start)&~agrees)
    return [s,j%4,2-center],cells


def pack(m):
    result = projections(m)
    if not result:
        return None
    center,cells = result
    groups = {}
    for index,mask in enumerate(m.start):
        while mask:
            j = (mask&-mask).bit_length()-1
            mask &= mask-1
            s = m.names[j//4]
            if s==center[0]:
                continue
            label = s if s.bit_count()<=2 else 0
            region = sum(((x>>j)&1)<<i for i,x in enumerate(cells))
            if region:
                groups.setdefault(label,{})[region] = [s,j%4,2-index,region]
    # Keep at most one representative per required output. Work in
    # the at most 16 subsets of the 4 projection cells, regardless
    # of the size of the full query space.
    best = {0:[]}
    attempts = 0
    for group in groups.values():
        previous = list(best.items())
        for region,world in group.items():
            for used,chosen in previous:
                attempts += 1
                if used&region or len(best.get(used|region,()))>len(chosen):
                    continue
                best[used|region] = chosen+[world]
    rivals = max(best.values(),key=len)
    return dict(center=center,rivals=rivals,lower=center[2]+len(rivals) if rivals else 0,
                cells=len(cells),tried=attempts,states=len(best))


def diagnose(m,k):
    if not m.small or m.answer(m.start) or m.price(m.start,k)>1<<k:
        return None
    proof = pack(m)
    return proof if proof['lower']>k else None
