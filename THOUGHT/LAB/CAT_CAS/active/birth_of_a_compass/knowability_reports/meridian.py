"""Fit a local change of coordinates and audit every live decision.

FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from itertools import combinations
import numpy as np


def indices(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask ^= b


def transform(x, sign, axis):
    # The truth table supplies the sign of a reversible binary channel
    # separately for each value of the chosen reference measurement.
    return x ^ -((sign >> ((x >> axis) & 1)) & 1)


def line(rows, group, sign):
    """On a line, differences from an extreme form nested sets."""
    axis = (group & -group).bit_length()-1
    points = [transform(r,sign,axis)&group for r in rows]
    end = max(points,key=lambda x:(x^points[0]).bit_count())
    sets = sorted({x^end for x in points},key=int.bit_count)
    prev = 0
    cuts = []
    for x in sets:
        if prev & ~x:
            return None
        if x!=prev:
            cuts.append(x^prev)
        prev = x
    return axis,end,cuts,group^prev


def induce(lessons):
    scores = []
    for sign in range(4):
        failures = []
        for rows,m in lessons:
            if line(rows,(1<<m)-1,sign) is None:
                failures.append(m)
        scores.append(failures)
    rules = [i for i,s in enumerate(scores) if not s]
    # Complements have exactly the same metric. Keep ambiguity otherwise.
    if not rules or len({min(i,i^3) for i in rules})!=1:
        raise ValueError('no unique metric')
    return dict(signs=rules),scores


def columns(rows,m):
    # Transpose packed binary readings. No geometry is used here.
    width = (m+7)//8
    raw = b''.join(int(r).to_bytes(width,'little') for r in rows)
    a = np.frombuffer(raw,dtype='uint8').reshape(len(rows),width)
    b = np.unpackbits(a,axis=1,bitorder='little')[:,:m]
    return [int.from_bytes(v.tobytes(),'little')
            for v in np.packbits(b.T,axis=1,bitorder='little')]


def factors(rows,m,sign,single):
    all_bits = (1<<m)-1
    if single or line(rows,all_bits,sign) is not None:
        return [all_bits],0
    cols = columns(rows,m)
    def distance(pair):
        i,j = pair
        h = (cols[i]^cols[j]).bit_count()
        return min(h,len(rows)-h)
    owner = [1<<i for i in range(m)]
    rejected = set()
    for i,j in sorted(combinations(range(m),2),key=distance):
        if owner[i]==owner[j]:
            continue
        joined = owner[i] | owner[j]
        if joined in rejected:
            continue
        if line(rows,joined,sign) is None:
            rejected.add(joined)
        else:
            for k in indices(joined):
                owner[k] = joined
    return list(dict.fromkeys(owner)),len(rejected)


def interpolate(buy,i,sign,parts):
    """A query locates a row relative to a group of indistinguishable cuts."""
    result = 0
    for axis,end,cuts,constant in parts:
        flip = end ^ -((sign >> buy(i,axis)) & 1)
        left,right = 0,len(cuts)
        while left<right:
            mid = (left+right)//2
            j = next(indices(cuts[mid]))
            if buy(i,j) ^ ((flip>>j)&1):
                left = mid+1
            else:
                right = mid
        unresolved = constant
        for k,chunk in enumerate(cuts):
            if k==left or k+1==left:
                unresolved |= chunk
            else:
                result |= (flip ^ -int(k<left)) & chunk
        for j in indices(unresolved):
            result |= buy(i,j)<<j
    return result


def propose(buy,n,m,sign,frozen=False,single=False,omit=None):
    size = min(96,n//8)
    rows = [sum(buy(i,j)<<j for j in range(m)) for i in range(size)]
    groups,failures = factors(rows,m,sign,single)
    stages = []
    while len(rows)<n:
        start = len(rows)
        if start!=omit or not stages:
            frames = [line(rows,g,sign) for g in groups]
            if None in frames:
                return None,groups,failures,stages
        stop = n if frozen else min(2*start,n)
        stages.append([start,stop,[len(t[2]) for t in frames],start==omit])
        rows.extend(interpolate(buy,i,sign,frames) for i in range(start,stop))
    return rows,groups,failures,stages


def coordinates(rows,groups,sign):
    if rows is None:
        return []
    results = []
    for g in groups:
        view = line(rows,g,sign)
        if view is None:
            continue
        anchor,origin,_,_ = view
        scale = g.bit_count()
        results.append((g,[((r>>anchor)&1)*scale+
                           ((transform(r,sign,anchor)^origin)&g).bit_count() for r in rows]))
    return results


def tree(n,m,buy,proposed=None):
    masks = None if proposed is None else columns(proposed,m)
    # Every edge label for every reference on that branch is physically
    # measured. Guesses choose questions but never route a reference.
    nodes = []
    conflicts = []
    def build(S,depth):
        if S.bit_count()==1:
            return -S.bit_length()
        if depth>=64:
            raise ValueError('depth')
        order = range(m)
        if masks is not None:
            size = S.bit_count()
            order = sorted(order,key=lambda j:abs(size-2*(masks[j]&S).bit_count()))
        for j in order:
            one = sum(buy(i,j)<<i for i in indices(S))
            if masks is not None:
                mismatch = (one^masks[j]) & S
                if mismatch:
                    conflicts.append([j,mismatch])
                    masks[j] ^= mismatch
            if one and one!=S:
                slot = len(nodes)
                nodes.append(None)
                nodes[slot] = [j,build(S^one,depth+1),build(one,depth+1)]
                return slot
        raise ValueError('duplicate')
    build((1<<n)-1,0)
    return nodes,conflicts


def deploy(read,nodes):
    ptr = depth = 0
    while ptr>=0:
        j,zero,one = nodes[ptr]
        ptr = one if read(j) else zero
        depth += 1
    return -ptr-1,depth
