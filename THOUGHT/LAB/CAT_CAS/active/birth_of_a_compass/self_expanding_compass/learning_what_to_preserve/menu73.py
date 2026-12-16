"""Generate repairs without reading scores. Only sampled pairs reach the ranker.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from itertools import combinations
from random import Random
import numpy as np

from induce73 import proposals
from matrix73 import deficits,mask,bits

TRIALS = 10
MODES = ("learned","swap","blind")
RACK = tuple(range(12,18))


def options(U,mode,rule):
    grid = U.world["grid"]
    salt = U.world["salt"]
    if mode=="swap":
        rng = Random(salt)
        deck = list(combinations(U.id,2))
        rng.shuffle(deck)
        out = []
        for i,j in deck[:TRIALS]:
            v = list(U.id)
            v[i],v[j] = v[j],v[i]
            out.append(tuple(v))
        return out+[None]*(TRIALS-len(out)),len(deck)
    # Erasing the learned relation preserves the construction procedure.
    return proposals(grid,rule if mode=="learned" else 0,salt,TRIALS)


def preview(U,pi,addresses):
    # The only candidate comparisons exposed before the choice.
    q = U.q
    I,D,J,E = np.array(addresses,dtype=np.int32).T
    x = np.array(U.world["task"]["x"],dtype=np.int32)
    z = U.z[list(pi)]
    flags,a,b,c = np.array(U.bank,dtype=np.int32).T
    def predict(idx,drift):
        rows = x[idx]
        t = U.t[(rows[:,a]*q+rows[:,b])*q+rows[:,c]]
        r = (t+drift[:,None])%q
        return np.where(flags,z[t]+U.g[t]*r,r)%q
    cols = predict(I,D)!=predict(J,E)
    return [mask(v) for v in cols.T]


def menu(U,mode,rule):
    # Candidate records contain a permutation, socket ids, edit prices,
    # and sampled failure, regression and slack masks. Score every wiring
    # on the sample. Keep two per table and edit distance, plus the old
    # emergency adapter if available.
    views = U.views(U.world["salt"])
    loc = [i for v in views for i in bits(v)]
    sample = [U.absolute(i) for i in loc]
    groups = []
    start = 0
    for v in views:
        n = v.bit_count()
        groups.append(((1<<n)-1)<<start)
        start += n
    two = sum((1<<j) for j,i in enumerate(loc) if (U.double>>i)&1)
    one = ((1<<start)-1)^two
    moves,work = options(U,mode,rule)
    rows = []
    use = 0
    origin = set(U.first)
    for pi in [U.id]+moves:
        if pi is None or not U.compatible(pi):
            continue
        use += 1
        cache = preview(U,pi,sample)
        groups_by_change = {}
        for w in U.arrays:
            if w==U.first and pi==U.id:
                continue
            cost = 6-len(origin.intersection(w))
            missed = deficits((cache[j] for j in w),one,two)
            groups_by_change.setdefault(cost,[]).append((missed.bit_count(),w,missed))
        for cost,rank in groups_by_change.items():
            for n,w,missed in sorted(rank)[:2]:
                rows.append((pi,w,int(pi!=U.id),cost,*[v&missed for v in groups]))
        if U.world["fallback"]:
            missed = deficits((cache[j] for j in RACK),one,two)
            rows.append((pi,RACK,int(pi!=U.id),6,*[v&missed for v in groups]))
    Random(U.world["salt"]+1).shuffle(rows)
    return rows,dict(attempts=len(moves),distinct=sum(v is not None for v in moves),
                     safe=use-1,traces=len(sample),comparisons=use*len(sample)*len(U.bank),
                     extension_checks=work)


def policy_input(rows):
    # This projection removes all addresses and physical choices.
    return [list(v[2:]) for v in rows]
