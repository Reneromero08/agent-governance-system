"""Find pairs hidden by a common phase, then use their coordinate differences.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from itertools import combinations,permutations
from collections import defaultdict
import numpy as np
from source66 import require
from school66 import need,count

ORDERS = [x for x in permutations(range(3)) if x!=(0,1,2)]


def sites(W,D):
    dim = max(max(w.bit_length() for w in W),1+max(map(max,D)))
    bits = (np.asarray(W,dtype=np.int64)[:,None]>>np.arange(dim))&1
    return np.stack((bits,-bits),axis=1).reshape(2*len(W),dim).astype(np.int8)


def signatures(bits,D,gains):
    return (bits[:,np.asarray(D)]@gains)%4


def detect(bits,D,gains,p,c,exhaustive=False):
    # Fix one common phase offset per pair. A bad pair with fewer
    # exceptional questions than blocks leaves a whole block constant.
    m,n = len(bits),len(D)
    limit = need(p,1,1)
    require(0<limit<=n,"number of blocks")
    raw = signatures(bits,D,gains)
    c["raw_slots"] += raw.size
    if exhaustive:
        candidates = ((i,j,b) for i,j in combinations(range(m),2) for b in range(4))
    else:
        # Every independent gain must agree with the same constant.
        require(p[2]==2,"index requires existential separation")
        may = set()
        for start in range(limit):
            part = raw[:,start::limit,:].reshape(m,-1)
            key = (part-part[:,:1])%4
            c["hash_slots"] += key.size
            buckets = defaultdict(list)
            for j,row in enumerate(key):
                peers = buckets[row.tobytes()]
                for i in peers:
                    c["proposed"] += 1
                    may.add((i,j,int((int(part[i,0])-int(part[j,0]))%4)))
                peers.append(j)
        candidates = sorted(may)
    result = []
    for i,j,b in candidates:
        cols = ((raw[i]-raw[j])%4!=b)
        h = int(cols.any(axis=1).sum()) if p[2]==2 else count(p,cols.tolist())
        c["pair_slots"] += 2*n
        if h<limit:
            result.append((i,j,b,limit-h))
    return result


def proposals(bits,D,gains,p,bad,used,c):
    # Compare changes in the projections on the failing pairs only.
    # Never rescore an entire population for each proposed permutation.
    ix = np.asarray(bad)
    delta = bits[ix[:,0]]-bits[ix[:,1]]
    b = ix[:,2]
    deficits = ix[:,3]
    z = delta[:,np.asarray(D)]
    old = ((z@gains)%4!=b[:,None,None]).any(axis=2)
    c["edits_scored"] += len(D)*len(ORDERS)
    c["projection_slots"] += 2*len(D)*len(bad)*(1+len(ORDERS))
    ranking = []
    for perm in ORDERS:
        step = ((z[:,:,perm]@gains)%4!=b[:,None,None]).any(axis=2)
        gain = step.astype(np.int16)-old
        priority = deficits@gain
        for j in np.flatnonzero(priority>0).tolist():
            if j in used:
                continue
            # Break ties by net gain on these pairs, then by the number
            # of pins that have to move. Recheck the entire menu later.
            moved = sum(x!=y for x,y in enumerate(perm))
            ranking.append((-int(priority[j]),-int(gain[:,j].sum()),moved,j,perm))
    return sorted(ranking)


def changed(D,j,perm):
    v = list(D)
    v[j] = tuple(D[j][i] for i in perm)
    return v


def propose(bits,D,gains,p,records,c,budget):
    current = list(D)
    bad = list(records)
    seen = set()
    edits = []
    while bad and len(edits)<budget:
        options = proposals(bits,current,gains,p,bad,seen,c)
        if not options:
            break
        _,_,_,j,perm = options[0]
        alt = changed(current,j,perm)
        future = detect(bits,alt,gains,p,c)
        # New pairs can appear even when the original pair was fixed.
        # Monotone descent is a heuristic. Keep the old menu if stalled.
        if sum(v[-1] for v in future)>=sum(v[-1] for v in bad):
            c["stalled"] += 1
            break
        edits.append([j,perm])
        seen.add(j)
        current,bad = alt,future
    return current,edits,bad


def random_edit(D,rng,k):
    v = list(D)
    for j in rng.sample(range(len(v)),k):
        v = changed(v,j,rng.choice(ORDERS))
    return v


def balance(D,k,c):
    # Strong cheap rival. Balance how often sites get odd weights.
    v = list(D)
    used = set()
    dim = 1+max(map(max,D))
    for _ in range(k):
        hist = np.bincount(np.asarray(v)[:,:2].ravel(),minlength=dim)
        offer = []
        for j,triple in enumerate(v):
            if j not in used:
                for a in (0,1):
                    c["incidence_offers"] += 1
                    offer.append((int(hist[triple[a]]-hist[triple[2]]),j,a))
        score,j,a = max(offer)
        if score<=0:
            break
        used.add(j)
        v = changed(v,j,(2,1,0) if a==0 else (0,2,1))
    return v
