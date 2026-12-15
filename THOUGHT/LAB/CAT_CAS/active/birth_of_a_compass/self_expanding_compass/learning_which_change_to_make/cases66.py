"""Generate named panels for the evaluator. Only W, D and k go to the policy.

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
from itertools import combinations
from random import Random
from source66 import require,digest,parent
import cases64 as families
from run65 import panels as old_panels

RESULT = "1fa308facafa3a3a191d245519995e12e4f883cf928b1bec50c92f6b2d6b554b"


def damaged(W,n,visible,seed,exclude=()):
    # Choose a low-weight public *possibility*, not the answer. Every
    # word and sign still has to be decoded. Restrict the deck so that
    # each question contains at most one of that word's active sites.
    rng = Random(seed)
    candidates = [w for w in W if w]
    small = min(w.bit_count() for w in candidates)
    target = rng.choice([w for w in candidates if w.bit_count()==small])
    blocked = set(exclude)
    for t in combinations(range(n),3):
        if sum((target>>x)&1 for x in t)>=2:
            blocked.add(sum(1<<x for x in t))
    D,draws = families.design(n,blocked,seed+50000)
    touch = [j for j,d in enumerate(D) if any(target>>x&1 for x in d)]
    rng.shuffle(touch)
    visible_set = set(touch[:visible])
    for j in touch:
        d = list(D[j])
        a, = [i for i,x in enumerate(d) if target>>x&1]
        b = rng.randrange(2) if j in visible_set else 2
        d[a],d[b] = d[b],d[a]
        D[j] = tuple(d)
    return D,dict(draws_deck=draws,touched=len(touch),visible=len(visible_set),
                  affected=small,excluded=len(blocked))


def groups():
    return [w for w in families.grouping() if w]


def panels():
    old,key = parent.fetch("results65")
    require(key==RESULT,"old study")
    for i,case in enumerate(old_panels()):
        if i in (53,82,94):
            row = old["rows"][i]
            require(digest(case)==row["public"],"old panel")
            name,W,D,k,c,_ = case
            yield "development",W,D,k,dict(c,old=i),row["arms"]["learn"][0]
        if i>=94:
            break
    for d,num in ((4,4),(5,1)):
        atlas = families.atlas(d)
        for j in range(num):
            W,D,c = families.present(atlas,d*d,66180000+d*100+j)
            yield "B"+str(d),W,D,2*d,c,None
    G = groups()
    for j in range(12):
        W,D,c = families.present(G,15,66213000+j)
        yield "linked",W,D,10,c,None
    for j in range(24):
        W,_,c = families.present(G,15,66214000+j)
        D,extra = damaged(W,15,j%3,66223000+j)
        yield "hiddenLink",W,D,10,dict(c,**extra),None
    graph = families.topology()
    for n in (20,21):
        for j in range(32):
            _,W,D,_,c,info = families.sparse(graph,n,11,6,66310000+n*100+j,66350000+n*100+j)
            yield "sparse",W,D,6,c,None
        for j in range(8):
            _,W,D,_,c,info = families.sparse(graph,n,11,6,66410000+n*100+j,66450000+n*100+j)
            D,extra = damaged(W,n,j%3,66490000+n*100+j,info[0])
            yield "hiddenNetwork",W,D,7,dict(c,**extra),None
    for j in range(6):
        W,_,c = families.present(families.atlas(4),16,66510000+j)
        D,extra = damaged(W,16,j%3,66520000+j)
        yield "hiddenMap",W,D,8,dict(c,**extra),None
    # Removing all active sites is a negative control for pin swaps.
    for j in range(4):
        W,D,c = families.present(G,15,66670000+j)
        yield "missing",W,[d for d in D if j not in d],10,c,None


def scale():
    for d in (4,5,6):
        W,D,c = families.present(families.atlas(d),d*d,66730000+d)
        yield d,"plain",W,D,c
        Q,extra = damaged(W,d*d,1,66760000+d)
        yield d,"masked",W,Q,dict(c,**extra)
