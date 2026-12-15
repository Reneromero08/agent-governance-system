"""Independent physical alphabet and exhaustive counterfactual replay.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from cmath import phase,exp
from itertools import product
from math import tau
import numpy as np
from source65 import require,digest


def alphabet():
    # Rebuild the sensor from the phase law, without either planner's
    # symbols. Verify every possible combination before tabulating it.
    lut = np.empty((2,5,4,6,4),dtype=np.int8)
    checked = 0
    margin = 1.0
    for h,a,j,b,m in product((1,-1),range(5),range(4),range(6),range(4)):
        observed = set()
        for hand,err in product((1,-1),(-0.45,0,0.45)):
            u = exp(1j*(0.13*checked+0.17))
            ref = u*exp(1j*tau*(hand*(4*(a+j)+h)+err)/16)
            probe = u*exp(1j*tau*(hand*4*(b+m)-err)/16)
            tick = abs(phase(probe*ref.conjugate()))*16/tau
            bucket = int(tick//2)
            require(0<=bucket<=3,"on boundary")
            margin = min(margin,1-abs(tick-(2*bucket+1)))
            observed.add((0,1,3,2)[bucket])
            checked += 1
        require(len(observed)==1,"frame disagreement")
        lut[int(h<0),a,j,b,m] = observed.pop()
    require(margin>0.0999,"margin")
    return lut,dict(combinations=lut.size,rotations=checked,margin_milliticks=round(margin*1000),
                    digest=digest(lut.tolist()))


def verify_tree(tree,deck,k,anchor,m,layout):
    n = len(deck)
    require(0<=anchor<n and len({tuple(sorted(d)) for d in deck})==n and
            all(len(set(d))==len(d)==3 for d in deck),"deck")
    stack = [(1,0,1<<anchor)]
    visited = set()
    while stack:
        i,t,used = stack.pop()
        if i<=0:
            require(-m<=i<=0,"label")
            continue
        require(i<len(tree) and i not in visited and t<k,"not a tree")
        visited.add(i)
        j = int(tree[i,0])
        bit = 1<<(j%n)
        require(0<=j<2*n and not used&bit,"illegal reuse")
        expected = [None,0,1,int(t==0),int(t%2==0)][layout]
        require(expected is None or expected==j//n,"gain schedule")
        stack.extend((int(x),t+1,used|bit) for x in tree[i,1:])
    require(len(visited)==len(tree)-1,"orphan")


def locate(tree,raw,anchor):
    # Derive a locator from the reader's own terminal predictions and
    # observed replies. No injected fault or experiment label is passed.
    parents = np.zeros(len(tree),dtype=np.int32)
    replies = np.zeros(len(tree),dtype=np.int8)
    p,y = np.nonzero(tree[:,1:]>0)
    kids = tree[p,1+y]
    parents[kids],replies[kids] = p,y
    i,v = np.nonzero(tree[:,1:]<0)
    labels = -1-tree[i,1+v]
    world = labels//2
    sign = 1-2*(labels%2)
    positions = np.zeros((len(tree),4),dtype=np.int16)
    magnitudes = np.zeros_like(positions)
    indices = np.arange(len(labels))
    depth = np.zeros_like(labels)
    mismatch = np.zeros_like(labels)
    back = np.zeros_like(labels)
    delta = np.zeros_like(labels)
    pos,obs = i.copy(),v.copy()
    steps = 0
    while len(indices):
        steps += 1
        depth[indices] += 1
        w = world[indices]
        d = (sign[indices]*obs+raw[w,anchor]-raw[w,tree[pos,0]])%4
        nonzero = d!=0
        wrong = indices[nonzero]
        require(((delta[wrong]==0)|(delta[wrong]==d[nonzero])).all(),"incompatible faults")
        mismatch[wrong] += 1
        back[wrong] = steps
        delta[wrong] = d[nonzero]
        keep = pos!=1
        indices,pos = indices[keep],pos[keep]
        obs,pos = replies[pos],parents[pos]
    require((depth>=2).all() and ((mismatch<=1)|(mismatch==depth)).all(),"fault ambiguity")
    positions[i,v] = np.where(mismatch==0,-1,np.where(mismatch==1,depth+1-back,0))
    magnitudes[i,v] = np.where(mismatch==depth,(-delta)%4,delta)
    return positions,magnitudes,len(labels),int(depth.sum())


def replay(lut,W,deck,k,anchor,tree,layout,mode):
    # Read bits independently of the solver. Row pairs correspond to
    # h=+1,-1. A late fault beyond an early stop duplicates the clean
    # path, so check those too but do not bill them as distinct paths.
    n = len(deck)
    m = 2*len(W)
    if mode!="stale":
        verify_tree(tree,deck,k,anchor,m,layout)
    physical = []
    for w in W:
        row = []
        for gain in (1,2):
            for x,y,z in deck:
                row.append(gain*((w>>x)&1)+((w>>y)&1)+2*((w>>z)&1))
        physical.append(row)
    raw = np.asarray(physical,dtype=np.int8)
    cases = [(-1,0)]+list(product(range(0 if mode=="full" else 1,k+1),(1,2,3)))
    if mode=="stale":
        cases = [(0,i) for i in range(1,4)]
    ids = np.repeat(np.arange(m,dtype=np.int32),len(cases))
    when,shift = np.tile(np.array(cases,dtype=np.int8),(m,1)).T
    pos = np.ones(len(ids),dtype=np.int32)
    edits = np.zeros(len(ids),dtype=np.int8)
    counts = dict(padded=len(ids),events=0,steps=0,contacts=0,clean=0,clean_contacts=0,
                  changed=0,anchor=0,later=0,correct=0,wrong=0,refused=0,max_depth=0)
    if mode!="stale":
        which,amount,leaves,comparisons = locate(tree,raw,anchor)
        counts.update(located=0,leaves=leaves,diagnostic_comparisons=comparisons)
    reached = np.zeros(len(tree),dtype=bool)
    for t in range(k+1):
        if not len(pos):
            break
        active = pos>0
        stop = ~active & (when<=t)
        answer = pos[stop]
        got = int(stop.sum())
        refused = int((answer==0).sum())
        right = int((answer==-1-ids[stop]).sum())
        if mode!="stale":
            require((pos[~active]==-1-ids[~active]).all(),"incorrect recovery")
            if got:
                require(t>=2 and (which[prior[stop],y[stop]]==when[stop]).all() and
                        (amount[prior[stop],y[stop]]==shift[stop]).all(),"fault location")
                counts["located"] += got
        if got:
            counts["max_depth"] = t+1
        counts["events"] += got
        counts["correct"] += right
        counts["wrong"] += got-refused-right
        counts["refused"] += refused
        counts["contacts"] += got*(t+1)
        counts["changed"] += int(edits[stop].sum())
        counts["clean"] += int((when[stop]<0).sum())
        counts["clean_contacts"] += int((when[stop]<0).sum())*(t+1)
        counts["anchor"] += int((when[stop]==0).sum())
        counts["later"] += int((when[stop]>0).sum())
        if not active.any():
            break
        require(t<k,"overrun")
        ids,when,shift,pos,edits = (x[active] for x in (ids,when,shift,pos,edits))
        reached[pos] = True
        action = tree[pos,0]
        edits += action>=n
        raw0 = raw[ids//2,anchor]
        data = raw[ids//2,action]
        y = lut[ids%2,raw0,shift*(when==0),data,shift*(when==t+1)]
        prior,pos = pos,tree[pos,1+y]
        counts["steps"] += len(ids)
    if mode!="stale":
        require(reached[1:].all() and counts["clean"]==m and
                counts["located"]==counts["events"]==counts["leaves"] and
                counts["later"]==3*(counts["clean_contacts"]-m) and
                counts["anchor"]==3*m*(mode=="full"),"coverage")
    else:
        require(counts["events"]==3*m,"stale coverage")
    return counts
