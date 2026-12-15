"""Carry both instrument settings per possible world until observations decide between them.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from collections import Counter
from itertools import product
import numpy as np


def capacity(code,n):
    a,b = code["rule"]
    seq = code["seeds"][:]
    for _ in range(2,n+1):
        seq.append([a*x+b*y for x,y in zip(seq[-1],seq[-2])])
    return seq


def gains(code,arm):
    a,b = code["base"],code["edit"]
    if arm in ("old","independent","uncalibrated"):
        return [a]
    if arm=="simple":
        return [a,[1,1,1]]
    if arm=="wide":
        return [a]+[list(x) for x in product(range(1,4),repeat=3) if list(x)!=a]
    return [a,b]


def build(W,deck,limit,code,arm="learn",strict=True,width=3):
    # Observation 1 is a reference. The solver never sees a planted
    # world, frame, raw complex data, policy outcomes, or grades.
    cost = Counter()
    trusted = arm in ("independent","uncalibrated")
    if arm=="greedy":
        width = 1
    economy = arm=="unpriced"
    bank = gains(code,arm)
    flip = np.array(code["flip"],dtype=np.int16)
    table = capacity(code,limit-1)
    H,K,L = len(W),len(deck),len(bank)
    def bound(r,paired):
        return table[r][int(strict) if paired and not economy else 2]
    if H>bound(limit-1,not trusted):
        return None,{"capacity":1}
    if H==1 and not strict:
        return [W[0],0],dict(cost)
    sites = np.array(deck)
    x = np.empty((H,K,3),dtype=np.int16)
    for t in range(3):
        x[:,:,t] = (np.array(W,dtype=np.int64)[:,None]>>sites[:,t])&1
    data = ((x@np.array(bank,dtype=np.int16).T)%4).transpose(0,2,1).reshape(H,L*K)
    cost.update(formed=H*K*L,site_terms=3*H*K*L,relative=H*K*L)
    # A collision on the entire table persists whichever reference
    # is bought. Schedules may further restrict this optimistic menu.
    seen = {}
    for i,line in enumerate((data-data[:,0,None])%4):
        positive = line.tobytes()
        inverse = flip[line].tobytes()
        key = positive if trusted else min(positive,inverse)
        cost["screen"] += K*L
        if key in seen or (not trusted and strict and positive==inverse):
            cost["alias"] += 1
            return None,dict(cost)
        seen[key] = i
    def hist(A):
        h,q = A.shape
        cost.update(labels=h*q,bins=q*4,ranked=q)
        return np.bincount((A+4*np.arange(q,dtype=np.int32)).ravel(),minlength=4*q).reshape(q,4)

    def visit(rows,orientation,path,ref):
        h,d = len(rows),len(path)
        paired = orientation is None
        cost["nodes"] += 1
        if h==1 and (not paired or not strict):
            return [W[rows[0]],0 if paired else int(orientation[0])]
        if d==limit or h>bound(limit-d,paired):
            return None
        if arm=="fixed" or (arm=="early" and d==1):
            start,end = K,2*K
        elif arm=="early":
            start,end = 0,K
        else:
            start,end = 0,L*K
        delta = (data[rows,start:end]-data[rows,ref,None])%4
        if paired:
            labels = np.minimum(delta,flip[delta])
        else:
            labels = np.where(orientation[:,None]==1,delta,flip[delta])
        buckets = hist(labels)
        rem = limit-d-1
        even,odd = bound(rem,paired),bound(rem,False)
        # Rank by worst fraction of remaining capacity. When an even
        # branch has no room, discard it unless empty.
        ceilings = np.array([even,odd,even,odd])
        okay = np.all(buckets<=ceilings,axis=1)
        scaled = buckets*np.array([odd,max(even,1),odd,max(even,1)])
        ranks = scaled.max(axis=1)*(h*h+1)+(buckets*buckets).sum(axis=1)
        for item in path:
            okay[item::K] = False
        options = np.flatnonzero(okay)
        if not len(options):
            return None
        order = np.argsort(ranks[options],kind="stable")[:width]
        for col in options[order]:
            j = int(col)
            m,q = divmod(j+start,K)
            part = labels[:,j]
            cost["attempts"] += 1
            children = {}
            for key in sorted(range(4),key=lambda k:-int(scaled[j,k])):
                if not buckets[j,key]:
                    continue
                keep = part==key
                side = None
                if not paired:
                    side = orientation[keep]
                elif flip[key]!=key:
                    side = np.where(delta[keep,j]==key,1,-1)
                sub = visit(rows[keep],side,path+[q],ref)
                if sub is None:
                    break
                children[str(key)] = sub
            else:
                return [q,bank[m],children]
        return None

    buckets = hist(data[:,:K])
    rank = buckets.max(axis=1)*(H**2+1)+(buckets*buckets).sum(axis=1)
    for j in np.argsort(rank,kind="stable")[:width]:
        ref = int(j)
        cost["anchors"] += 1
        initial = np.ones(H,dtype=np.int16) if trusted else None
        sub = visit(np.arange(H),initial,[ref],ref)
        if sub is not None:
            return [ref,bank[0],{"*":sub}],dict(cost)
    return None,dict(cost)
