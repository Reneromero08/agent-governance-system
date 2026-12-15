"""Construct a bounded tree using anonymous predicted phase differences.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter
from itertools import combinations
from random import Random
import numpy as np
from school63 import programs_list

BINARY = -1
# All variants see exactly the same ordered proposals in the same game.
# Normals are sorted for membership checks only.


def law(p):
    if p==BINARY:
        return (1,1,1), (0,)*4
    return programs_list[p]


def offset(p,j):
    bias = law(p)[1]
    return bias[j] if j<len(bias) else 0


def design(n,blocked,seed):
    rng = Random(seed)
    # A small reservoir of unordered questions, one randomized ordering
    # per triple. Reuse the table for all branches. Never enumerate all
    # candidate trees. Track separately the cost to obtain the reservoir.
    deck = []
    seen = set()
    attempts = 0
    target = min(4*n,n*(n-1)*(n-2)//6-len(blocked))
    if target<=0:
        raise ValueError("no legal probe")
    while len(deck)<target:
        attempts += 1
        q = tuple(rng.sample(range(n),3))
        key = sum(1<<i for i in q)
        if key not in seen and key not in blocked:
            deck.append(q)
            seen.add(key)
    return deck,attempts


def matrix(W,deck,p,c):
    sites = np.array(deck,dtype=np.int64)
    X = ((np.array(W,dtype=np.int64)[:,None,None]>>sites)&1)
    coeff = np.array(law(p)[0])
    c.update(formed=len(W)*len(deck),site_ops=3*len(W)*len(deck))
    return ((X@coeff)%(2 if p==BINARY else 4)).astype(np.int16)


def split_columns(values,alphabet,c):
    # All candidates simultaneously. Count simulated row labels, never
    # execute the hidden instrument to propose a question.
    h,k = values.shape
    packed = values+np.arange(k,dtype=np.int64)*alphabet
    counts = np.bincount(packed.ravel(),minlength=alphabet*k).reshape(k,alphabet)
    c.update(labels=h*k,bins=k*alphabet,options=k)
    return counts.max(axis=1), (counts*counts).sum(axis=1)


def index(W,deck,p,limit,choices=1):
    # The solver receives no actual replies, score, planted world or seed.
    c = Counter()
    binary = p==BINARY
    h,q = len(W),len(deck)
    if h>(2**limit if binary else 4**(limit-1)):
        return None,dict(bound=1)
    data = matrix(W,deck,p,c)
    def visit(rows,path,orient):
        c["nodes"] += 1
        d = len(path)
        if len(rows)==1:
            return [W[rows[0]]]
        if d==limit:
            return None
        if d and not binary:
            # For each possible world orient by its first noncollinear
            # axis. Any unanchored answer is reduced by reflection.
            diff = (4*(data[rows]-data[rows,path[0],None])+offset(p,d)-offset(p,0))%16
            labels = np.where(orient[:,None],(diff*orient[:,None])%16,np.minimum(diff,16-diff))
            alphabet = 16
        else:
            labels = data[rows]
            alphabet = 2 if binary else 4
        large,ss = split_columns(labels,alphabet,c)
        # Minimax size then collision count, ties use the random deck.
        ranks = large*(len(rows)**2+1)+ss
        if path:
            ranks[list(path)] = np.iinfo(ranks.dtype).max
        order = np.argsort(ranks,kind="stable")
        c["ranked"] += q
        cap = (2 if binary else 4)**(limit-d-1)
        for k in order[:choices]:
            j = int(k)
            if j in path:
                break
            if large[j]>cap:
                break
            c["tested"] += 1
            if not d and not binary:
                sub = visit(rows,[j],orient)
                if sub is not None:
                    return [j,{"0":sub}]
                continue
            part = labels[:,j]
            children = {}
            for z in sorted(np.unique(part).tolist(),key=lambda v:-int((part==v).sum())):
                keep = part==z
                next_s = orient[keep]
                if not binary and z not in (0,8):
                    next_s = np.where(next_s,next_s,np.where(diff[keep,j]==z,1,-1))
                child = visit(rows[keep],path+[j],next_s)
                if child is None:
                    break
                children[str(z)] = child
            else:
                return [j,children]
        return None
    tree = visit(np.arange(h),[],np.zeros(h,dtype=np.int16))
    return tree,dict(c)
