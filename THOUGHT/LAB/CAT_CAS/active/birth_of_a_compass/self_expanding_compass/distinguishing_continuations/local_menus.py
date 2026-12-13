"""Pilot on eight abstract signatures with four possible quotient maps. No device data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations
import numpy as np


def target(word,continuation):
    return (word&3)^(continuation if word&4 else 0)


def features(label):
    conflict = [(x,y) for x,y in combinations(range(8),2) if target(x,label)!=target(y,label)]
    ranks,left,right = [],[],[]
    for t in range(0,256,2):
        unresolved = [0,0]
        for i,(x,y) in enumerate(conflict):
            a,b = t>>x&1,t>>y&1
            if a==b:
                unresolved[a] |= 1<<i
        left.append(unresolved[0])
        right.append(unresolved[1])
        ranks.append(len(conflict)-(unresolved[0]|unresolved[1]).bit_count())
    return np.array(ranks),np.array(left),np.array(right)


def atlas():
    # First output fixed to zero modulo sign. The first column breaks
    # a tie for largest separation, the tails are otherwise unordered
    # when the first is maximal. Enumerate all orders to cover all ties.
    infos = [features(label) for label in range(4)]
    counts,example = Counter(),{}
    b,c = np.indices((127,127)).reshape(2,-1)+1
    for a in range(1,128):
        ok = (b!=a)&(c!=a)&(b!=c)
        x,y = b[ok],c[ok]
        tags = np.zeros(len(x),dtype=np.int32)
        for i,(rank,left,right) in enumerate(infos):
            h = np.where((rank[a]>=rank[x])&(rank[a]>=rank[y]),a,
                         np.where(rank[x]>=rank[y],x,y))
            missing = left|right
            waiting = np.ones(len(x),dtype=bool)
            for mask in (left[h],right[h]):
                waiting &= ((mask&missing[a])==0)|((mask&missing[x])==0)|((mask&missing[y])==0)
            fixed = ((missing[a]&missing[x])==0)|((missing[a]&missing[y])==0)|(
                      (missing[x]&missing[y])==0)
            tags |= ((2*waiting+fixed)<<(2*i)).astype(np.int32)
        keys,first,hist = np.unique(tags,return_index=True,return_counts=True)
        for k,j,n in zip(keys.tolist(),first.tolist(),hist.tolist(),strict=True):
            profile = tuple(k>>(2*i)&3 for i in range(4))
            example.setdefault(profile,(2*a,2*int(x[j]),2*int(y[j])))
            counts[profile] += n
    return counts,example


if __name__=="__main__":
    counts,example = atlas()
    print("Total",sum(counts.values()),"profiles",len(example))
    print(Counter(tuple(sorted(p)) for p in example))
    for key in sorted(example):
        print(key,counts[key],example[key])
