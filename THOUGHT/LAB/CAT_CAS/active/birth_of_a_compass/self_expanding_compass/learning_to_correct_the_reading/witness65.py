"""Exploratory audit of unsolved menus. No change to trials or their planned choices.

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
from collections import Counter
from itertools import combinations
import sys
import numpy as np
from source65 import require,fetch,seal,digest,hashes
from run65 import panels,frozen

RESULT = "1fa308facafa3a3a191d245519995e12e4f883cf928b1bec50c92f6b2d6b554b"


def closest(W,D):
    # Ask whether even the full legal menu could separate two messages.
    # A free common quarter-turn offset can absorb a constant difference.
    bits = (np.asarray(W)[:,None,None]>>np.asarray(D))&1
    count = bits@np.array([[1,2],[1,1],[2,2]])
    vals = np.stack((count,-count),axis=1).reshape(2*len(W),len(D),2).astype(np.int8)
    left,right = np.triu_indices(len(vals),k=1)
    best = (len(D)+1,)
    for begin in range(0,len(left),1024):
        x,y = left[begin:begin+1024],right[begin:begin+1024]
        diff = (vals[x]-vals[y])%4
        for shift in range(4):
            can = (diff[:,:,0]!=shift)|(diff[:,:,1]!=shift)
            costs = can.sum(axis=1)
            i = int(costs.argmin())
            item = (int(costs[i]),int(x[i]),int(y[i]),shift,np.flatnonzero(can[i]).tolist())
            best = min(best,item)
    return best,len(left)*len(D)*2


def confirm(W,D,item):
    # Scalar check for the selected two candidates. Recompute without
    # the matrix implementation. A common output path sees at most two
    # disagreements, even when the reader adapts the gains.
    d,i,j,b,idx = item
    def f(p,q,a):
        return (-1 if p%2 else 1)*sum(g*(W[p//2]>>s&1) for s,g in zip(q,a))
    changed = [t for t,q in enumerate(D) if any((f(i,q,a)-f(j,q,a))%4!=b
                                for a in ((1,1,2),(2,1,2)))]
    require(changed==idx and len(idx)==d,"witness")
    if d<=2:
        # Assign the first exceptional triple to one instrument and
        # the other to its rival. Each pays for at most one corruption.
        for t,q in enumerate(D):
            for a in ((1,1,2),(2,1,2)):
                x,y = f(i,q,a),f(j,q,a)+b
                dx = (y-x)%4 if idx[:1]==[t] else 0
                dy = (x-y)%4 if idx[1:]==[t] else 0
                require((x+dx-y-dy)%4==0,"common reading")
    return [[W[p//2],(-1 if p%2 else 1)] for p in (i,j)]


def audit(mode):
    data,key = fetch("results65")
    require(key==RESULT and data["sources"]==frozen(),"trial changed")
    rows = []
    summary = Counter()
    for case,row in zip(panels(),data["rows"],strict=True):
        name,W,D,k,c,arms = case
        require(digest(case)==row["public"],"family drift")
        if name not in ("linked","sparse","blind"):
            continue
        item,work = closest(W,D)
        pair = confirm(W,D,item)
        impossible = item[0]<=2
        anyplan = any(v[2] for v in row["arms"].values())
        solved = bool(row["arms"]["learn"][2])
        require(not (impossible and anyplan),"conflicting certificates")
        kind = ("pair" if impossible else "solved" if solved else
                "other" if anyplan else "volume" if len(W)*2*(4+3*k)>4**k else "open")
        summary[name+"_"+kind] += 1
        rows.append(dict(i=row["i"],kind=kind,closest=item,pair=pair,work=work))
        if name!="blind":
            print(row["i"],name,item[0],kind,pair if impossible else "",flush=True)
    print(dict(summary))
    seal("witness65",dict(results=key,source=hashes("witness65.py"),summary=summary,rows=rows),mode)


if __name__=="__main__":
    audit(sys.argv[1])
