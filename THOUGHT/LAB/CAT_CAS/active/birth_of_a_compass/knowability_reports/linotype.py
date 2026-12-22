"""Recursive assembly from anonymous neighbor counts.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_linotype.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import Counter, defaultdict
from math import log2, fsum

import numpy as np

MODES = ('live', 'prior', 'length', 'surprise')


def sides(table):
    left, right = defaultdict(Counter), defaultdict(Counter)
    for (a,b),n in sorted(table.items()):
        left[b][a] = right[a][b] = n
    return left,right


def summary(d):
    m = sum(d.values())
    return (m,log2(m),log2(len(d)),fsum(v/m*log2(m/v) for v in d.values()),
            1-fsum((v/m)**2 for v in d.values()))


def features(stats,n):
    m,l,k,h,g = stats
    s = log2(m/n)
    return min(h,s),(1.,log2(n),l,k,h,g,s)


def update(fit,old,rules,new):
    # A neighboring joined type exposes its old symbol at the seam.
    x,y = [],[]
    prior = sides(old)
    after = sides(new)
    for token,(a,b) in rules.items():
        n = old[a,b]
        for side,parent in enumerate((a,b)):
            d = prior[side][parent]
            base,vector = features(summary(d),n)
            counts = Counter()
            for u,r in after[side][token].items():
                counts[rules.get(u,(u,u))[1-side]] += r
            assert sum(counts.values())==n
            m = sum(d.values())
            divergence = fsum(v/n*log2(v*m/(n*d[t])) for t,v in counts.items())
            x.append(vector)
            y.append(divergence-base)
    if not x:
        return fit
    z = np.asarray(x)
    return fit[0]+z.T@z,fit[1]+z.T@np.asarray(y)


def reset():
    return np.eye(7)*16,np.zeros(7)


def choose(table,fit,mode):
    assert mode in MODES
    beta = np.linalg.solve(*fit).tolist() if mode=='live' else [0.]*7
    l,r = [{k:summary(d) for k,d in s.items()} for s in sides(table)]
    adj = defaultdict(list)
    for (a,b),n in sorted(table.items()):
        if min(a,b)<0 or a==b:
            continue
        if mode=='length':
            weight = n
        elif mode=='surprise':
            weight = n*(log2(l[a][0]/n)+log2(r[b][0]/n))
        else:
            weight = 0.
            for stats in (l[a],r[b]):
                base,z = features(stats,n)
                weight += n*.5*max(0.,base+fsum(p*q for p,q in zip(beta,z)))
        # Compare integer nanounits to eliminate flip and ordering drift.
        w = round(round(weight,9)*10**9)
        adj[a].append((b,w,True))
        adj[b].append((a,w,False))
    order = sorted(adj,key=lambda t:(-sum(w for _,w,_ in adj[t]),t))
    left = set()
    for _ in range(8):
        stable = True
        for t in order:
            delta = sum(w if outgoing else -w for u,w,outgoing in adj[t]
                        if (u in left)!=outgoing)
            if (-delta if t in left else delta)>10:
                left.symmetric_difference_update([t])
                stable = False
        if stable:
            break
    return sorted(left)


def build(table,left,start):
    colors = set(left)
    pairs = sorted((a,b) for a,b in table if a in colors and b>=0 and b not in colors)
    return dict(enumerate(pairs,start))


def join(rows,rules):
    index = {pair:k for k,pair in rules.items()}
    output = []
    for row in rows:
        seq = []
        i = 0
        while i<len(row):
            new = index.get((row[i],row[i+1])) if i+1<len(row) else None
            seq.append(new if new is not None else row[i])
            i += 1+(new is not None)
        output.append(seq)
    return output


def edges(rows):
    return Counter((a,b) for r in rows for a,b in zip([-1]+r,r+[-1]))
