"""Bound the best possible predictor and convert unresolved decisions to scans.

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_marquetry.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software
"""
from collections import defaultdict
from fractions import Fraction as F
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning,linprog

MODES = ('live','direct','coverage','fixed')
BITS = range(8)
LOW = [m for m in range(256) if m.bit_count()<=2]
TRI = [m for m in range(256) if m.bit_count()==3]
PREFIXES = [(i,j,k) for i in BITS for j in BITS for k in BITS if i!=j and i!=k]
SCANS = [q for q in PREFIXES if q[1]<q[2]]
FIXED = [(i+a,j+a,k+a) for a in (0,4) for i,j,k in ((0,1,2),(3,0,1),(2,1,3))]
COVER = {q:frozenset(t for t in TRI if t>>i&1 and ((t>>j|t>>k)&1))
         for q in SCANS for i,j,k in [q]}
assert len(PREFIXES)==392 and set.union(set(),*(COVER[q] for q in FIXED))==set(TRI)


def paths(i,j,k):
    return tuple(((1<<i)|(1<<r),(a<<i)|(b<<r)) for a,r in enumerate((j,k)) for b in range(2))


PATH = {q:paths(*q) for q in PREFIXES}
CELLS = sorted(set(p for seq in PATH.values() for p in seq))
MATRIX = (np.arange(256)[:,None]&np.arange(256))==np.arange(256)[:,None]


def moments(mass):
    v = list(mass)
    for j in BITS:
        for m in range(256):
            if not m>>j&1:
                v[m] += v[m|1<<j]
    return {m:v[m] for m in LOW+TRI}


# Exact signed inclusion-exclusion for a prescribed binary pattern b.
FORMS = {(m,b):[(s,(-1)**(s^b).bit_count()) for s in range(m+1) if s&m==s and s&b==b]
         for m in LOW+TRI for b in range(m+1) if m&b==b}


def mass(table,m,b):
    return sum(table[s]*a for s,a in FORMS[m,b])


def error(n,p):
    assert 0<=p<=n
    return F(p*(n-p),n) if n else F(0)


def options(total,observed):
    # Triple cell counts are intercept + sign * missing moment.
    edges = {}
    for m in TRI:
        if m in observed:
            edges[m] = (observed[m],)
            continue
        lo,hi = 0,total[m]
        for b in range(m+1):
            if b&m!=b:
                continue
            terms = FORMS[m,b]
            value = sum(observed[s]*a for s,a in terms[:-1])
            size = mass(total,m,b)
            if terms[-1][1]==1:
                lo,hi = max(lo,-value),min(hi,size-value)
            else:
                lo,hi = max(lo,value-size),min(hi,value)
        assert lo<=hi
        edges[m] = (lo,) if lo==hi else (lo,hi)
    result = {}
    for m,b in CELLS:
        n,p = mass(total,m,b),mass(observed,m,b)
        result[m,b] = {-1:(error(n,p),)}
        for i in BITS:
            if m>>i&1:
                continue
            u,v = m|1<<i,b|1<<i
            a = mass(total,u,v)
            terms = FORMS[u,v]
            intercept = sum(observed[s]*c for s,c in terms[:-1])
            prices = []
            for z in edges[u]:
                r = intercept+terms[-1][1]*z
                prices.append(error(a,r)+error(n-a,p-r))
            result[m,b][i] = tuple(prices)
    return result,{m:v[0] for m,v in edges.items() if len(v)==1}


def minimum(prices):
    return min((sum(prices[s] for s in path),q) for q,path in PATH.items())


def optimum(total,laws):
    tables = [options(total,w)[0] for w in laws]
    return minimum({s:min(sum(t[s][j][0] for t in tables) for j in tables[0][s]) for s in CELLS})[0]


def forecast(total,known,q,best):
    out = []
    for m,b in PATH[q]:
        j = best[m,b]
        rates = []
        for bit in range(2):
            u,v = (m,b) if j==-1 else (m|1<<j,b|bit<<j)
            rates.append(str(F(mass(known,u,v),mass(total,u,v) or 1)))
        out.append([j,*rates])
    return dict(prefix=list(q),leaves=out)


def choose(total,known,mode):
    costs,forced = options(total,known)
    low,high,source,action = {},{},{},{}
    for s,row in costs.items():
        low[s],j = min((min(a),j) for j,a in row.items())
        high[s],action[s] = min((a[0],j) for j,a in row.items() if len(a)==1)
        if high[s]>low[s]:
            source[s] = s[0]|1<<j
    upper,fit = minimum(high)
    lower,probe = minimum(low)
    if upper==lower:
        return None,{},dict(price=str(upper),**forecast(total,known|forced,fit,action))
    assert upper>lower
    unseen = {q:COVER[q]-known.keys() for q in SCANS}
    weights = defaultdict(F)
    if mode=='fixed':
        q = next(q for q in FIXED if unseen[q])
    elif mode=='coverage':
        q = max(SCANS,key=lambda q:len(unseen[q]))
    elif mode=='direct':
        i,j,k = probe
        q = max((q for q in SCANS if q[0]==i and j in q[1:] and k in q[1:]),
                key=lambda q:len(unseen[q]))
    else:
        assert mode=='live'
        for path in PATH.values():
            threat = upper-sum(low[s] for s in path)
            if threat<=0:
                continue
            debts = [(source[s],high[s]-low[s]) for s in path if s in source]
            scale = threat/sum(d for _,d in debts)
            for t,d in debts:
                weights[t] += d*scale
        q = max(SCANS,key=lambda q:(sum(weights[t] for t in unseen[q]),len(unseen[q])))
    assert unseen[q]
    return q,weights,None


def add(known,law,q):
    return known|{m:law[m] for m in COVER[q]}


def twins(inventory,total,known,q,weight,previous):
    fresh = COVER[q]-known.keys()
    grant = previous if previous and fresh-COVER[previous] else None
    same = sorted(COVER[grant]-known.keys()) if grant else []
    focus = min(fresh-set(same),key=lambda m:(-weight[m],m))
    masks = sorted(known)
    a = MATRIX[masks].astype(float)
    z = np.zeros_like(a)
    twin = MATRIX[same].astype(float)
    eq = np.block([[a,z],[z,a],[twin,-twin]])
    rhs = [float(known[m]) for m in masks]*2+[0.]*len(same)
    target = MATRIX[focus].astype(float)
    result = dict(focus=focus,grant=list(grant) if grant else None,strict=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
        sol = linprog(np.r_[-target,target],A_eq=eq,b_eq=rhs,bounds=[(0,n) for n in inventory]*2,
                      method='highs-ds',options={'threads':1})
    if not sol.success:
        return dict(result,status='LP failure')
    banks = [[F(float(v)).limit_denominator(1000000) for v in bank] for bank in sol.x.reshape(2,256)]
    laws = [moments(b) for b in banks]
    if (any(not 0<=x<=n for b in banks for x,n in zip(b,inventory,strict=True))
        or any(w[m]!=known[m] for w in laws for m in masks)
        or any(laws[0][m]!=laws[1][m] for m in same)):
        return dict(result,status='inexact')
    if laws[0][focus]<=laws[1][focus]:
        return dict(result,status='no separation')
    independent = [optimum(total,[w]) for w in laws]
    common = optimum(total,laws)
    gap = common-sum(independent)
    assert gap>=0
    following = [choose(total,add(known,w,q),'live')[0] for w in laws]
    result.update(status='verified',strict=bool(gap),gap=str(gap),prices=list(map(str,independent)),
                  common=str(common),banks=[list(map(str,b)) for b in banks],
                  following=[list(p) if p else None for p in following])
    return result


def alternate(witness,current,known):
    if not current or not witness['strict']:
        return None
    for q in witness['following']:
        if q and COVER[tuple(q)]-known.keys()!=COVER[current]-known.keys():
            return tuple(q)
    return None


def plan(inventory,known,mode,acquire):
    total = moments(inventory)
    trace = []
    q,weights,final = choose(total,known,mode)
    previous = None
    while q:
        assert len(trace)<56
        witness = twins(inventory,total,known,q,weights,previous) if mode=='live' else None
        readings = acquire(q,witness)
        updated = add(known,readings,q)
        assert len(updated)>len(known)
        trace.append(dict(q=list(q),before=witness,reply={str(m):readings[m] for m in sorted(COVER[q])}))
        known = updated
        q,weights,final = choose(total,known,mode)
        if witness:
            previous = alternate(witness,q,known)
    return dict(trace=trace,decision=final)
