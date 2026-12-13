"""Project learned cell equations onto observed input signatures and generate partial tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations
from random import Random

import numpy as np

from width_source import LAWS,cells,check,ident,inputs

MAX_ASSIGN = 13080
MAX_RANK = 1440
MODES = ("increasing","decreasing","shuffled")
PROGRAMS = [(mode,stop) for mode in MODES for stop in ("inferred","positive")]


def equations(w,laws):
    layout = cells(w)
    equal,zero = [],[]
    for j in laws:
        part,kind = LAWS[j]
        if kind=="constant":
            equal.extend((c[0],i) for c in layout[part] for i in c[1:])
        else:
            zero.extend(layout[part])
    return equal,zero


def reduce_rows(rows):
    # Sparse echelon form over F3. Variables stand for signs, not labels.
    pivots = {}
    for row in rows:
        live = {j:v%3 for j,v in row.items() if v%3}
        while live:
            j = min(live)
            val = live.pop(j)
            if j not in pivots:
                pivots[j] = {k:(-val*v)%3 for k,v in live.items()}
                break
            for k,v in pivots[j].items():
                coefficient = (live.get(k,0)+val*v)%3
                if coefficient:
                    live[k] = coefficient
                else:
                    live.pop(k,None)
    return pivots


def coordinates(sig,laws):
    # Merge exactly the row equalities (including duplicate input
    # strings) before projecting each zero-sum equation.
    equal,zero = laws
    rep = {x:x for x in sig}
    def root(x):
        while x!=rep[x]:
            rep[x] = rep[rep[x]]
            x = rep[x]
        return x
    for i,j in equal:
        rep[root(sig[i])] = root(sig[j])
    key = {}
    ids = [key.setdefault(root(x),len(key)) for x in sig]
    rows = [Counter(ids[i] for i in cell) for cell in zero]
    return ids,len(key),rows


def projected(sig,laws,rng,cap):
    ids,n,rows = coordinates(sig,laws)
    pivots = reduce_rows(rows)
    free = [i for i in range(n) if i not in pivots]
    if not free:
        return [],0,True
    # Homogeneous equations, nonzero signs only. Fix one free value
    # because globally complementing the table preserves every cut.
    size = 1 << (len(free)-1)
    if size<=cap:
        tags = range(size)
    else:
        tags = {}
        while len(tags)<cap:
            tags.setdefault(rng.randrange(size),None)
    order = sorted(pivots.items(),reverse=True)
    out = []
    for tag in tags:
        z = [0]*n
        z[free[0]] = 1
        for b,k in enumerate(free[1:]):
            z[k] = 1+(tag>>b&1)
        for k,coeff in order:
            z[k] = sum(v*z[t] for t,v in coeff.items())%3
            if not z[k]:
                break
        else:
            # Modular constraints are only a sieve. Reject spurious
            # solutions and trivial columns in ordinary arithmetic.
            if min(z)==max(z) or not all(sum(v*(3-2*z[t]) for t,v in row.items())==0 for row in rows):
                continue
            out.append(bytes(int(z[i]==z[ids[0]]) for i in ids))
    return out,len(tags),size<=cap


def supports(width,mode,seed):
    rng = Random(20000000+seed)
    batches = []
    for n in range(1,width+1):
        group = list(combinations(range(width),n))
        rng.shuffle(group)
        batches.append(group)
    if mode=="shuffled":
        merged = [s for group in batches for s in group]
        rng.shuffle(merged)
        return merged
    if mode=="decreasing":
        batches.reverse()
    return [s for group in batches for s in group]


def table(words,support,column):
    # Only the observed entries are defined. A caller with another
    # input string must defer, even when a diagram could fill the gap.
    indices = {}
    for x,y in zip(words,column,strict=True):
        code = sum((x>>i&1)<<j for j,i in enumerate(support))
        check(indices.setdefault(code,y)==y,"Unrealizable cut")
    return dict(support=list(support),table=sorted([k,v] for k,v in indices.items()))


def words_for(w):
    return [sum(int(b)<<i for i,b in enumerate(row)) for row in inputs(w).T]


def generate(w,seed,laws,mode,blind=False,stop=None):
    rng = Random(22000000+seed)
    words = words_for(w)
    eq = equations(w,laws)
    seen = set()
    catalogue = []
    log = []
    tried = 0
    support_order = supports(len(w.decks),mode,seed)
    emitted = 0
    for which,subset in enumerate(support_order):
        remaining = MAX_ASSIGN-tried
        if remaining==0 or len(catalogue)>=MAX_RANK:
            break
        mask = sum(1<<j for j in subset)
        sig = [x&mask for x in words]
        before = len(catalogue)
        if blind:
            count = min(remaining,2)
            candidates = []
            for _ in range(count):
                signs = {s:rng.randrange(2) for s in sorted(set(sig))}
                candidates.append(bytes(int(signs[s]==signs[sig[0]]) for s in sig))
            complete = False
        else:
            candidates,count,complete = projected(sig,eq,rng,remaining)
        tried += count
        for col in candidates:
            if col in seen or 0 not in col:
                continue
            if len(catalogue)==MAX_RANK:
                complete = False
                break
            seen.add(col)
            catalogue.append((subset,col))
        log.append((mask,count,len(catalogue)-before,int(complete)))
        last = which+1==len(support_order) or tried==MAX_ASSIGN or len(catalogue)==MAX_RANK
        changed = not last and mode!="shuffled" and len(support_order[which+1])!=len(subset)
        if stop and len(catalogue)>emitted and (last or changed or len(catalogue)-emitted>=64):
            if stop(catalogue[emitted:]):
                break
            emitted = len(catalogue)
    stats = dict(visited=len(log),attempted=tried,ranked=len(catalogue),
                 exhausted=bool(len(log)==2**len(w.decks)-1 and all(row[3] for row in log)),
                 truncated=sum(1-row[3] for row in log),order=ident(log))
    return words,catalogue,stats,log
