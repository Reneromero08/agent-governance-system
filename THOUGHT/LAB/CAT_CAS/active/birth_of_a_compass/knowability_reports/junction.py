"""Synthesize experiments from conflicting optimistic launch and outage plans.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_junction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache

from keystone import bits,compile_tree


def infer(log,q):
    for m,y in reversed(log):
        if (m&q==m if y else m&q==q):
            return y
    return None


def cheapest_many(prices,groups,n):
    # Encode the price followed by the mask, solve every list on one DAG.
    if 0 in groups:
        return [None]*len(prices)
    cover = [0]*n
    handles = []
    for g in sorted(groups,key=lambda x:(x.bit_count(),x)):
        if any(prev&g==prev for prev in handles):
            continue
        for bit in bits(g):
            cover[bit.bit_length()-1] |= 1<<len(handles)
        handles.append(g)
    fees = [[(p[i]<<n)+(1<<i) for p in prices] for i in range(n)]
    @lru_cache(maxsize=None)
    def solve(need):
        if not need:
            return [0]*len(prices)
        group = handles[(need&-need).bit_length()-1]
        best = None
        for b in bits(group):
            i = b.bit_length()-1
            tail = solve(need & ~cover[i])
            cand = [x+y for x,y in zip(fees[i],tail)]
            if best is None:
                best = cand
            else:
                for j,x in enumerate(cand):
                    if x<best[j]:
                        best[j] = x
        return best
    answer = solve((1<<len(handles))-1)
    solve.cache_clear()
    return [x&((1<<n)-1) for x in answer]


def frontier(prices,log):
    n = len(prices[0])
    full = (1<<n)-1
    launches = cheapest_many(prices[:6],{full^m for m,y in log if not y},n)
    outages = cheapest_many(prices[6:],{m for m,y in log if y},n)
    ls = [x for x in launches if x is not None and infer(log,x) is None]
    ds = [d for d in outages if d is not None and infer(log,full^d) is None]
    return launches+outages,ls,ds


def counts(x,ls,ds,full):
    return [sum(l&x==l for l in ls)+ds.count(full^x),
            sum(d&x==0 for d in ds)+ls.count(x)]


def choose(ls,ds,full,log,mode):
    endpoints = ls+[full^d for d in ds]
    if mode=='serial':
        return endpoints[0]
    if mode=='endpoint':
        pool = set(endpoints)
    else:
        pool = {0}
        for x in ls:
            pool |= {x|y for y in pool}
        pool.update(endpoints)
    def key(x):
        a,b = counts(x,ls,ds,full)
        return min(a,b),a+b,-x.bit_count(),-x
    return max((x for x in pool if infer(log,x) is None),key=key)


def refine(q,y,n,hist,ask,binary):
    # A success is a failure in the complemented and inverted service.
    flip = (1<<n)-1 if y else 0
    start = q^flip
    free = list(bits(((1<<n)-1)^start))
    first = True
    while free:
        m = len(free)
        weights = hist[int(not first)]
        if not binary:
            if y:
                # Physical tariff is 64+n-|start|-k. Reverse threshold
                # positions so split k becomes m+1-k and costs increase.
                splits = compile_tree(m,n-start.bit_count()-m-1,weights[::-1])
            else:
                splits = compile_tree(m,start.bit_count(),weights)
        lo,hi = 1,m+1
        while lo<hi:
            if binary:
                k = (lo+hi)//2
            elif y:
                k = m+1-splits[m+2-hi][m+2-lo]
            else:
                k = splits[lo][hi]
            assert lo<=k<hi
            if ask((start|sum(free[:k]))^flip)!=y:
                hi = k
            else:
                lo = k+1
        if not binary:
            weights[64*(2*lo-1)//(2*(m+1))] += 1
        first = False
        start |= sum(free[:lo-1])
        free = free[lo:]
    return start^flip


def batch(prices,log,hist,mode,read,substitute=False):
    n = len(prices[0])
    full = (1<<n)-1
    steps = []
    def ask(x):
        v = infer(log,x)
        if v is None:
            v = read(x)
            log.append([x,v])
        return v
    while True:
        bounds,ls,ds = frontier(prices,log)
        if not ls and not ds:
            return dict(answer=bounds,steps=steps,end=len(log))
        q = choose(ls,ds,full,log,mode)
        new = q not in ls and full^q not in ds
        replaced = bool(new and substitute)
        if replaced:
            q = choose(ls,ds,full,log,'endpoint')
            substitute = False
            new = False
        begin = len(log)
        outcome = ask(q)
        assert len(log)==begin+1
        exact = q in ls if outcome else full^q in ds
        fact = q if exact else refine(q,outcome,n,hist,ask,mode=='binary')
        steps.append(dict(begin=begin,end=len(log),fact=fact,new=new,replaced=replaced,
                          ls=ls,ds=ds,gains=counts(q,ls,ds,full)))
