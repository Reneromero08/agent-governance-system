"""Try new questions and cross-run relationships by separating self-generated predictions.

FRAME: bridge
CONSTRUCTION INPUTS: observed word pairs, unlabeled support alternatives and query access options
VERIFICATION INPUTS: independent interpretation of the same paid words and fresh control cohorts
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from functools import lru_cache
from itertools import product
from random import Random
from evidence import check,ident
from sensor_program import predicted
from error_language import schedules,step,state_after,separates,grammar
from independent_runs import frontier


@lru_cache(maxsize=256)
def signature(q,laws):
    return tuple(predicted(d,s,q) for d in laws for s in range(1,64))


def clean_words(laws,questions):
    columns = [signature(q,laws) for q in questions]
    return tuple(sum(z<<i for i,z in enumerate(xs)) for xs in zip(*columns,strict=True))


@lru_cache(maxsize=4096)
def language(p,clean,k):
    # Bit j is set when the proposed experiment could receive word j.
    return sum(1<<v for v in {raw^m for raw in clean for m,_ in schedules(p,k)})


@lru_cache(maxsize=64)
def paired(p):
    return tuple(a|(b<<3) for (a,_),(b,_) in product(schedules(p,3),repeat=2))


def jaccard(words):
    conflict = 0
    for j,x in enumerate(words):
        for y in words[:j]:
            conflict += (x^y).bit_count()*10000//(x|y).bit_count()
    return conflict


def objective(laws,models,questions):
    x = clean_words(laws,questions[:3])
    y = clean_words(laws,questions[3:])
    a,b = tuple(sorted(set(x))),tuple(sorted(set(y)))
    both = set((u|(v<<3)) for u,v in zip(x,y,strict=True))
    single,linked = [],[]
    for p in models:
        u,v = language(p,a,3),language(p,b,3)
        single.append(sum(u<<(8*j) for j in range(8) if v>>j&1))
        linked.append(sum(1<<z for z in {w^f for f in paired(p) for w in both}))
    return jaccard(single),jaccard(linked)


@lru_cache(maxsize=128)
def optimize(laws,pool):
    models = frontier(pool)
    check(len(models)>1,'Already solved')
    # A probe program is six arbitrary masks on the six addresses.
    # Explore a swap or an address toggle. No particular inclusion
    # or complement relationship is prescribed.
    rng = Random(804234)
    cache = {}
    def score(q):
        if q not in cache:
            cache[q] = objective(laws,models,q)
        return (max(cache[q]),tuple(-v for v in q))
    current = max([tuple(rng.sample(range(1,63),6)) for _ in range(64)],key=score)
    trace = []
    while True:
        before = score(current)[0]
        trace.append([current,cache[current]])
        neighbors = []
        for i,x in enumerate(current):
            for bit in range(6):
                v = x^(1<<bit)
                if 0<v<63 and v not in current:
                    neighbors.append(current[:i]+(v,)+current[i+1:])
            for j in range(i):
                alt = list(current)
                alt[i],alt[j] = alt[j],alt[i]
                neighbors.append(tuple(alt))
        other = max(neighbors,key=score)
        if score(other)[0]<=before:
            break
        current = other
    independent,linked = cache[current]
    return linked>independent,current,dict(models=models,candidates=len(cache),path=trace,
             best=[max(row[i] for row in cache.values()) for i in (0,1)])


def questions(laws,pool,seed,j,method):
    rng = Random(194037+seed*2031+j*3913)
    if method.startswith('random'):
        order = rng.sample(range(1,63),48)
        return method=='random_linked',order[:24],order[24:],None
    linked,base,study = optimize(laws,pool)
    permutation = rng.sample(range(6),6)
    first = [sum(1<<permutation[k] for k in range(6) if q>>k&1) for q in base]
    suffix = rng.sample([q for q in range(1,63) if q not in first],42)
    return linked,first[:3]+suffix[:21],first[3:]+suffix[21:],study


def retain(laws,pool,logs,linked):
    raw = []
    for log in logs:
        seen = sum(z<<i for i,(_,z) in enumerate(log))
        raw.append(tuple(w^seen for w in clean_words(laws,[q for q,_ in log])))
    pairs = sorted(set(zip(*raw,strict=True)))
    # Each run has a fresh start state. The link concerns the
    # support and device only. Do not tie the errors.
    n = len(logs[0])
    def survives(p):
        one = {w for w in set(raw[0]) if state_after(p,w,n)}
        two = {w for w in set(raw[1]) if state_after(p,w,n)}
        return bool(one and two and (not linked or any(x in one and y in two for x,y in pairs)))
    return tuple(p for p in pool if survives(p)),raw


def experiment(reader,pool,expose,seed,cap,method='adaptive'):
    laws = tuple(reader[20][:2])
    start = independent = pool = tuple(pool)
    changes,records = [],[]
    for j in range(cap):
        if len(frontier(pool))<=1:
            break
        same,x,y,search = questions(laws,pool,seed,j,method)
        paid = expose(j,same,x,y)
        logs = [a for a,bill in paid]
        independent,_ = retain(laws,independent,logs,False)
        after,_ = retain(laws,pool,logs,same)
        if after!=pool or not j:
            changes.append((j,search,[p for p in pool if p not in after],frontier(after)))
        records.append((same,paid))
        pool = after
    best = frontier(pool)
    code = best[0] if len(best)==1 else ()
    check(not code or all(not separates(code,r) for r in pool),'Inclusion order')
    return code,dict(start=start,remaining=pool,minima=best,untied=frontier(independent),
                     paid=records,transitions=changes)


def families(laws,code,paid):
    output = []
    for linked,rows in paid:
        logs = [a for a,_ in rows]
        _,raw = retain(laws,[code],logs,linked)
        candidates = []
        for log,masks in zip(logs,raw,strict=True):
            candidates.append({i for i,m in enumerate(masks) if state_after(code,m,len(log))})
        if linked:
            shared = set.intersection(*candidates)
            candidates = [shared]*2
        check(all(candidates),'Lost every explanation')
        output.append([[(laws[i//63],i%63+1,masks[i]) for i in sorted(group)]
                       for masks,group in zip(raw,candidates,strict=True)])
    return output
