"""Synthesize a chronological separating policy from pairs of positions, without enumerating words.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from collections import Counter
from itertools import combinations,product
from math import inf
from random import Random
import sys
from source58 import HERE,pin,require,seal
from graph58 import shortest,phase
from pivot58 import adaptive,fixed,family
from scalar58 import oracle


def indices(s):
    while s:
        bit = s&-s
        yield bit.bit_length()-1
        s ^= bit


def possibilities(events,h,p,k,q,dates,limit,work):
    # R[d] is a symmetric bit matrix. Its entries say a positive pin at u
    # and a negative pin at v suffice to force a clash in <=d queries.
    g,r = phase(h,p,k,q)
    if not all(a<b for a,b in zip(dates,dates[1:])):
        raise ValueError("schedule")
    pos = neg = 0
    for t,x in events:
        edge = (1<<(t%h)) | (1<<(h+t%k))
        if x*r**(t//g)>0:
            pos |= edge
        else:
            neg |= edge
    require(not (pos&neg),"past")
    dim = h+k
    rel = [[1<<u for u in range(dim)] for d in range(1+limit)]
    work["rows"] += dim*(limit+1)
    for t in reversed(dates):
        a,b = t%h,h+t%k
        for d in range(limit,0,-1):
            # A plus answer needs one endpoint related to an old minus.
            # A minus answer needs one endpoint related to an old plus.
            # Descending order makes this a strictly later query on both branches.
            reach = rel[d-1][a]|rel[d-1][b]
            work["neighborhoods"] += 1
            work["updates"] += reach.bit_count()
            for u in indices(reach):
                rel[d][u] |= reach
    return next((d for d,row in enumerate(rel) if any(row[u]&neg for u in indices(pos))),inf)


def slots(events,h,p,k,q,dates):
    # Independent exhaustive Flash reference using two partial words.
    # Here inf denotes impossibility, distinct from an exhausted budget.
    from functools import lru_cache
    def put(word,t,x,s):
        i = t%len(word)
        v = x*s**((t//len(word))%2)
        if word[i] not in (0,v):
            return None
        return word[:i]+(v,)+word[i+1:]
    a,b = (0,)*h,(0,)*k
    for t,x in events:
        a,b = put(a,t,x,p),put(b,t,x,q)
        require(a is not None and b is not None,"word")
    @lru_cache(None)
    def best(i,a,b):
        if a is None or b is None:
            return 0
        if i==len(dates):
            return inf
        t = dates[i]
        cost = 1+max(best(i+1,put(a,t,x,p),put(b,t,x,q)) for x in (1,-1))
        return min(cost,best(i+1,a,b))
    answer = best(0,a,b)
    best.cache_clear()
    return answer


def small():
    count = Counter()
    work = Counter()
    pairs = list(product(range(1,6),(-1,1)))
    for raw in product((-1,0,1),repeat=3):
        history = [(j,x) for j,x in enumerate(raw) if x]
        pool = {(h,p):family(history,h,p) for h,p in pairs}
        for (h,p),(k,q) in combinations(pairs,2):
            a,b = pool[h,p],pool[k,q]
            if not a or not b or not phase(h,p,k,q):
                continue
            for mask in range(32):
                dates = [3+j for j in range(5) if mask>>j&1]
                true = adaptive(a,b,dates)
                computed = possibilities(history,h,p,k,q,dates,len(dates),work)
                require(computed==true==slots(history,h,p,k,q,dates),"adaptive depth")
                count.update(cases=1,possible=int(computed<inf),gain=int(computed<fixed(a,b,dates)))
    return dict(count=count,work=work)


def construct(depth,order):
    # Two pins at t=0,1. Distinct spare vertices make one simple path
    # from slot 0 of the first clock to slot 1 of the second clock.
    n = 1<<(depth-1)
    h,k = n+1,n+2
    a,b = [0,*range(2,n+1)],[*range(2,n+1),1]
    rows = [(a[i],b[i]) for i in range(n)]
    links = [(a[i+1],b[i]) for i in range(n-1)]
    path = [row for j,r in enumerate(rows) for row in [r,*links[j:j+1]]]
    m = len(path)
    require(m==(1<<depth)-1,"length")
    sequence = list(range(m))
    def offset(j):
        u,v = path[j]
        return u+h*((v-u)*pow(h,-1,k)%k)
    if order=="balanced":
        # Highest power of two first, with chronological ties within a level.
        sequence.sort(key=lambda j:(-((j+1)&-(j+1)),offset(j)))
    elif order=="shuffle":
        Random(584078+depth).shuffle(sequence)
    else:
        require(order=="linear","order")
    # Increase time by as few complete return cycles as necessary to
    # put earlier levels before later ones. All queried dates are fixed
    # by the schedule and independent of any answers.
    times = [None]*m
    prev = 1
    for j in sequence:
        u,v = path[j]
        t0 = offset(j)
        t = prev+1+(t0-prev-1)%(h*k)
        require((t%h,t%k)==(u,v),"wrong link")
        times[j] = prev = t
    return h,k,times


def policy(h,k,times):
    # Cutting any unasked edge destroys the only fixed path. To force
    # a decision the earliest remaining edge must be bought. Retain
    # the half with opposite endpoints and discard the other one.
    todo = [(0,len(times),[(0,1),(1,-1)])]
    stats = Counter()
    while todo:
        lo,hi,events = todo.pop()
        a,b = oracle(events,h,1),oracle(events,k,1)
        if lo==hi:
            require((a is None)!=(b is None),"undecided leaf")
            stats["leaves"] += 1
            stats["worst"] = max(stats["worst"],len(events)-2)
            stats["total_depth"] += len(events)-2
            continue
        require(a is not None and b is not None,"already decided")
        pivot = min(range(lo,hi),key=times.__getitem__)
        t = times[pivot]
        require(t>events[-1][0],"backtrack")
        todo.append((lo,pivot,events+[(t,-1)]))
        todo.append((pivot+1,hi,events+[(t,1)]))
    require(stats["leaves"]==len(times)+1,"coverage")
    return stats


def run(mode):
    check = small()
    print("small",check,flush=True)
    records = []
    for d in (2,3,4,5,6,7,8,9,10):
        for order in ("balanced","linear","shuffle"):
            h,k,path = construct(d,order)
            dates = sorted(path)
            history = [(0,1),(1,-1)]
            require(shortest(history,h,1,k,1,dates)==dates,"fixed")
            # Exhaust all policy outcomes. The independent matrix test
            # below has a limited budget, so its inf only excludes <=d.
            stats = policy(h,k,path)
            work = Counter()
            result = possibilities(history,h,1,k,1,dates,d,work)
            require(result==(stats["worst"] if stats["worst"]<=d else inf),"depth")
            if order=="balanced":
                require(stats["worst"]==d and stats["total_depth"]==d*stats["leaves"],"balance")
            if order=="linear":
                require(stats["worst"]==len(path),"linear")
            # Include one more date. Both pinned classes meet directly.
            extra = h*pow(h,-1,k)
            require(extra>=2 and extra not in dates and extra%h==0 and extra%k==1,"extra")
            augmented = sorted([extra,*dates])
            require(shortest(history,h,1,k,1,augmented)==[extra] and
                    possibilities(history,h,1,k,1,augmented,1,Counter())==1,"shortcut")
            r = dict(order=order,d=d,h=h,k=k,calendar=path,extra=extra,last=max(dates),
                     fixed=len(path),policy=stats,work=work,within=result<inf)
            print(d,order,h,k,len(path),stats["worst"],max(dates),work["updates"],flush=True)
            records.append(r)
    seal("depth58",dict(check=check,records=records,code=[pin(HERE/f) for f in
          ("depth58.py","pivot58.py","graph58.py","scalar58.py")]),mode)


if __name__=="__main__":
    run(sys.argv[1])
