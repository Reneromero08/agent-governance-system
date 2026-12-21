"""Induce an inverse program, then use its failed predictions as experiments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_transport.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof
"""
from hashlib import sha256
from itertools import combinations
from growth import mix, readout, Limit


def apply(slot,x,r,op):
    return op(x,r) if slot==0 else op(r,x)


def synthesize(models):
    # Each block lists all x for fixed (world,r). If two rows coalesce
    # there, no suffix using r and constants can separate them.
    nrows = 0
    blocks = []
    for table,(a,b) in models:
        n = len(table)
        for r in range(n):
            blocks.append((nrows,table,r,a,b))
            nrows += n

    def op(table):
        return lambda x,y: table[x][y]

    def injective(v):
        return all(len(set(v[i:i+len(t)]))==len(t) for i,t,*_ in blocks)

    def search(slot):
        target = bytes(x for _,t,*_ in blocks for x in range(len(t)))
        start = bytes(apply(slot,x,r,op(t)) for _,t,r,*_ in blocks
                      for x in range(len(t)))
        queue,seen = [],set()
        if injective(start):
            queue.append((start,''))
            seen.add(start)
        tested = 0
        for v,word in queue:
            if v==target:
                return word,tested,len(seen)
            if len(word)==6:
                continue
            for k in range(6):
                tested += 1
                u = bytes(apply(k%2,x,(r,a,b)[k//2],op(t))
                          for i,t,r,a,b in blocks for x in v[i:i+len(t)])
                if u not in seen and injective(u):
                    seen.add(u)
                    queue.append((u,word+str(k)))
        return None,tested,len(seen)

    searches = [search(slot) for slot in (0,1)]
    useful = [i for i,v in enumerate(searches) if v[0] is not None]
    if len(useful)!=1:
        return None,searches
    s = useful[0]
    return (s,searches[s][0]),searches


def period(word):
    return next(word[:k] for k in range(1,len(word)+1)
                if word[:k]*(len(word)//k)==word)


def wrap(q,k,r):
    i = int(k)
    return apply(i%2,q,(r,'a','b')[i//2],mix)


def solve(lamp,law,mode,blocked=lambda _:False):
    # 'plain' is lamp only. 'literal' never relaxes. 'learn' carries
    # an inferred word, 'stream' has already seen a failed literal.
    probes = ['?']
    log = []
    cache = {}
    operations = 0
    model = None
    rejection = None
    stream = mode=='stream'
    start = stream
    cause = None

    def ask(q):
        nonlocal operations
        if q not in cache:
            c = 2*q.count('+')
            if c>256 or len(cache)>=25000 or operations+c>2000000:
                raise Limit
            cache[q] = int(lamp(q))
            operations += c
        return cache[q]

    def identify(q):
        return tuple(ask(readout(p,q)) for p in probes)

    def close():
        rows = {}
        todo = ['a','b']
        for q in todo:
            key = identify(q)
            if key not in rows:
                rows[key] = q
                for other in rows.values():
                    todo.append(mix(other,q))
                    if q!=other:
                        todo.append(mix(q,other))
        return list(rows.items())

    def separate(p,u,v):
        return ask(readout(p,u)) != ask(readout(p,v))

    def next_probe(rows):
        nonlocal stream,rejection
        slot,word = law
        for _,r in rows:
            for (s,x),(t,y) in combinations(rows,2):
                u,v = (apply(slot,z,r,mix) for z in (x,y))
                if identify(u)!=identify(v):
                    continue
                for j,old in enumerate(probes):
                    if s[j]==t[j]:
                        continue
                    # The inverse, if true, maps (u,v) back to (x,y).
                    if not stream:
                        q = '?'
                        for k in word:
                            q = wrap(q,k,r)
                        probe = readout(old,q)
                        if separate(probe,u,v):
                            if not blocked(probe):
                                return probe,j,x,y,r,u,v,len(word)
                            continue
                        if mode=='literal':
                            continue
                        rejection = dict(parent=j,inputs=[x,y],fixed=r,
                                         products=[u,v],attempt=probe,reads=len(cache))
                        stream = True
                    q = '?'
                    cycle = period(word)
                    for k in range(129):
                        q = wrap(q,cycle[k%len(cycle)],r)
                        probe = readout(old,q)
                        if separate(probe,u,v):
                            if not blocked(probe):
                                return probe,j,x,y,r,u,v,k+1
                            break
        return None

    try:
        while True:
            rows = close()
            nxt = next_probe(rows) if mode!='plain' else None
            if nxt is None:
                index = {s:i for i,(s,q) in enumerate(rows)}
                samples = [q for _,q in rows]
                model = dict(stocks=[index[identify(x)] for x in 'ab'],
                             lamp=[s[0] for s,_ in rows],samples=samples,
                             table=[[index[identify(mix(x,y))] for y in samples]
                                    for x in samples])
                break
            p,j,x,y,r,u,v,k = nxt
            assert p not in probes
            log.append(dict(probe=p,parent=j,inputs=[x,y],fixed=r,witness=[u,v],
                            commands=k,reads=len(cache),operations=operations))
            probes.append(p)
    except Limit:
        cause = 'cap'
    digest = sha256()
    for q,v in cache.items():
        digest.update((q+str(v)+'\n').encode())
    return dict(probes=probes,steps=log,start=start,stream=stream,rejection=rejection,
                reads=len(cache),operations=operations,bytes=sum(map(len,cache)),
                transcript=digest.hexdigest(),model=model,cause=cause)
