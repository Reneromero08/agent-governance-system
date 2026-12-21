"""Induce a repeating instrument by refuting candidate machines.

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from itertools import product, combinations


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length()-1
        x ^= b


def transpose(rows):
    out = [0]*len(rows)
    for i,row in enumerate(rows):
        for j in bits(row):
            out[j] |= 1<<i
    return tuple(out)


def graphs(closed):
    for n in range(1,6):
        edges = list(combinations(range(n),2))
        seen = set()
        for mask in range(1<<len(edges)):
            rows = [0]*n
            for e in bits(mask):
                i,j = edges[e]
                rows[i] |= 1<<j
            if closed:
                for i in reversed(range(n)):
                    for j in bits(rows[i]):
                        rows[i] |= rows[j]
            rows = tuple(rows)
            if rows not in seen:
                seen.add(rows)
                yield rows


def color(rows):
    # Only tiny graphs. Enumerate unlabeled partitions with no adjacent pair.
    assert len(rows)<=5
    def place(i,cells):
        if i==len(rows):
            return len(cells)
        return min(place(i+1,cells[:j]+(cell|(1<<i),)+cells[j+1:])
                   for j,cell in enumerate(cells+(0,))
                   if not any(rows[v]>>i&1 or rows[i]>>v&1 for v in bits(cell)))
    return place(0,())


def table(t,x,y,full):
    return ((~x & ~y if t&1 else 0) | (~x & y if t&2 else 0) |
            (x & ~y if t&4 else 0) | (x & y if t&8 else 0)) & full


def conflict(rows,labels):
    cells = {}
    for i,c in enumerate(labels):
        cells[c] = cells.get(c,0)|(1<<i)
    for i,row in enumerate(rows):
        x = row & cells[labels[i]]
        if x:
            return i,next(bits(x))
    return None


def run(program,rows,limit,bill):
    bill['attempts'] += 1
    d,repeat,f,g,h = program
    n = len(rows)
    full = (1<<n)-1
    work = rows
    labels = [0]*n
    trace = []
    flaw = conflict(rows,labels)
    for step in range(limit):
        if flaw is None:
            break
        if d:
            adj = transpose(work)
            if d==2:
                adj = tuple(a|b for a,b in zip(adj,work))
        else:
            adj = work
        x,a = full,0
        for _ in range(n+1):
            bill['steps'] += 1
            neighbor = sum(1<<i for i,row in enumerate(adj) if row&x)
            old = x
            x = table(f,x,neighbor,full)
            a = table(g,a,x,full)
            if not repeat or not x or old==x:
                break
        else:
            bill['timeouts'] += 1
            break
        labels = [v|(((a>>i)&1)<<step) for i,v in enumerate(labels)]
        work = tuple(row & table(h,full if a>>i&1 else 0,a,full)
                     for i,row in enumerate(work))
        trace.append(a)
        bill['emissions'] += 1
        flaw = conflict(rows,labels)
    return flaw,trace,labels


def programs():
    return product(range(3),range(2),range(16),range(16),range(16))


def search(school,keep=lambda p:True,save=None):
    pool = [p for p in programs() if keep(p)]
    events = []
    bill = Counter()
    while pool:
        p = pool[0]
        for rows,limit in school:
            flaw,trace,_ = run(p,rows,limit,bill)
            if flaw is not None:
                break
        else:
            return pool,events,dict(bill)
        before = len(pool)
        pool = [q for q in pool if run(q,rows,limit,bill)[0] is None]
        after = run(pool[0],rows,limit,bill) if pool else None
        assert not after or after[0] is None
        events.append(dict(rows=rows,limit=limit,program=p,trace=trace,
                           flaw=flaw,before=before,left=len(pool),
                           replacement=pool[0] if pool else None,
                           repair=after[1] if pool else None))
        if save:
            pool = save(pool,events[-1])
    return [],events,dict(bill)
