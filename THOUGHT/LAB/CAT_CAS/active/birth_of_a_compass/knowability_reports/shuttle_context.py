"""Post-run falsifier. Does a local information barrier survive reassociation?

FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B shuttle_context.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
from time import process_time

from shuttle_check import at, challenge, evaluate, play


def normalize(table, order):
    # Make the new first argument the register.
    inv = [order.index(i) for i in range(3)]
    return {tuple(v[i] for i in order): y for v,y in table.items()}, inv


def order_laws(f, q, work):
    xs = range(q)
    table = {v:at(f,q,v) for v in product(xs,repeat=3)}
    for order in permutations(range(3)):
        g, inv = normalize(table,order)
        for a,b,c,d,e in product(xs,repeat=5):
            work['quintuples'] += 1
            if not (g[g[a,b,c],d,e] == g[a,g[b,c,d],e] == g[a,b,g[c,d,e]]):
                break
        else:
            yield order, inv, g


def leaves(t, order):
    if isinstance(t,int):
        yield t
    else:
        for i in order:
            yield from leaves(t[i],order)


def direct(job, order, inv):
    seq = list(leaves(job['expr'],order))
    raw = [i-1 for i in inv if i!=0]
    return seq[0], [[seq[j+i] for i in raw] for j in range(1,len(seq),2)]


def family(e):
    f = e['f']
    for mask in range(8):
        for op in (lambda x: x.bit_count()%2, lambda x: 1-x.bit_count()%2,
                   lambda x: int(x==mask), lambda x: int(bool(x))):
            if f==[op(v & mask) for v in range(8)]:
                return True
    return False


def independent(e, work):
    # Drop inactive arguments. Repeated sensor references fill inactive slots.
    f,q = e['f'],e['q']
    xs = range(q)
    table = {v:at(f,q,v) for v in product(xs,repeat=3)}
    ports = [i for i in range(3) if any(y!=table[v[:i]+(0,)+v[i+1:]]
                                       for v,y in table.items())]
    d = len(ports)
    if d==0:
        return lambda job: (0,0,[[0,0]])
    k = ports[0]
    if d==1:
        def unary(job):
            x, flip = job['expr'], False
            while not isinstance(x,int):
                x,flip = x[k],not flip
            return k,x,[[x,x]] if flip and table[0,0,0]!=0 else []
        assert q==2
        return unary
    if d==2:
        def binary(a,b):
            return table[tuple(a if i==k else b for i in range(3))]
        for x,y,z in product(xs,repeat=3):
            work['triples'] += 1
            if binary(x,binary(y,z))!=binary(binary(x,y),z):
                return None
        def pairs(job):
            a,*tail = leaves(job['expr'],ports)
            return k,a,[[b,b] for b in tail]
        return pairs
    law = next(order_laws(f,q,work),None)
    if law:
        order,inv,_ = law
        return lambda job: (order[0],*direct(job,order,inv))
    return None


def compare(data):
    work = Counter()
    for e in data:
        solved = bool(e['live']['cert'])
        if e['q']==2:
            assert family(e)==solved
        compiler = independent(e,work)
        assert bool(compiler)==solved, e['label']
        if not compiler:
            continue
        work['devices'] += 1
        for job in e['jobs']:
            k,base,steps = compiler(job)
            assert len(steps)<=len(job['word'])
            work['shorter'] += len(steps)<len(job['word'])
            for x in job['assignments']:
                assert evaluate(e['f'],e['q'],job['expr'],x)==play(e['f'],e['q'],k,x,base,steps)
                work['samples'] += 1
                work['original calls'] += len(job['word'])
                work['direct calls'] += len(steps)
    print('separate comparison', dict(work))


def analyze(e, g):
    xs = range(e['q'])
    triples = list(product(xs,repeat=3))
    units = [u for u in xs if all(g[u,u,x]==g[u,x,u]==g[x,u,u]==x for x in xs)]
    u, = units
    m = {(a,b):g[a,u,b] for a,b in product(xs,repeat=2)}
    assert all(m[m[a,b],c]==m[a,m[b,c]]==g[a,b,c] for a,b,c in triples)
    inv = {}
    for a in xs:
        inv[a], = [b for b in xs if m[a,b]==m[b,a]==u]
    def mul(*seq):
        z = u
        for x in seq:
            z = m[z,x]
        return z
    assert [n for n in range(1,7) if all(mul(*([a]*n))==u for a in xs)]==[6]
    center = {a for a in xs if all(m[a,b]==m[b,a] for b in xs)}
    assert center=={u}
    profiles = {y:tuple(mul(inv[y],r,y) for r in xs) for y in xs}
    for y,z in product(xs,repeat=2):
        assert (profiles[y]==profiles[z]) == (m[z,inv[y]] in center)
    assert len(set(profiles.values()))==6
    # Recover the same six response classes directly from the unnormalized table.
    rule = e['live']['cert'][1]
    rows = {y:{} for y in xs}
    for w in product(xs,repeat=5):
        (root,(p,q,y)),goal = challenge(e['f'],len(xs),rule,w)
        assert goal==mul(root,inv[y],q,p,y)
        assert rows[y].setdefault((root,p,q),goal)==goal
    assert all(len(row)==len(triples) for row in rows.values())
    assert len({tuple(sorted(row.items())) for row in rows.values()})==6
    word = tuple(i for a,b in rule['word'] for i in (b,a))
    assert word==(2,2,2,2,2,1,0,2)
    print('unit',u,'center',center,'suffix classes',len(set(profiles.values())),
          'classes per fixed update',Counter(len({row[r] for row in profiles.values()}) for r in xs))


def main():
    start = process_time()
    data = json.loads(Path(__file__).with_name('shuttle_stream.json').read_bytes())
    work = Counter()
    matched = []
    for e in data:
        f,q = e['f'],e['q']
        law = next(order_laws(f,q,work),None)
        if law is None:
            continue
        order,inv,g = law
        matched.append(e['label'])
        work['also certified'] += int(e['live']['cert'] is not None)
        for job in e['jobs']:
            base,steps = direct(job,order,inv)
            for x in job['assignments']:
                assert evaluate(f,q,job['expr'],x)==play(f,q,order[0],x,base,steps)
                work['direct calls'] += len(steps)
                work['original calls'] += len(job['word'])
                work['samples'] += 1
            if e['label']=='fresh2':
                assert len(set(leaves(job['expr'],order)))==1+2*len(steps)
                print('original / direct',len(job['word']),len(steps))
        if e['label']=='fresh2':
            assert order==(0,2,1)
            analyze(e,g)
            work['analyzed'] += 1
    assert work['analyzed']==1
    print(matched,dict(work),'cpu',process_time()-start)
    start = process_time()
    compare(data)
    print('comparison cpu',process_time()-start)


if __name__=='__main__':
    assert __debug__
    main()
