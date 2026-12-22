"""Complete anonymous signed graphs and count possible distinguishing interventions.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from functools import lru_cache
import numpy as np

from coframe import OPS, digest, pack, forecast


def candidates(edges, u, a, d):
    n = len(edges)
    neighbors = {v for v,_ in edges[u].values()}
    free = 3*n-sum(map(len,edges))
    assert a not in edges[u]
    for v, row in enumerate(edges):
        if a in row or (u != v and v in neighbors):
            continue
        if n == d or free > (1 if u==v else 2):
            yield v
    if n < d:
        yield n


def wiring(edges):
    return tuple(tuple(row.get(a,(-1,))[0] for a in OPS) for row in edges)


def add(net, u, a, v):
    out = [list(row) for row in net]
    if v == len(net):
        out.append([-1]*3)
    assert out[u][a] == out[v][a] == -1
    out[u][a], out[v][a] = v,u
    return out


@lru_cache(maxsize=4096)
def census(net, moves, d):
    """Propagate total and signed counts in parallel. No truth labels enter."""
    # Arrival through letter a has a unique predecessor if the slot is occupied.
    idx = np.zeros((len(moves),3,d+1),dtype=np.int64)
    scale = np.ones((2,len(moves),3,d+1),dtype=np.int64)
    for h,(u,a,v) in enumerate(moves):
        tab = np.array(add(net,u,a,v),dtype=np.int64)
        idx[h,:,1:len(tab)+1] = tab.T+1
        scale[1,h,a,u+1] = scale[1,h,a,v+1] = -1
    # Index 0 is a permanently empty vertex. Initial state 1 is the root.
    starts = np.zeros_like(scale)
    starts[:,:,:,1] = 1
    for _ in range(2*d+1):
        ends = np.take_along_axis(starts,idx[None],axis=3)*scale
        starts = ends.sum(axis=2,keepdims=True)-ends
    total, diff = ends.sum(axis=(2,3))
    assert np.all((total-diff)%2==0) and np.all(total>=np.abs(diff))
    return tuple(zip(((total-diff)//2).tolist(),total.tolist()))


@lru_cache(maxsize=8192)
def witness(net, u, a, v, length):
    tab = add(net,u,a,v)
    @lru_cache(None)
    def go(x,last,odd,left):
        if not left:
            return '' if odd else None
        for b,y in enumerate(tab[x]):
            if y<0 or b==last:
                continue
            rest = go(y,b,odd ^ (a==b and x in (u,v)),left-1)
            if rest is not None:
                return OPS[b]+rest
        return None
    result = go(0,-1,False,length)
    go.cache_clear()
    return result


@lru_cache(maxsize=96)
def extend(masks,d):
    n = 1<<d
    labels = np.zeros(n,dtype=np.int64)
    for i,m in enumerate(masks):
        raw = int(m,16).to_bytes(n//8,'little')
        col = np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder='little')
        labels |= col.astype(np.int64)<<i
    group = 1<<(d-len(masks))
    assert np.all(np.bincount(labels,minlength=1<<len(masks)) == group)
    ranks = np.empty(n,dtype=np.int64)
    ranks[np.argsort(labels,kind='stable')] = np.arange(n)%group
    extra = tuple(hex(int.from_bytes(np.packbits((ranks>>i)&1,bitorder='little').tobytes(),
                                     'little')) for i in range(d-len(masks)))
    return masks+extra


def complete(machine,u,a,v,d,sign):
    graph = [dict(row) for row in machine['edges']]
    if v==len(graph):
        graph.append({})
    assert a not in graph[u] and a not in graph[v]
    graph[u][a],graph[v][a] = [v,sign],[u,sign]
    while len(graph)<d:
        j,b = next((i,b) for i,row in enumerate(graph) for b in OPS if b not in row)
        graph[j][b] = [len(graph),0]
        graph.append({b:[j,0]})
    for i,row in enumerate(graph):
        for b in OPS:
            row.setdefault(b,[i,0])
    return dict(edges=graph,masks=list(extend(tuple(machine['masks']),d)),
                orientation=machine['orientation'])


def answer(machine,w):
    out = forecast(machine,w)
    return None if out is None else [machine['masks'][out[0]],out[1]]


def commit(log,machine,w,u,v,odd,d):
    a = w[-1]
    q = witness(wiring(machine['edges']),u,OPS.index(a),v,2*d+1)
    assert bool(odd)==(q is not None)
    q = q or w
    assert forecast(machine,q) is None
    models = [complete(machine,u,a,v,d,f) for f in (0,1)]
    expected = [[answer(m,w),answer(m,q)] for m in models]
    for i in range(2):
        assert expected[0][i][0]==expected[1][i][0] and expected[0][i][1]!=expected[1][i][1]
    for m in models:
        for r in log:
            assert forecast(m,r['word']) == [r['state'],r['sign']]
    pin = digest(pack(dict(models=models,word=w,challenge=q,replies=expected)))
    return dict(destination=v,challenge=q,odd=odd,pledge=pin),expected
