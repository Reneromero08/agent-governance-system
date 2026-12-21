"""Survival, repeatable restoration and conditional geometry.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B survival.py --verify
"""
from emergence import BASE, EPS, dag, rotation, periodic
from itertools import product, combinations, permutations
from collections import Counter
import math
import json
import sys
import numpy as np

assert __debug__


def near(x,y):
    np.testing.assert_allclose(x,y,atol=EPS,rtol=0)


def projector(v):
    return np.outer(v,v.conj())


def channels():
    for real,q,top in [(True,2,4),(False,2,4),(False,3,4)]:
        for n in range(1,top+1):
            d = q**n
            m = d//q
            for seed in (73031,73032):
                r = rotation(np.random.default_rng(seed),d,real)
                mix = rotation(np.random.default_rng(seed+700),d,real)
                out = r[:,((np.arange(d)//m+1)%q)*m]
                # Independent global coordinate and Kraus rotations.
                raw = out.T[:,:,None]*r.conj().T[:,None,:]
                k = (mix@raw.reshape(d,d*d)).reshape(d,d,d)
                u = r@periodic(d,real)[0]@dag(r)
                yield seed,k,u


def apply(k,rho):
    return ((k@rho)@k.conj().transpose(0,2,1)).sum(axis=0)


def recover(k):
    # No q, dimensions of factors, frame or initial state supplied here.
    d = k.shape[1]
    near(k.reshape(-1,d).conj().T@k.reshape(-1,d),np.eye(d))
    # Decompose a generic output on the recurrent support. The chosen
    # numerical probe breaks only the ordering symmetry of its eigenrays.
    sample = k[:,:,0].T
    w,vec = np.linalg.eigh(sample@dag(sample))
    keep = w>EPS
    assert min(np.diff(w[keep]))>EPS
    h = vec[:,keep]
    q = h.shape[1]
    near(apply(k,np.eye(d)),(d/q)*h@dag(h))
    projected = dag(h)@k
    effects = []
    for a in range(q):
        rows = projected[:,a,:]
        p = dag(rows)@rows
        near(p@p,p)
        for b in range(a):
            near(dag(rows)@projected[:,b,:],0)
        effects.append(p)
    near(sum(effects),np.eye(d))
    # Which output does each healthy ray visit next?
    nxt = []
    for i in range(q):
        state = apply(k,projector(h[:,i]))
        j = int(np.argmax(np.diag(dag(h)@state@h).real))
        near(state,projector(h[:,j]))
        nxt.append(j)
    cycle = [0]
    for _ in range(q-1):
        cycle.append(nxt[cycle[-1]])
    assert len(set(cycle))==q and nxt[cycle[-1]]==0
    records = h[:,cycle]
    basins = [effects[nxt[i]] for i in cycle]
    for j,p in enumerate(basins):
        near(p@records[:,j],records[:,j])
        near(np.trace(p),d//q)
    return records,basins


def geometry_sizes(d,lower=2):
    if d>=lower:
        yield (d,)
    for a in range(lower,math.isqrt(d)+1):
        if d%a==0:
            for tail in geometry_sizes(d//a,a):
                yield (a,)+tail


def neighborhoods(dims,q):
    # All tested shapes have each radix >= q. Constant strings maximize
    # the minimum distance, proving existence or impossibility by length.
    assert min(dims)>=q
    words = list(product(*(range(n) for n in dims)))
    centers = [(i,)*len(dims) for i in range(q)]
    balls = [[x for x in words if sum(a!=b for a,b in zip(x,c))<=1] for c in centers]
    size = 1+sum(n-1 for n in dims)
    assert all(len(b)==size for b in balls)
    readable = all(len({c[:i]+c[i+1:] for c in centers})==q for i in range(len(dims)))
    disjoint = len(set().union(*balls))==q*size
    assert readable==(len(dims)>=2) and disjoint==(len(dims)>=3)
    return words,centers,balls,readable,disjoint


def global_test(k,u,h):
    x,y = h[:,0],h[:,1]
    v = np.cos(.1)*x+np.sin(.1)*y
    dest = apply(k,projector(v))
    ideal = projector(h[:,1])
    diff = abs(np.linalg.eigvalsh(dest-ideal)).sum()/2
    near(diff,np.sin(.1)**2)
    near(abs(np.vdot(u@x,u@v)),np.cos(.1))
    near(dag(u)@u,np.eye(len(u)))
    return round(float(diff),10)


def complete(words,balls,q):
    left = sorted(set(words).difference(*balls))
    slack = len(words)//q-len(balls[0])
    assert len(left)==q*slack
    fixed = {x:b for b,ball in enumerate(balls) for x in ball}
    def fill(b,avail,table):
        if b==q-1:
            yield {**table,**dict.fromkeys(avail,b)}
        else:
            for selected in combinations(avail,slack):
                rest = [v for v in avail if v not in selected]
                yield from fill(b+1,rest,{**table,**dict.fromkeys(selected,b)})
    yield from fill(0,left,fixed)


def basis_for(table,centers,h,basins):
    order = sorted(table)
    frame = np.zeros((len(order),len(order)),dtype=h.dtype)
    for b,p in enumerate(basins):
        v = h[:,b]
        frame[:,order.index(centers[b])] = v
        w,e = np.linalg.eigh(p-projector(v))
        cols = [i for i,x in enumerate(order) if table[x]==b and x!=centers[b]]
        frame[:,cols] = e[:,w>.5]
    near(dag(frame)@frame,np.eye(len(order)))
    return frame


def recursive(k,u,h,basins,dims):
    words,c,balls,known,ok = neighborhoods(dims,h.shape[1])
    q = len(c)
    n = len(balls[0])
    info = dict(shape=list(dims),erasure=known,unmarked=ok,volume=n)
    if not ok:
        return info
    table = next(complete(words,balls,q))
    frame = basis_for(table,c,h,basins)
    recovered = []
    for b,ball in enumerate(balls):
        x = frame[:,[words.index(v) for v in ball]]
        target = h[:,(b+1)%q]
        # Every Kraus image of the error subspace is on the target line.
        images = k@x
        coeff = target.conj()@images
        near(images,target[None,:,None]*coeff[:,None,:])
        near(dag(coeff)@coeff,np.eye(n))
        # Orthogonal images under the closed step cannot merge to that line.
        near(dag(u@x)@(u@x),np.eye(n))
        near(apply(k,projector(x.sum(axis=1)/np.sqrt(n))),projector(target))
        probabilities = (abs(dag(h)@images)**2).sum(axis=0)
        near(probabilities.sum(axis=0),1)
        recovered.append(probabilities.argmax(axis=0).tolist())
    # Enumerate all two-event schedules including no fault at either tick.
    count = 0
    for start in range(q):
        for i,j in product(range(n),repeat=2):
            b = recovered[start][i]
            assert b==(start+1)%q and recovered[b][j]==(start+2)%q
            count+=1
    # Coherent logical symbol and incoherent product-code mixture.
    plus = h.sum(axis=1)/np.sqrt(q)
    mixture = h@dag(h)/q
    near(apply(k,projector(plus)),mixture)
    near(apply(k,mixture),mixture)
    near(np.vdot(plus,mixture@plus),1/q)
    info.update(ordered_pairs=count,closed_memory=[n**j for j in range(1,5)],
                coherent_return=round(1/q,10),subspace_rank=n)
    return info


def analyze(table,dims,q):
    # Link i -> j if some pair differing only at i changes the
    # regenerated role j. Every output role identifies the successor.
    words = sorted(table)
    sizes = []
    for i in range(len(dims)):
        pairs = [(x,y) for x,y in combinations(words,2) if x[:i]+x[i+1:]==y[:i]+y[i+1:]]
        sizes.append([sum(table[x]!=table[y] for x,y in pairs),len(pairs)])
    sym = sum(all(table[x]==table[tuple(x[i] for i in perm)] for x in words)
              for perm in permutations(range(len(dims))) if tuple(dims[i] for i in perm)==dims)
    orbit = [tuple(table[tuple(x[i] for i in perm)] for x in words)
             for perm in permutations(range(len(dims))) if tuple(dims[i] for i in perm)==dims]
    return dict(rule=[table[x] for x in words],essential=sum(a>0 for a,b in sizes),
                influence=sizes,axis_symmetries=sym),min(orbit)


def geometry(h,basins,dims):
    q = h.shape[1]
    words,c,balls,_,ok = neighborhoods(dims,q)
    assert ok
    records = []
    canonical = set()
    for table in complete(words,balls,q):
        f = basis_for(table,c,h,basins)
        for b,p in enumerate(basins):
            near(dag(f)@p@f,np.diag([table[x]==b for x in words]))
        result,signature = analyze(table,dims,q)
        canonical.add(signature)
        records.append(result)
    return dict(tables=records,axis_classes=len(canonical),
                by_essential=dict(Counter(r['essential'] for r in records)),
                by_symmetry=dict(Counter(r['axis_symmetries'] for r in records)))


def main():
    cases = []
    catalog = {}
    for seed,k,u in channels():
        h,p = recover(k)
        d,q = h.shape
        row = dict(D=d,q=q,field='real' if np.isrealobj(u) else 'complex',seed=seed,
                   global_loss=global_test(k,u,h),shapes=[])
        for dims in geometry_sizes(d):
            s = recursive(k,u,h,p,dims)
            row['shapes'].append(s)
            if s['unmarked'] and d in [8,16,27]:
                key = 'x'.join(map(str,dims))
                entry = geometry(h,p,dims)
                if key in catalog:
                    assert entry==catalog[key]
                catalog[key] = entry
        if len(cases)%2:
            assert dict(cases[-1],seed=seed)==row
        cases.append(row)
    for key,x in catalog.items():
        print(key,len(x['tables']),x['axis_classes'],x['by_essential'],x['by_symmetry'],
              Counter(tuple(sorted(a for a,b in r['influence'])) for r in x['tables']))
    print('Ordered pairs',sum(x.get('ordered_pairs',0) for r in cases for x in r['shapes']))
    data = json.dumps(dict(cases=cases,geometry=catalog),indent=1)+'\n'
    path = BASE/'survival.json'
    if sys.argv[1:]==['--verify']:
        assert data==path.read_text()
        print('Survival ledger reproduced')
    elif sys.argv[1:]==['--record']:
        with path.open('x') as f:
            f.write(data)
    else:
        raise SystemExit('Use --verify to replay')


if __name__=='__main__':
    main()
