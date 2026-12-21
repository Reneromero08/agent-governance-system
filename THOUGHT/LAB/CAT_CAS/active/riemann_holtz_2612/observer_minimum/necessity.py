"""Exhaustive binary and bounded ternary tests of recursive necessity.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B necessity.py --verify
"""
from emergence import BASE, periodic, rotation, dag
from itertools import product, permutations, combinations
from collections import Counter
import sys
import json
import numpy as np

assert __debug__
AXES = range(3)
CROSS = list(permutations(AXES,2))


def near(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)


def presentations():
    for real,d in [(True,8),(False,8),(False,27)]:
        for seed in (62101,62102):
            basis = rotation(np.random.default_rng(seed),d,real)
            yield seed,basis@periodic(d,real)[0]@dag(basis)


def orbit(u):
    # Fourier project an arbitrary coordinate, then equalize spectral weights.
    d = len(u)
    rows = [np.eye(d)[0]]
    for _ in range(1,d):
        rows.append(u@rows[-1])
    bands = np.fft.fft(rows,axis=0)
    lengths = np.linalg.norm(bands,axis=1)
    if min(lengths)<1.e-8:
        return None
    waves = bands/lengths[:,None]
    angles = .61*np.sin(2*np.pi*np.arange(d)/d)
    a,b = [np.fft.ifft(v,axis=0).T*np.sqrt(d) for v in (waves,waves*np.exp(1j*angles[:,None]))]
    if np.isrealobj(u):
        near(a.imag,0)
        near(b.imag,0)
        a,b = a.real,b.real
    for v in [a,b]:
        near(dag(v)@v,np.eye(d))
        near(u@v,np.roll(v,-1,axis=1))
    symmetry = b@dag(a)
    near(symmetry@u,u@symmetry)
    overlap = abs(dag(a)@b)**2
    # Adjacent mixing suffices to change every nonconstant slot cut.
    assert overlap.max()<1-1e-8
    assert min(np.roll(overlap,-1,axis=1).diagonal())>1.e-8
    return a,b


def partitions(d):
    # Close 0 ~ k under translation, symmetry and transitivity.
    count = Counter()
    for k in range(d):
        rel = np.eye(d,dtype=bool)
        for i in range(d):
            j = (i+k)%d
            rel[i,j] = rel[j,i] = True
        for j in range(d):
            rel |= rel[:,j,None]&rel[j,None,:]
        m = len(np.unique(rel,axis=0))
        assert np.array_equal(rel,np.equal.outer(np.arange(d)%m,np.arange(d)%m))
        count[m]+=1
    return dict(sorted(count.items()))


def labellings(q):
    if q==2:
        return np.array([(0,)+p for p in permutations(range(1,8))],int)
    t = np.arange(27)
    funcs = np.array([(0,)+p for p in product(range(3),repeat=8)],int)
    return 9*((t%3+funcs[:,t//3])%3)+3*((t//3)%3)+t//9


def alphabet(q):
    return np.array(list(product(range(q),repeat=3)),int)


def cubes(q):
    labels = labellings(q)
    assert np.all(np.sort(labels,axis=1)==np.arange(q**3))
    assert len(np.unique(labels,axis=0))==len(labels)
    return labels


def contexts(q):
    words = alphabet(q)
    return np.array([[np.flatnonzero(np.all(words[:,[j for j in AXES if j!=i]]==ab,axis=1))
                      for ab in product(range(q),repeat=2)] for i in AXES])


def future(labels,inv,t):
    return np.take_along_axis(labels,(inv+t)%labels.shape[1],axis=1)


def distances(adj):
    d = np.where(adj,1,99)
    d[:,AXES,AXES] = 0
    for j in AXES:
        d = np.minimum(d,d[:,:,j,None]+d[:,j,None,:])
    return d


def canonical(mat):
    # Each cross-edge quantity fits in a byte. Ignore self dependence.
    variants = [mat[:,[p[i] for i,j in CROSS],[p[j] for i,j in CROSS]]
                for p in permutations(AXES)]
    return np.sort(np.stack(variants,axis=1).astype('u1').view('>u1').copy()
                   .view('S6').reshape(len(mat),6),axis=1)[:,0]


def physical_classes(labels,words):
    # Encode symbol equality by first occurrence, then minimize over
    # cyclic starts. Permuting the three roles just sorts the three codes.
    n,d = labels.shape
    x = words[labels].transpose(0,2,1)
    best = None
    for t in range(d):
        y = np.roll(x,-t,axis=2)
        nonzero = y!=y[:,:,:1]
        second = np.take_along_axis(y,nonzero.argmax(axis=2)[:,:,None],axis=2)
        digits = nonzero.astype(np.int64)*(1+(y!=second))
        codes = np.sort(digits@(3**np.arange(d,dtype=np.int64)),axis=1)
        if best is None:
            best = codes
        else:
            take = (codes[:,0]<best[:,0]) | ((codes[:,0]==best[:,0]) &
                   ((codes[:,1]<best[:,1]) | ((codes[:,1]==best[:,1]) &
                    (codes[:,2]<best[:,2]))))
            best[take] = codes[take]
    return np.unique(best,axis=0,return_inverse=True)[1].reshape(-1)


def structural(q,labels):
    n,d = labels.shape
    words = alphabet(q)
    inv = np.argsort(labels,axis=1)
    next_id = future(labels,inv,1)
    groups = contexts(q)
    left,right = np.triu_indices(q,1)
    weights = np.zeros((n,3,3),int)
    errors = np.zeros_like(weights)
    for i in AXES:
        out = words[next_id[:,groups[i]]]
        weights[:,i] = (out[:,:,left]!=out[:,:,right]).sum(axis=(1,2))
        freqs = np.stack([(out==letter).sum(axis=2) for letter in range(q)])
        errors[:,i] = (q-freqs.max(axis=0)).sum(axis=1)
    assert np.array_equal(weights>0,errors>0)
    edges = weights>0
    edges[:,AXES,AXES] = False
    dist = distances(edges)
    rec = (dist<99).all(axis=(1,2))
    # Directly check every nonempty proper subset for deterministic update.
    closed = np.zeros(n,bool)
    for size in (1,2):
        for subset in combinations(AXES,size):
            code = words[:,subset]@(q**np.arange(size))
            visible = code[next_id]
            buckets = np.argsort(code).reshape(q**size,-1)
            outputs = visible[:,buckets]
            closed |= (outputs==outputs[:,:,:1]).all(axis=(1,2))
    assert np.array_equal(~closed,rec)
    critical = rec.copy()
    for i,j in CROSS:
        reduced = edges.copy()
        reduced[:,i,j] = False
        critical &= ~(edges[:,i,j] & (distances(reduced)<99).all(axis=(1,2)))
    first = np.full_like(weights,99)
    pairsets = [(groups[i][:,left].ravel(),groups[i][:,right].ravel()) for i in AXES]
    for t in range(1,d+1):
        later = words[future(labels,inv,t)]
        for i,(a,b) in enumerate(pairsets):
            found = (later[:,a]!=later[:,b]).any(axis=1)
            first[:,i] = np.where(found & (first[:,i]==99),t,first[:,i])
        if (first<99).all():
            break
    assert np.all(first>=dist)
    geom = dict(graph=edges.astype(int),distance=dist,delay=first,weight=weights)
    codes = {key:canonical(value) for key,value in geom.items()}
    codes['physical'] = physical_classes(labels,words)
    return dict(recursive=rec,critical=critical),geom,codes,errors


def counts(mask,codes):
    return dict(labelings=int(mask.sum()),**{key:len(np.unique(x[mask])) for key,x in codes.items()})


def example(i,labels,geom,errors):
    return dict(index=int(i),slots=labels[i].tolist(),errors=errors[i].tolist(),
                **{k:v[i].tolist() for k,v in geom.items()})


def summary(q,labels,masks,geom,codes,errors):
    result = {k:counts(v,codes) for k,v in masks.items()}
    if q==2:
        source = np.array([0,1,2,5,3,7,6,4])
        changed = source^(source>>2)
        result['prior'] = [example(np.flatnonzero((labels==seq).all(axis=1)).item(),
                                  labels,geom,errors) for seq in (source,changed)]
    return result


def readable(words,ids,group):
    out = words[ids[:,group]]
    unique = (np.diff(np.sort(out,axis=3),axis=3)>0).all(axis=3)
    return unique.all(axis=3)


def entropy(rho):
    w = np.linalg.eigvalsh(rho)
    assert w.min()>-1.e-8
    w = w[w>1.e-10]
    return -float(w@np.log2(w))


def reduction(matrix,q,axes):
    rest = [i for i in AXES if i not in axes]
    order = list(axes)+rest
    m = q**len(axes)
    tensor = matrix.reshape([q]*6).transpose(order+[i+3 for i in order])
    return np.einsum('abcb->ac',tensor.reshape(m,-1,m,q**len(rest)))


def knockout(q,labels,axis,context):
    # Only diagnostic preparations after the coordinate census.
    group = contexts(q)[axis,context]
    positions = np.argsort(labels)[group]
    dest = labels[(positions+1)%len(labels)]
    ket = np.zeros(len(labels))
    ket[dest] = 1/np.sqrt(q)
    coherent = np.outer(ket,ket)
    mixed = np.diag(ket**2)
    near(np.diag(coherent),np.diag(mixed))
    h = np.log2(q)
    for size in [1,2]:
        for subset in combinations(AXES,size):
            x,y = [reduction(r,q,subset) for r in (coherent,mixed)]
            near(x,y)
            near(entropy(x),h)
    for j in AXES:
        assert sorted(alphabet(q)[dest,j])==list(range(q))
    near(entropy(coherent),0)
    near(entropy(mixed),h)
    return dict(axis=int(axis),context=int(context),visits=positions.tolist(),
                outputs=dest.tolist(),bits_per_fragment=round(float(h),10),
                whole_pure=round(float(2*h),10),whole_mixture=round(float(h),10))


def filter_report(mask,codes,labels,geom,errors):
    info = counts(mask,codes)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return info
    a = ids[0]
    other = next((i for k in ['graph','delay','weight','physical'] for i in ids
                  if codes[k][a]!=codes[k][i]),None)
    info['witnesses'] = [example(i,labels,geom,errors) for i in [a,other] if i is not None]
    return info


def records(q,labels,masks,geom,codes,errors):
    n,d = labels.shape
    words = alphabet(q)
    inv = np.argsort(labels,axis=1)
    groups = contexts(q)
    assert not readable(words,np.arange(d)[None],groups).any()
    one = readable(words,future(labels,inv,1),groups)
    two = one & readable(words,future(labels,inv,2),groups)
    score = one.sum(axis=(1,2))
    delayed = two.sum(axis=(1,2))
    result = {}
    for key,mask in masks.items():
        peak = int(score[mask].max()) if mask.any() else None
        filters = dict(base=mask,one=mask&(score>0),two=mask&(delayed>0),
                       best=mask&(score==peak)&(score>0))
        r = {k:filter_report(f,codes,labels,geom,errors) for k,f in filters.items()}
        r.update(maximum=peak,histogram=dict(sorted(Counter(score[mask].tolist()).items())))
        for name,passed in filters.items():
            if name=='base' or not passed.any():
                continue
            i = int(np.flatnonzero(passed)[0])
            a,c = np.argwhere((two if name=='two' else one)[i])[0]
            r[name]['control'] = knockout(q,labels[i],a,c)
        result[key] = r
    return result


def main():
    raw = []
    for seed,u in presentations():
        a,b = orbit(u)
        assert orbit(np.eye(len(u))) is None
        raw.append(dict(seed=seed,d=len(u),field='real' if np.isrealobj(u) else 'complex',
                        max_overlap=round(float(np.max(abs(dag(a)@b)**2)),10)))
    study = {}
    for q in [2,3]:
        labels = cubes(q)
        obj = structural(q,labels)
        r = records(q,labels,*obj)
        study[q] = dict(labels=len(labels),offsets=partitions(q**3),
                        structure=summary(q,labels,*obj),filters=r)
        for key,row in r.items():
            print(q,key,'peak',row['maximum'],'histogram',row['histogram'])
            for k in ['base','one','two','best']:
                print(k,{name:x for name,x in row[k].items() if isinstance(x,int)})
    data = json.dumps(dict(presentations=raw,study=study),indent=1)+'\n'
    path = BASE/'necessity.json'
    if sys.argv[1:]==['--verify']:
        assert path.read_text()==data
        print('Necessity ledger reproduced')
    elif sys.argv[1:]==['--record']:
        with path.open('x') as f:
            f.write(data)
    else:
        raise SystemExit('Use --verify to replay')


if __name__=='__main__':
    main()
