"""Check channel moments and count all exact radius-one completions.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B survival_check.py
"""
from survival import BASE, channels
from itertools import product, combinations, permutations
from math import factorial,prod,sin
from collections import Counter
import numpy as np
import json

assert __debug__


def check(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-8,rtol=0)


def decompositions(n):
    if n==1:
        return {()}
    return {tuple(sorted((a,)+tail)) for a in range(2,n+1) if n%a==0
            for tail in decompositions(n//a)}


def verify_channel(k,u,row):
    # Second reconstruction. Identify the recurrent space through the
    # image of identity and separate outputs by a different operator.
    d = len(u)
    q = row['q']
    assert d==row['D'] and (row['field']=='real')==np.isrealobj(u)
    check(u@u.conj().T,np.eye(d))
    flat = k.reshape(d,-1)
    check(flat@flat.conj().T,np.eye(d))
    def on(matrix):
        return np.sum((k@matrix)@k.conj().transpose(0,2,1),axis=0)
    w,v = np.linalg.eigh(on(np.eye(d)))
    check(w,np.r_[np.zeros(d-q),np.full(q,d//q)])
    space = v[:,-q:]
    z = np.diag(np.linspace(.11,.91,d))
    score,base = np.linalg.eigh(space.conj().T@on(z)@space)
    assert min(np.diff(score))>1.e-8
    states = space@base
    decoder = [states[:,b].conj()@k for b in range(q)]
    effects = [v.conj().T@v for v in decoder]
    # Every possible input, including off-diagonal density matrices.
    for a,b in product(range(q),repeat=2):
        if a!=b:
            check(decoder[a].conj().T@decoder[b],0)
    check(sum(effects),np.eye(d))
    for e in effects:
        check(np.linalg.eigvalsh(e),np.r_[np.zeros(d-d//q),np.ones(d//q)])
    route = np.array([np.diag(states.conj().T@e@states).real for e in effects])
    check(route.sum(axis=0),1)
    check(route.max(axis=0),1)
    r = 0
    seen = set()
    for _ in range(q):
        seen.add(r)
        r = int(route[:,r].argmax())
    assert len(seen)==q and r==0
    check(row['global_loss'],sin(.1)**2)
    plus = states.sum(axis=1)/np.sqrt(q)
    check(on(np.outer(plus,plus.conj())),states@states.conj().T/q)


def verify_shapes(row):
    d,q = row['D'],row['q']
    assert {tuple(s['shape']) for s in row['shapes']}==decompositions(d)
    count = 0
    for r in row['shapes']:
        dims = r['shape']
        # Enumerate reachable corruptions by writing one value, including
        # its old value. Build a fresh decoder from the resulting words.
        def words(b):
            return {tuple(x if j==i else b for j in range(len(dims)))
                    for i,size in enumerate(dims) for x in range(size)}
        volume = len(words(0))
        assert volume==r['volume']
        decode = {x:(b+1)%q for b in range(q) for x in words(b)}
        assert r['erasure']==(len(dims)>1)
        assert r['unmarked']==(len(decode)==q*volume)==(len(dims)>=3)
        if not r['unmarked']:
            continue
        assert volume<=d//q
        check(r['coherent_return'],1/q)
        assert r['subspace_rank']==volume
        assert r['closed_memory']==[volume**n for n in range(1,5)]
        trials=0
        for b in range(q):
            for w in words(b):
                for z in words(decode[w]):
                    assert decode[z]==(b+2)%q
                    trials+=1
        assert trials==r['ordered_pairs']
        count+=trials
    return count


def verify_table(key,report):
    dims = tuple(map(int,key.split('x')))
    q = min(dims)
    grid = list(product(*(range(n) for n in dims)))
    m = prod(dims)//q
    v = 1+sum(x-1 for x in dims)
    assert len(report['tables'])==factorial(q*(m-v))//factorial(m-v)**q
    assert len(set(tuple(t['rule']) for t in report['tables']))==len(report['tables'])
    signatures = set()
    for record in report['tables']:
        lab = dict(zip(grid,record['rule'],strict=True))
        assert all(list(lab.values()).count(b)==m for b in range(q))
        for x,b in lab.items():
            for j in range(q):
                if x.count(j)>=len(x)-1:
                    assert b==j
        changes = []
        for i,n in enumerate(dims):
            buckets = {}
            for x,b in lab.items():
                buckets.setdefault(x[:i]+x[i+1:],[]).append(b)
            total = (len(grid)//n)*n*(n-1)//2
            same = sum(c*(c-1)//2 for g in buckets.values() for c in Counter(g).values())
            changes.append([total-same,total])
        assert changes==record['influence']
        assert sum(a>0 for a,b in changes)==record['essential']
        variants = []
        for p in permutations(range(len(dims))):
            if tuple(dims[i] for i in p)==dims:
                variants.append(tuple(lab[tuple(x[i] for i in p)] for x in grid))
        assert variants.count(tuple(record['rule']))==record['axis_symmetries']
        signatures.add(min(variants))
    assert len(signatures)==report['axis_classes']
    for field,summary in [('essential','by_essential'),('axis_symmetries','by_symmetry')]:
        assert Counter(str(t[field]) for t in report['tables'])==report[summary]


def main():
    data=json.loads((BASE/'survival.json').read_text())
    assert len(data['cases'])==24
    count = 0
    for row,(seed,k,u) in zip(data['cases'],channels(),strict=True):
        assert row['seed']==seed
        verify_channel(k,u,row)
        count += verify_shapes(row)
    assert set(data['geometry'])=={'2x2x2','2x2x4','2x2x2x2','3x3x3'}
    for key,r in data['geometry'].items():
        verify_table(key,r)
    print('Verified 24 presentations,',count,'ordered pairs,',
          sum(len(x['tables']) for x in data['geometry'].values()),'complete tables')


if __name__=='__main__':
    main()
