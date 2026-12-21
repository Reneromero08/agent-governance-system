"""Label-free correlation geometry and a matched separable intervention.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B singlet.py --verify
"""
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from math import comb,lcm
from pathlib import Path
from random import Random
import numpy as np
from singlet_check import tomography,ghz,projector_check

HERE=Path(__file__).resolve().parent
LOG=HERE/'singlet.json'
SIZES=(4,6,8,10)


def projector(n):
    # Balanced strings are the zero Z magnetization basis. No adjacency.
    m=n//2
    words=[x for x in range(1<<n) if x.bit_count()==m]
    signs=np.array([[1-2*((x>>j)&1) for j in range(n)] for x in words],dtype=np.int64)
    common=lcm(*(comb(m,k) for k in range(m+1)))
    coeff=[(-1)**k*(common//comb(m,k)) for k in range(m+1)]
    K=np.array([[coeff[(x^y).bit_count()//2] for y in words] for x in words],dtype=np.int64)
    scale=(m+1)*common
    assert np.array_equal(K@K,scale*K)
    assert np.trace(K)==scale*(comb(n,m)-comb(n,m-1))
    projector_check(n,words,K,scale)
    return words,signs,K,scale


def graph(C,total):
    # Singlet pairs only. Independent partial transpose check in singlet_check.
    n=len(C)
    edges=[[i,j] for i,j in combinations(range(n),2) if 3*C[i,j]<-total]
    sets=[{i} for i in range(n)]
    for i,j in edges:
        union=sets[i]|sets[j]
        for k in union:
            sets[k]=union
    sizes=sorted([len(s) for s in set(map(frozenset,sets))],reverse=True)
    return edges,sizes


def pack(n,words,signs,K,scale,mode,seed):
    rng=Random(seed)
    width=len(words)
    if mode=='uniform':
        # P0 / rank(P0) is a mixture, not the coherent sum of columns.
        amp=None
        weights=np.ones(width,dtype=np.int64)
    else:
        inp=np.zeros((width,2),dtype=np.int64)
        if mode=='string':
            inp[rng.randrange(width),0]=1
        else:
            inp[:]=[[rng.randrange(-10,11),rng.randrange(-10,11)] for _ in words]
        amp=K@inp
        weights=(amp*amp).sum(axis=1)
        assert (magnitude:=int(np.max(abs(amp))))<=10*width*10
        assert 2*magnitude**2*width*n*n<2**63
    total=int(weights.sum())
    assert total>0 and not (weights@signs).any()
    C=(signs.T*weights)@signs
    assert not C.sum(axis=1).any() and np.all(np.diag(C)==total)
    assert np.all(C<=total) and np.all(C>=-total)
    # A fresh site permutation is applied to the amplitudes, independently
    # of reconstruction. The inferred metric and all edges must follow it.
    perm=list(range(n))
    rng.shuffle(perm)
    index={v:i for i,v in enumerate(words)}
    idx=[index[sum(((x>>old)&1)<<new for new,old in enumerate(perm))] for x in words]
    assert np.array_equal(K[np.ix_(idx,idx)],K)
    moved=np.zeros_like(weights)
    moved[idx]=weights
    movedC=(signs.T*moved)@signs
    assert np.array_equal(movedC,C[np.ix_(perm,perm)])
    edges,sizes=graph(C,total)
    links,after=graph(movedC,total)
    assert after==sizes and sorted(sorted([perm[i],perm[j]]) for i,j in links)==edges
    if mode=='string':
        m=n//2
        same=signs[inp[:,0].argmax()]
        assert len(edges)==m*m and sizes==[n]
        for i,j in combinations(range(n),2):
            assert 3*m*C[i,j]==(m if same[i]==same[j] else -(m+2))*total
    if mode=='uniform':
        assert not edges and np.all((n-1)*C[~np.eye(n,dtype=bool)]==-total)
    tomography(n,words,amp,K,scale,weights,C,total,edges)
    return dict(seed=seed,mode=mode,denominator=total,correlation_numerators=C.tolist(),
                edges=edges,components=sizes,distinct_distances=len(set(C[np.triu_indices(n,1)].tolist())),
                original_variances=[0,0,0],dephased_variances=[n,n,0],product_variances=[n,n,n])


def study():
    results={}
    for n in SIZES:
        args=projector(n)
        start=35100+1000*n
        rows=[pack(n,*args,'draw',start+i) for i in range(128)]
        hist=Counter(len(r['edges']) for r in rows)
        stats=dict(connected=sum(len(r['components'])==1 for r in rows),empty=hist[0],
                   edge_counts={str(k):hist[k] for k in sorted(hist)},
                   nonuniform=sum(r['distinct_distances']>1 for r in rows))
        print(n,stats,flush=True)
        results[str(n)]=dict(summary=stats,draws=rows,
            structured=pack(n,*args,'string',start+128),
            uniform=pack(n,*args,'uniform',start+129))
    sources={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
             for name in ('ENTANGLEMENT_GOAL.md','singlet.py','singlet_check.py')}
    return dict(sources=sources,sizes=results,ghz=ghz())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['--record'],['--verify']):
        raise SystemExit('Use python3 -B singlet.py --verify')
    doc=json.dumps(study(),sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1:] == ['--record']:
        with LOG.open('x') as out:
            out.write(doc)
    assert LOG.read_text()==doc
    print('Verified',hashlib.sha256(doc.encode()).hexdigest())
