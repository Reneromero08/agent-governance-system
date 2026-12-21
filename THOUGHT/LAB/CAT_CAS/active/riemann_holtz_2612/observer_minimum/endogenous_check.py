"""Cross-check using spectral roots, actual slot transitions and counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B endogenous_check.py
"""
from endogenous import systems,BASE
import json
from math import factorial
from itertools import product,combinations
from collections import Counter
import numpy as np

assert __debug__


def near(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8,rtol=0)


def check_ledger(data):
    previous = json.loads((BASE/'intrinsic.json').read_text())
    saved = [r for r in previous if 'records' in r]
    assert len(saved)==len(data['prior'])==6
    for prev,old in zip(saved,data['prior']):
        assert all(prev[k]==old[k] for k in ('D','field','seed'))
        gap = prev['records']['squared_overlap']
        near(gap,old['squared_overlap'])
        near(1-gap,old['pair_volume_squared'])
        assert 0<gap<1 and old['rank']==2 and old['triple_volume_squared']==0
        assert not old['orthogonal_pair']
    assert len(data['cases'])==18
    for i,((tag,seed,u),r) in enumerate(zip(systems(),data['cases'],strict=True)):
        d = len(u)
        assert (r['law'],r['seed'],r['D'])==(tag,seed,d)
        assert (r['field']=='real')==np.isrealobj(u)
        if i%2:
            assert r==dict(data['cases'][i-1],seed=seed)
        # Direct check of the root polygon by sorted gaps, no trace test.
        angles = np.sort(np.angle(np.linalg.eigvals(u)))
        gaps = np.diff(np.r_[angles,angles[0]+2*np.pi])
        passes = bool(max(abs(gaps-2*np.pi/d))<1.e-8)
        assert passes==r['unit_volume_possible']==(tag=='clock')
        if not passes:
            assert abs(np.trace(u))>1.e-8 and r['first_nonzero_trace']==1
            continue
        near(np.linalg.matrix_power(u,d),np.eye(d))
        q = r['q']
        assert d==q*q*(q+2) and r['origins_each']==d
        assert r['combined_rank']==3*q and r['representatives']==2
        assert r['squared_volume']==1 and r['repeated_volume']==0
        # Obtain a separate cyclic vector by flattening spectral weights
        # of the first coordinate, using Fourier sums instead of eigenspaces.
        orbit = [np.eye(d)[:,0]]
        for t in range(1,d):
            orbit.append(u@orbit[-1])
        parts = np.fft.fft(orbit,axis=0)/d
        lengths = np.linalg.norm(parts,axis=1)
        assert min(lengths)>1.e-8
        v = np.fft.ifft(parts/lengths[:,None],axis=0)*np.sqrt(d)
        if np.isrealobj(u):
            near(v.imag,0)
        near(v@v.conj().T,np.eye(d))
        near(u@v.T,np.roll(v.T,-1,axis=1))
        for j in range(d):
            rows = v[[(t+j+s)%d for t in data['families'][str(q)]['starts']
                      for s in range(3)]]
            near(np.linalg.svd(rows,compute_uv=False),np.ones(3*q))


def check_family(q,f):
    d = q*q*(q+2)
    starts = list(range(0,d,d//q))
    assert f['starts']==starts
    ticks = f['comparison_ticks']
    occupied = starts+[k+offset for row in ticks for k in row for offset in [0,1]]
    assert len(set(occupied))==q+2*q*q and max(occupied)<d
    assert all(ticks[b][b]==t+1 for b,t in enumerate(starts))
    # Given f(0), choose k-1 further symbols and require them all to
    # occur in the other q-1 positions, by inclusion-exclusion.
    from math import comb
    counts = {}
    for k in range(1,q+1):
        ways = sum((-1)**j*comb(k-1,j)*(k-j)**(q-1) for j in range(k))
        counts[str(k)] = q*comb(q,k-1)*ways
    assert sum(counts.values())==q*(q+1)**(q-1)
    rules = f['rules']
    assert len({str(r['g']) for r in rules})==len(rules)==factorial(q-1)**q
    for r in rules:
        assert r['counts']==counts
        for i,row in enumerate(r['g']):
            assert row[i]==0 and sorted(row)==list(range(q))
    assert f['counts']=={k:v*len(rules) for k,v in counts.items()}
    # Inspect the actual table and derive the next states by cycling it.
    examples = f['examples']
    assert set(examples)==set(counts)
    ref = examples['1']['table']
    for key,ex in examples.items():
        rows = ex['table']
        assert len(rows)==d
        assert set(map(tuple,rows))==set(product(range(q),range(q),range(q+2)))
        assert len(set(ex['f']))==int(key)
        # A single permutation of C for each A transforms the entire
        # reference description into this one, independently of B.
        changes = {}
        for (b,a,c),(y,x,z) in zip(ref,rows):
            assert (b,a)==(y,x)
            assert changes.setdefault((a,c),z)==z
        for a in range(q):
            assert sorted(changes[a,c] for c in range(q+2))==list(range(q+2))
            assert changes[a,1]==1
        assert changes[0,0]==0
        for a,b in product(range(q),repeat=2):
            k = ticks[a][b]
            assert rows[k]==[b,a,1] and rows[k+1]==[rules[0]['g'][a][b],a,ex['f'][a]]
        for b in range(q):
            assert rows[starts[b]]==[b,0,0]
            assert {rows[row[b]+1][0] for row in ticks} >= {0}
            assert len({rows[row[b]+1][0] for row in ticks})>1
        # For coherent sums compute reductions by grouping on the complement.
        for offset in [1,2]:
            states = [rows[k+offset] for k in starts]
            for j,n in enumerate([q,q,q+2]):
                reduced = np.zeros((n,n))
                for s,t in product(states,repeat=2):
                    if s[:j]+s[j+1:]==t[:j]+t[j+1:]:
                        reduced[s[j],t[j]]+=1/q
                near(np.trace(reduced@reduced),ex['purity_BAC'][offset-1][j])
                near(np.diag(reduced),np.bincount([s[j] for s in states],minlength=n)/q)
    return sum(f['counts'].values())


def main():
    data = json.loads((BASE/'endogenous.json').read_text())
    check_ledger(data)
    assert set(data['families'])=={'2','3'}
    total = sum(check_family(int(q),f) for q,f in data['families'].items())
    print('18 presentations, six prior cases,',total,'rule pairs and every stored witness verified')


if __name__=='__main__':
    main()
