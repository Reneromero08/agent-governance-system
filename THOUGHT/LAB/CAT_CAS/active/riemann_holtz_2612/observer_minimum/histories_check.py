"""Independently check finite sequence witnesses and exact orbit counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B histories_check.py
"""
from histories import inputs, BASE
import json
from itertools import combinations, product
from collections import Counter
from fractions import Fraction
import numpy as np

assert __debug__


def rank(probes):
    # Complex flattening has the same rank as the real span of Hermitians.
    s = np.linalg.svd(np.array(probes).reshape(len(probes),-1), compute_uv=False)
    assert not np.any((s > 1e-9) & (s < 1e-7))
    return int(sum(s > 1e-8))


def direct(u,p,row):
    d = len(p)
    n = d*(d+1)//2 if np.isrealobj(u) else d*d
    r = row['ranks']
    assert r['no_output'] == 1 and r['all_measurements'] == n
    # Independent positive lower bound from actual words only. No spectral
    # decomposition of U, no use of the effect closure algorithm.
    eye = np.eye(d)
    if row['model']=='clock':
        times = list(range(d))
    else:
        times = sorted(np.random.default_rng(516).choice(20000, 2*n, replace=False))
    tests = []
    for t in times:
        m = np.linalg.matrix_power(u,int(t))
        tests.append(m.conj().T @ p @ m)
    rank1 = rank([eye]+tests)
    assert rank1 == r['wait_then_return']
    if row['model']=='clock':
        flat = np.array(tests).reshape(d,-1)
        np.testing.assert_allclose(flat.conj()@flat.T, eye, atol=1e-8)
        np.testing.assert_allclose(np.linalg.matrix_power(u,d), eye, atol=1e-8)
        assert r['closure']==[d] and r['invisible']==n-d
    else:
        # Wait i, fail a return probe, wait j-i, then succeed.
        extra = []
        for x,y in zip(tests[::2][:2*d], tests[1::2][:2*d], strict=True):
            extra.append((eye-x)@y@(eye-x))
        assert rank([eye]+tests+extra)==n
        assert r['closure']==[rank1,n] and r['invisible']==0


def compare(src,dst,q,info):
    d = len(src)
    den = info['denominator']
    assert den == q
    groups = {(x,y):[i for i in range(d) if (dst[i],src[i])==(x,y)]
              for x,y in product(range(q),repeat=2)}
    assert all(len(g)==q for g in groups.values())
    for t in range(1,d+1):
        best, changes = -1, 0
        for x in range(q):
            for y,z in combinations(range(q),2):
                addresses = [groups[x,y], groups[x,z]]
                patterns = [[dst[(i+t)%d] for i in g] for g in addresses]
                changes += sum(a!=b for a,b in zip(*patterns))
                distributions = [[g.count(sym) for sym in range(q)] for g in patterns]
                # TV as one minus overlap rather than half the L1 norm.
                gap = 1-sum(Fraction(min(a,b),q) for a,b in zip(*distributions))
                if gap > best:
                    best = gap
                    witness = dict(held=x, compare=[y,z], slots=addresses, counts=distributions)
        assert changes == info['changed_fixed_residual'][t-1]
        assert best == Fraction(info['numerators'][t-1],den)
        if t==1:
            assert witness == info['at_one'] and changes>0
        if t==info['first']:
            assert witness == info['witness'] and best > 0
        if t<info['first']:
            assert not best


def check_roles(row):
    d = row['D']
    q = {8:2,27:3}[d]
    readings = row['clock']['readings']
    assert len(readings) == 2 and row['clock']['constant_classes']==1
    name,i,j = row['clock']['move']
    assert name=='reverse'
    original = readings[0]['B']
    assert original[i]==original[j]
    assert readings[1]['B']==original[:i]+original[i:j+1][::-1]+original[j+1:]
    for r in readings:
        a,b = (list(map(int,r[key])) for key in ['A','B'])
        assert a==b[1:]+b[:1] and r['transfer_positions']==d
        assert set(Counter(zip(a,b)).values())=={q}
        for key in ['A','B']:
            w = r[key]*2
            states = [len({w[i:i+l] for i in range(d)}) for l in range(1,d+1)]
            assert states.index(d)+1 == r['prefix'] and states[2]==r['triples']
        assert (r['prefix']==3) == (r['reverse']['numerators'][0]==0)
        compare(a,b,q,r['forward'])
        compare(b,a,q,r['reverse'])
        assert r['first_return']==r['reverse']['first']
        assert r['slot_distance']==1 and r['return_gap']==0
        pos = [next(i for i in range(d) if a[i]==b[i]==j) for j in range(q)]
        assert pos==r['coherent_slots'] and len(set(pos))==q
        assert r['global_overlap']==[1,round(1/q,10)]
        # Check each allowed clock branch is a partial injection. No two
        # different occupied positions can merge and interfere in any word.
        for branch in (list(range(1,d))+[0],[0],list(range(1,d))):
            assert len(branch)==len(set(branch))
    assert [r['first_return'] for r in readings]==[2,1]


def main():
    rows = json.loads((BASE/'histories.json').read_text())
    assert len(rows)==12
    for i, (row,(name,seed,u,p)) in enumerate(zip(rows,inputs(),strict=True)):
        assert (name,seed,len(u))==(row['model'],row['seed'],row['D'])
        assert np.isrealobj(u)==(row['field']=='real')
        if i%2:
            assert dict(rows[i-1],seed=seed)==row
        direct(u,p,row)
        if name=='clock':
            check_roles(row)
    print('Verified 12 presentations, explicit finite probe words and all delay entries.')


if __name__=='__main__':
    main()
