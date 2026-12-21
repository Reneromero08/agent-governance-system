"""Independent integer enumeration and orbit checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B necessity_check.py
"""
from itertools import permutations, product, combinations
from collections import Counter
from math import gcd,log2
from pathlib import Path
import json
import numpy as np

assert __debug__
P = tuple(permutations(range(3)))
edges = tuple(permutations(range(3),2))
fields = ['graph','distance','delay','weight','physical']


def sequences(q):
    if q==2:
        for rest in permutations(range(1,8)):
            yield (0,)+rest
    else:
        for tail in product(range(3),repeat=8):
            f = (0,)+tail
            yield tuple(9*((i+f[i//3])%3)+3*(i//3%3)+i//9 for i in range(27))


def cuts(seq,d):
    # Each symbol class is a bit set of time slots. No canonical digit names.
    rows = []
    for col in zip(*seq):
        row = [0]*(max(col)+1)
        for i,x in enumerate(col):
            row[x] |= 1<<i
        rows.append(row)
    mask = (1<<d)-1
    return min(tuple(sorted(tuple(sorted(((v<<t)&mask)|(v>>(d-t)) for v in row))
                            for row in rows)) for t in range(d))


def canonical(m):
    return min(tuple(m[i][j] for i in p for j in p if i!=j) for p in P)


def complete(links):
    for i,j in edges:
        k = 3-i-j
        if (i,j) not in links and not {(i,k),(k,j)}<=links:
            return False
    return True


def certify(q,seq,groups):
    d = len(seq)
    where = {s:i for i,s in enumerate(seq)}
    assert len(where)==d
    rows = []
    weights,errors = [[0]*3 for _ in range(3)],[[0]*3 for _ in range(3)]
    links = set()
    for i,clusters in enumerate(groups):
        for context,g in enumerate(clusters):
            times = [where[s] for s in g]
            later = [seq[(t+1)%d] for t in times]
            for j,column in enumerate(zip(*later)):
                errors[i][j] += q-max(Counter(column).values())
                weights[i][j] += sum(x!=y for x,y in combinations(column,2))
                if len(set(column))>1 and i!=j:
                    links.add((i,j))
            rows.append((i,context,times))
    if not complete(links):
        return None
    crit = all(not complete(links-{edge}) for edge in links)
    dist = [[0 if i==j else 1 if (i,j) in links else 2 for j in range(3)] for i in range(3)]
    graph = [[int((i,j) in links) for j in range(3)] for i in range(3)]
    delay = [[99]*3 for _ in range(3)]
    passes = [[],[]]
    for i,context,times in rows:
        one = False
        for t in range(1,d+1):
            cols = list(zip(*(seq[(x+t)%d] for x in times)))
            for j,col in enumerate(cols):
                if len(set(col))>1:
                    delay[i][j] = min(t,delay[i][j])
            all_read = all(len(set(col))==q for col in cols)
            if t==1:
                one = all_read
            if t<=2 and one and all_read:
                passes[t-1].append((i,context,times))
            if t>=2 and max(delay[i])<=t:
                break
    signatures = tuple(canonical(m) for m in (graph,dist,delay,weights))+(cuts(seq,d),)
    return crit,passes,signatures,dict(graph=graph,distance=dist,delay=delay,weight=weights,errors=errors)


def census(q,study):
    d=q**3
    assert study['offsets']==dict(Counter(str(gcd(i,d)) for i in range(d)))
    digits = list(product(range(q),repeat=3))
    groups = []
    for i in range(3):
        g = {}
        for s in digits:
            g.setdefault(s[:i]+s[i+1:],[]).append(s)
        groups.append(list(g.values()))
    wanted = {}
    for family in study['filters'].values():
        for k in ['base','one','two','best']:
            for sample in family[k].get('witnesses',[]):
                wanted[sample['index']]=sample
    for w in study['structure'].get('prior',[]):
        wanted[w['index']]=w
    output = []
    for index,order in enumerate(sequences(q)):
        seq=[digits[n] for n in order]
        result=certify(q,seq,groups)
        if result is None:
            continue
        crit,passes,signatures,mats=result
        if index in wanted:
            w=wanted.pop(index)
            assert list(order)==w['slots']
            assert all(value==w[key] for key,value in mats.items())
        output.append((index,crit,passes,signatures))
    assert not wanted and index+1==study['labels']
    for name,r in study['filters'].items():
        eligible = [row for row in output if name=='recursive' or row[1]]
        hist = Counter(len(v[2][0]) for v in eligible)
        peak = max(hist,default=None)
        assert {str(k):v for k,v in hist.items()}==r['histogram'] and peak==r['maximum']
        for k in ['base','one','two','best']:
            keep=[v for v in eligible if k=='base' or (k=='one' and v[2][0])
                  or (k=='two' and v[2][1]) or (k=='best' and peak and len(v[2][0])==peak)]
            assert len(keep)==r[k]['labelings']
            for j,field in enumerate(fields):
                assert len({row[3][j] for row in keep})==r[k][field]
            if k=='base':
                assert all(r[k][field]==study['structure'][name][field] for field in fields)
            if k!='base' and keep:
                c=r[k]['control']
                a,b,times=keep[0][2][int(k=='two')][0]
                assert [a,b,times]==[c['axis'],c['context'],c['visits']]
                slots=r[k]['witnesses'][0]['slots']
                assert [slots[(t+1)%d] for t in times]==c['outputs']
                # Only the diagonal terms of the superposition survive
                # tracing any one factor when all output symbols differ.
                words=[digits[x] for x in c['outputs']]
                assert all(len(set(col))==q for col in zip(*words))
                np.testing.assert_allclose([c['bits_per_fragment'],c['whole_pure'],
                                            c['whole_mixture']],[log2(q),2*log2(q),log2(q)])
    print('Verified',study['labels'],'cyclic labelings at q =',q,flush=True)


if __name__=='__main__':
    data=json.loads(Path(__file__).with_name('necessity.json').read_text())
    assert len(data['presentations'])==6
    for p in data['presentations']:
        d=p['d']
        phases=np.exp(.61j*np.sin(2*np.pi*np.arange(d)/d))
        weights=abs(np.fft.fft(phases)/d)**2
        assert weights[0]>0 and weights[1]>0
        np.testing.assert_allclose(max(weights),p['max_overlap'],atol=1.e-8)
    for q in (2,3):
        census(q,data['study'][str(q)])
