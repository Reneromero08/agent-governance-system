"""Check hidden quotient and replay all candidate and winning rival risks.

FRAME: bridge
CONSTRUCTION INPUTS: terminal errors on forced histories and prior natural feedback
VERIFICATION INPUTS: future labels, hidden graph and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B audit90.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct predictive confidence states from erased feedback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
from collections import Counter
import json
import numpy as np
from states90 import HERE, world, natural

if not __debug__:
    raise SystemExit('Use assertions')


def certify(seed,m):
    step,rates = world(seed)
    # Every word corresponds to a reachable pair in this product.
    todo = [(0,m['start'])]
    seen = set()
    while todo:
        i,j = todo.pop()
        if (i,j) in seen:
            continue
        seen.add((i,j))
        todo.extend((step[i,b],m['edges'][j][b]) for b in (0,1))
    assert {i for i,j in seen}==set(range(len(step)))
    # Partition hidden states independently by exact future predictions.
    labels = list(rates)
    while True:
        rows = [(rates[i],labels[a],labels[b]) for i,(a,b) in enumerate(step)]
        refined = [rows.index(r) for r in rows]
        if labels==refined:
            break
        labels = refined
    relation = {(labels[i],j) for i,j in seen}
    assert len(relation)==len(set(labels))==len(m['rates'])==len({j for _,j in seen})
    for i,j in seen:
        assert min(set(rates),key=lambda z:abs(z-m['rates'][j]))==rates[i]
    return len(set(labels)),max(abs(rates[i]-m['rates'][j]) for i,j in seen)


def risk(seed,m,rival):
    train = natural(seed,2)
    e = natural(seed,4)
    cost = simple = 0.
    if rival=='suffix6':
        counts = Counter()
        hits = Counter()
        for stream in train.T.tolist():
            for t,v in enumerate(stream):
                key = tuple(stream[max(0,t-6):t])
                counts[key] += 1
                hits[key] += v
    if rival=='count4':
        count = (np.cumsum(train,axis=0)-train)%4
        probs = [(train[count==i].sum()+.5)/((count==i).sum()+1) for i in range(4)]
    for stream in e.T.tolist():
        s = m['start']
        n = 0
        for t,v in enumerate(stream):
            cost += (m['rates'][s]-v)**2
            if rival=='suffix6':
                key = tuple(stream[max(0,t-6):t])
                p = (hits[key]+.5)/(counts[key]+1)
            elif rival=='count4':
                p = probs[n%4]
            else:
                assert rival=='immediate' and len(m['rates'])==1
                p = m['rates'][0]
            simple += (p-v)**2
            n += v
            s = m['edges'][s][v]
    return cost/e.size,simple/e.size


graphs = json.loads((HERE/'graphs90.json').read_text())
for name,panel in json.loads((HERE/'scores90.json').read_text()).items():
    records = []
    for key,losses in panel['raw'].items():
        m = graphs[key]['final']
        records.append(certify(int(key),m))
        a,b = risk(int(key),m,panel['rival'])
        assert abs(a-losses['final'])<1e-11
        assert abs(b-losses[panel['rival']])<1e-11
    print(name,Counter(k for k,d in records),max(d for k,d in records))
step,rates = world(901000)
for h, expected, risk_after in [('001',3,.07),('010',2,.43)]:
    model = graphs['901000']['final']
    s = model['start']
    for x in h:
        s = model['edges'][s][int(x)]
    assert s == expected
    i = 0
    for x in h:
        i = step[i,int(x)]
    assert rates[i]==.07 and all(rates[j]==risk_after for j in step[i])
    print(h,s,rates[i],risk_after)
