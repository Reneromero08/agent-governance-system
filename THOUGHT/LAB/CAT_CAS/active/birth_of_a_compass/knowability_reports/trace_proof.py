"""Single-reading optimum for an indicator of a chosen height.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_trace.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering sufficient observations under overlapping interference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible shared lanes and anonymous tokens, no hardware claim
"""
from collections import Counter
from itertools import combinations,product
import json
from pathlib import Path

from audit_trace import Lanes
from trace_sensor import reference


def bound(m,d):
    return max(d,m+2+((m-d)%2),2*m+2-d)


def mixed(m,d):
    s = tuple(range(1,m+1))
    if m<=d:
        return reference(bound(m,d)-m-2)+(0,)+s+(0,)
    u,v = s[:m-d],s[m-d:]
    return u+(0,)+u[::-1]+v+(0,)


def compare_small():
    count = 0
    for n in range(2,6):
        pairs = list(combinations(range(n),2))
        for mask in range(1<<len(pairs)):
            graph = [e for i,e in enumerate(pairs) if mask>>i & 1]
            device = Lanes(n,graph)
            for d in range(11):
                m = n-1
                w = mixed(m,d)
                assert len(w)==bound(m,d)
                independent = not any(0 in e for e in graph)
                light = device.trial(w)==d
                assert light == (independent if m>d-2 else not independent)
                count += 1
    print('small graph / light combinations',count)


def exhaustive():
    # All shorter programs including arbitrary use of the reference edge.
    for m in (1,2):
        n = m+1
        baseline = Lanes(n,[])
        conflicts = [Lanes(n,[(0,x)]) for x in range(1,n)]
        count = 0
        targets = range(7)
        for length in range(max(bound(m,d) for d in targets)):
            for w in product(range(-2,n),repeat=length):
                count += 1
                h = baseline.trial(w)
                alternatives = [t.trial(w) for t in conflicts]
                for d in targets:
                    if length<bound(m,d):
                        assert any((h==d)==(other==d) for other in alternatives)
        print('small exhaustive',m,count)


def ceiling():
    m,d = 12,9
    w = mixed(m,d)
    assert len(w)==bound(m,d)==17 and bound(m+1,d)>17
    assert Lanes(m+1,[]).trial(w)==d
    for b in range(1,m+1):
        assert Lanes(m+1,[(0,b)]).trial(w)!=d
    # Parity counterexample.
    a,b = Lanes(2,[]),Lanes(2,[(0,1)])
    assert a.trial((0,1,0))==1 and b.trial((0,1,0))==3
    print('height-nine word',w)


def totals(rows):
    assert len(rows)==21
    costs = Counter()
    for k in ('seed','orbit'):
        costs.update(rows[0][k])
    for i in range(4):
        costs.update(rows[4+4*i]['calibration']['live'])
    print('prior and reference',dict(costs))
    data = [j for row in rows if row.get('i',5)<4 for j in row.get('jobs',())]
    parity = [j for row in rows if row.get('i')==4 for j in row.get('jobs',())]
    assert len(data)==36 and len(parity)==9
    assert all(x['scores']['live']['status']=='abstain' for x in parity)
    for mode in data[0]['scores']:
        status = Counter(x['scores'][mode]['status'] for x in data)
        assert not status['error']
        bill = sum((Counter(x['scores'][mode]['bill']) for x in data),Counter())
        print(mode,dict(status),dict(bill))
    assert all(x['scores']['live']['status']=='correct' for x in data)
    print('raw adjacent optimum',*[sum(x[k] for x in data) for k in ('raw','adjacent','bound')])
    print('verification',sum((Counter(x['verify']) for x in rows if 'verify' in x),Counter()))


if __name__ == '__main__':
    assert __debug__
    totals(list(map(json.loads,Path(__file__).with_name('trace_stream.jsonl').read_text().splitlines())))
    compare_small()
    exhaustive()
    ceiling()
