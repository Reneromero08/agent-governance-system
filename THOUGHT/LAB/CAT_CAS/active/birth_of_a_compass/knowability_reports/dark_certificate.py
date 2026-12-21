"""Post-run theorem check, no feedback to training or new model selection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B dark_certificate.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof
"""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json
from audit_growth import bench, counterexample
from audit_transport import cases, load_laws
from transport import solve
from growth import mix, readout


def certificate(run,ask):
    m = run['model']
    labels = m['samples']
    probes = run['probes']
    def identify(t):
        return tuple(ask(readout(p,t)) for p in probes)
    colors = [identify(t) for t in labels]
    assert len(set(colors))==len(labels)
    assert all(sum(bits)==1 for bits in zip(*colors))
    d, = [i for i,c in enumerate(colors) if not any(c)]
    assert all(len(set(col))==len(col) for col in zip(*m['table']))
    tests = [(q,i) for q,i in zip('ab',m['stocks'])]
    tests.extend((mix(x,y),m['table'][i][j]) for i,x in enumerate(labels)
                 for j,y in enumerate(labels))
    assert all(identify(q)==colors[i] for q,i in tests)
    # All this evidence came from the sealed learner. Ask only a new
    # probe on the preparations assigned the all-zero signature.
    for j,k in enumerate(m['table'][d]):
        if k!=d:
            old = probes[colors[k].index(1)]
            new = readout(old,mix('?',labels[j]))
            assert ask(readout(new,labels[d]))
            for q,i in tests:
                if i==d and not ask(readout(new,q)):
                    return 'refuted',d,new,q
            return 'certified',d,new,None
    return 'open',d,None,None


def extend(m,d,n):
    # Split the isolated all-dark class into a long clock. Through n-1
    # combinations no recipe can supply its last tick on the right.
    size = len(m['samples'])
    assert m['stocks']==[0,d] and m['lamp']==[1]+[0]*(size-1)
    assert all(x==d for x in m['table'][d])
    chain = [d]+list(range(size,size+n))
    cycle = dict(zip(chain,chain[1:]+chain[:1]))
    out = []
    for j in range(size+n):
        p = [cycle[i] if i in cycle else m['table'][i][j if j<size else d]
             for i in range(size+n)]
        if j==chain[-1]:
            other = p.index(0) if p[0]!=0 else d
            p[other],p[0] = p[0],p[other]
        assert sorted(p)==list(range(size+n))
        out.append(tuple(p))
    assert (out[chain[-1]][0]==0)!=(m['table'][0][d]==0)
    return tuple(out)


def main():
    saved = json.loads(Path(__file__).with_name('transport_results.json').read_text())
    law = load_laws()['native'][0]
    totals = defaultdict(Counter)
    mode = 'learn'
    for family,i,w in cases():
        if family=='cycle' and i==3:
            mode = 'learn'
        lamp = bench(w)
        known = {}
        def ask(q):
            if q not in known:
                known[q] = lamp(q)
            return known[q]
        r = solve(ask,law,mode)
        mode = 'stream' if r['stream'] else mode
        t = totals[family]
        if r['model'] is None:
            t['cap']+=1
            continue
        original = set(known)
        status,d,p,bad = certificate(r,ask)
        new = known.keys()-original
        if p is None:
            assert not new
        else:
            assert all(q.startswith('+') for q in new)
        extra = sum(2*q.count('+') for q in new)
        assert r['operations']+extra<=2000000 and len(known)<=25000
        assert all(q.count('+')<=128 for q in new)
        t['extra reads'] += len(new)
        t['extra ops'] += extra
        correct = counterexample(w,r['model']) is None
        assert saved[family]['live']['status'][i-(3 if family=='cycle' else 0)]==('Y' if correct else 'N')
        if status=='open':
            t['open exact' if correct else 'open wrong'] += 1
            if correct:
                # Complete the prediction table itself as a hidden world,
                # then check every previously asked recipe against a twin.
                n = 1+max(q.count('+') for q in known)
                twin = bench(extend(r['model'],d,n))
                assert all(twin(q)==v for q,v in known.items())
                q = 'b'
                for _ in range(n):
                    q = mix(q,'a')
                assert twin(mix('a',q)) != int(r['model']['table'][0][d]==0)
        else:
            assert (status=='certified')==correct
            t[status] += 1
    for family,t in totals.items():
        print(family,dict(t))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()
