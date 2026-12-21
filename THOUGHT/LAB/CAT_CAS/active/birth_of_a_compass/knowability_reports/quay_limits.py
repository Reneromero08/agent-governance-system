"""Independent challenges for lost sensors, compulsory access and transfer.

FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
"""
from collections import Counter
from fractions import Fraction as Q
from math import gcd,lcm
import json
import sys

from audit_vantage import ROOT,pack,digest
from audit_graft import seal
from quay_check import apply,dot,lines,unit


PIN = 'cb29dd2f9afaa6e72f7067bff7249c088f45042f550f24a3de0c6fb614b370cb'


def null(rows,n):
    a = [list(r) for r in rows if any(r)]
    assert all(len(r)==n for r in a)
    pivots = []
    for j in range(n):
        k = len(pivots)
        i = next((i for i in range(k,len(a)) if a[i][j]),None)
        if i is None:
            continue
        pivots.append(j)
        a[i],a[k] = a[k],a[i]
        for i in range(k+1,len(a)):
            if a[i][j]:
                x,y = a[k][j],a[i][j]
                v = [x*p-y*q for p,q in zip(a[i],a[k])]
                g = gcd(*v)
                a[i] = [z//g for z in v] if g else v
    result = []
    for free in range(n):
        if free in pivots:
            continue
        v = [0]*n
        v[free] = 1
        for i in reversed(range(len(pivots))):
            j = pivots[i]
            v[j] = -Q(dot(a[i],v),a[i][j])
        scale = lcm(*(Q(z).denominator for z in v))
        result.append([int(z*scale) for z in v])
    return result


def facts(n,log):
    # Include information from successful launches, even when deleting
    # an earlier device would have left the learner unsure of legality.
    fields,rows = [],[]
    for event in log:
        kind,v,answer = event
        if kind=='read':
            current = [sum(col) for col in zip(*fields)]
            rows.append([x*y for x in v for y in current])
        else:
            for h in fields:
                rows.append([x*y for x in v for y in h])
            fields.append(answer)
    return rows,fields


def obstruction(g,rows,signals):
    n = len(g)
    variations = null(rows,n*n)
    normals = [apply(g,y) for y in signals]
    for v in variations:
        delta = [v[i:i+n] for i in range(0,n*n,n)]
        normals.extend(apply(delta,y) for y in signals)
    return null(normals,n),len(variations)


def cuts(g,log):
    # At the first specimen, drop the last paid probe at each cut.
    # A rank-one change of decoder shifts response k by z and k+1 by
    # -z. Use dual coordinates of the actual independent launches.
    n = len(g)
    u = [e[1] for e in log if e[0]=='launch']
    y = [e[2] for e in log if e[0]=='launch']
    h = [apply(g,r) for r in y]
    probes = []
    for e in log:
        if e[0]=='launch':
            probes.append([])
        else:
            probes[-1].append(e[1])
    result = []
    for i in range(n-1):
        retained = probes[i][:-1]
        # A lost component of the newest response along an untested
        # direction can change the legal subspace.
        z = next(a for a in null(retained,n) if any(dot(a,v)
                     for v in null(h[:i+1],n)))
        if i==n-2:
            assert len(null(h[:i+1]+[z],n))==0
            result.append(dict(phase=i+1,immediate=True,z=z))
            continue
        assert not dot(z,u[i+1])
        assert all(dot(w,h[i])==0 for w in u[i+1:])
        # Find a covector on replies giving 1,-1,0 elsewhere up to scale.
        constraints = [r for j,r in enumerate(y) if j not in (i,i+1)]
        constraints.append([a+b for a,b in zip(y[i],y[i+1])])
        w, = null(constraints,n)
        signs = [dot(w,r) for r in y]
        assert signs[i] and signs[i]==-signs[i+1] and sum(map(bool,signs))==2
        assert all(dot(z,v)==0 for v in retained)
        assert any(dot(z,v) for v in u[i+2:])
        assert not null(u,n)
        # Future admissible inputs span exactly the remaining tail.
        tail = null(h[:i+2],n)
        assert len(tail)==n-i-2 and len(null(h[:i+2]+[z],n))==len(tail)-1
        assert all(not dot(a,b) for a in h[:i+2] for b in u[i+2:])
        result.append(dict(phase=i+1,immediate=False,z=z,w=w))
    return result


def fork():
    # Unknown rank-one shear. Signed pilot answers above are gathered
    # on one complete identity specimen and part of a second one.
    e = unit(4)
    plus = [1,1,0,0]
    minus = [1,-1,0,0]
    source = []
    total = [0]*4
    for i,v in enumerate([e[2],e[3],plus,minus]):
        source.append(['launch',v,v])
        total = [x+y for x,y in zip(total,v)]
        if i<3:
            source.extend(['read',q,dot(total,q)] for q in e)
    prefix = [['launch',e[0],e[0]]]+[['read',q,dot(q,e[0])] for q in e[:3]]
    rows,_ = facts(4,source)
    prior,sigs = facts(4,prefix)
    rows += prior
    direction, = null(rows,16)
    assert direction[:12]==[0]*12 and direction[12:]==[-1,1,0,0]
    safe,_ = obstruction(e,rows,sigs)
    assert safe==e[1:3]
    # A full aggregate meter in the bad branch gives no new equation.
    stuck = []
    for extra in ([e[1]],[e[1],e[2]]):
        signals = sigs+extra
        v = [sum(col) for col in zip(*signals)]
        more = [[a*b for a in q for b in v] for q in e]
        remain,d = obstruction(e,rows+more,signals)
        assert d==1
        stuck.append(remain)
    assert stuck==[[e[2]],[]]
    good = e[0][:]
    good[2] = 1
    assert not null(rows+[[a*b for a in e[3] for b in good]],16)
    for s in (0,1):
        g = unit(4)
        g[3][:2] = [s,-s]
        for j,event in enumerate(source):
            earlier = [t[2] for t in source[:j] if t[0]=='launch']
            if event[0]=='launch':
                assert all(dot(event[1],apply(g,r))==0 for r in earlier)
            else:
                assert event[2]==sum(dot(event[1],apply(g,r)) for r in earlier)
        assert dot(e[3],apply(g,good))==s
        route = [e[0],e[2],e[1],[-s,s,0,1]]
        assert all(dot(v,apply(g,b))==0 for j,v in enumerate(route) for b in route[:j])
        assert not null(route,4)
    return dict(safe=safe,lost=stuck,free=direction)


def main(record):
    raw = (ROOT/'quay_stream.jsonl').read_bytes()
    assert digest(raw)==PIN
    ledger = list(map(json.loads,raw.splitlines()))
    assert len(ledger)==104
    checks = []
    costs = Counter()
    for i,(n,g,_) in enumerate(lines()):
        cases = ledger[8*i:8*i+8]
        data = dict(line=i,n=n,phases=cuts(g,cases[0]['live']['log']),refusals=[])
        checks.append(data)
        known = []
        source = []
        for j,row in enumerate(cases):
            assert row['live']['log']==row['interpolate']['log']
            live,_ = facts(n,row['live']['log'])
            if row['live']['queries']:
                source.append(live)
            val = row['greedy']
            more,signals = facts(n,val['log'])
            known += more
            if val['status']=='refused':
                legal,dim = obstruction(g,known,signals)
                assert not legal and dim
                total = [sum(col) for col in zip(*signals)]
                all_more = [[x*y for x in a for y in total] for a in unit(n)]
                assert len(null(known+all_more,n*n))==dim
                data['refusals'].append([j,dim])
                costs['lost'] += 1
        data['full_missing'] = len(null(sum(source,[]),n*n))
        data['ablate'] = [len(null(sum(source[:j]+source[j+1:],[]),n*n))
                          for j in range(len(source))]
        costs['immediate'] += sum(q['immediate'] for q in data['phases'])
        costs['later'] += sum(not q['immediate'] for q in data['phases'])
    proof = dict(cases=checks,fork=fork())
    seal('quay_limits.json',pack(proof)+b'\n',record)
    print(costs,[(d['line'],d['full_missing'],d['ablate']) for d in checks])


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['check'],['record'])
    main(sys.argv[1]=='record')
