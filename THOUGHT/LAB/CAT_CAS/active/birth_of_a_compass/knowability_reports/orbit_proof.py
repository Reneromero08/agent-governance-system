"""Check the sealed conclusions and an equality-only decoding theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_orbit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing experiment composition and a law for its readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible stacks with opaque scalar meters, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from audit_orbit import scales
from orbit import apply


def recover(n,read,zero,known):
    # Unknowns are opaque, comparable only for equality. A known total
    # need not have a corresponding token if obtained by subtraction.
    def solve(lo,hi,token=None,total=None):
        m = hi-lo
        if total is None:
            total = known.get(token)
        if total in (0,m):
            return (int(total==m),)*m
        if m==1:
            assert token!=zero
            known[token] = 1
            return (1,)
        mid = lo+m//2
        left = read(lo,mid)
        if total is None:
            if left==zero:
                return (0,)*(mid-lo)+solve(mid,hi,token)
            if left==token:
                return solve(lo,mid,token)+(0,)*(hi-mid)
            right = read(mid,hi)
            a,b = solve(lo,mid,left),solve(mid,hi,right)
            assert token not in known
            known[token] = sum(a)+sum(b)
        else:
            a = solve(lo,mid,left)
            b = solve(mid,hi,total=total-sum(a))
        return a+b

    return solve(0,n,read(0,n))


def oracle(bits,lo,hi):
    if sum(bits[lo:hi]) in (0,hi-lo):
        return 0,0
    mid = (lo+hi)//2
    u,v = oracle(bits,lo,mid)
    x,y = oracle(bits,mid,hi)
    return 1+u+x,2*(mid-lo)+1+v+y


def proof_checks():
    cases = 0
    worst = 0
    for n in range(1,13):
        tokens = [object() for _ in range(n+1)]
        for bits in product((0,1),repeat=n):
            queries = []
            def read(i,j):
                queries.append((i,j))
                return tokens[sum(bits[i:j])]
            known = {tokens[0]:0}
            assert recover(n,read,tokens[0],known)==bits
            r,p = oracle(bits,0,n)
            extras = len(queries)-1-r
            assert all(known[t]==i for i,t in enumerate(tokens) if t in known)
            new = sum(v>1 for v in known.values())
            assert 0<=extras<=2*new
            assert sum(2*(j-i)+1 for i,j in queries)<=2*n+1+p+2*new*(2*n+1)
            cases += 1
            worst = max(extras,worst)
    print('opaque binary rows',cases,'largest read excess',worst)
    # Two injective meters agree on every calibration height available
    # in the eight-button bank and disagree on a longer observation.
    def perm(h):
        return {19:21,21:19}.get(h,h)
    assert all(perm(h)==h for h in range(18))
    assert perm(2*9+1)==2*10+1
    # Non-injective parity erases every possible contrast, including
    # the one between independent and common stacks.
    assert all((2*k+1)%2==1 for k in range(65))


def report(rows):
    assert len(rows)==37
    experience = rows[0]['seed']['bill']
    train = [x['training'] for x in rows if 'training' in x]
    jobs = [x for x in rows if 'job' in x and x['index']<6]
    for i,d in enumerate(train):
        trace = d['live']['trace']
        assert trace['rule']==['operand',1,[1,0,1]]
        if i<6:
            model = tuple(map(Fraction,trace['model']))
            assert all(apply(model,Fraction(scales(i,2*k+1)))==scales(i,2*k+3)
                       for k in range(64))
        else:
            assert trace['stop']=='no predictive response law'
        assert d['locked']['trace']['stop']=='program space exhausted'
    assert all(x['job']['exact'] and x['scores']['live']['exact'] for x in jobs)
    assert all(x['scores']['live']['exact'] is None for x in rows
               if x.get('index')==6 and 'scores' in x)
    first = train[0]['live']['trace']
    assert len(first['reject'])==57 and len(first['survivors'])==1
    print('rejections',Counter(r[1][0] for r in first['reject']))
    for mode in jobs[0]['scores']:
        bills = [j['scores'][mode]['bill'] for j in jobs]
        if mode in train[0]:
            bills.extend(x[mode]['bill'] for x in train[:6])
            bills.extend([experience]*(6 if mode=='cold' else 1))
        total = sum((Counter(b) for b in bills),Counter())
        print(mode,sum(bool(j['scores'][mode]['exact']) for j in jobs),
              total['reads'],total['pulses'],total['forks'])
    for kind in ['single','together','six','mixed']:
        print(kind,[(mode,*[sum(j['scores'][mode]['bill'][k] for j in jobs if j['name']==kind)
              for k in ['reads','pulses']]) for mode in ['live','pair','halves','screen']])
    print('deploy',*[sum(x['job'][k] for x in jobs) for k in ['bound','adjacent','output']])
    print('checks',sum((Counter(x['job']['verify']) for x in jobs),Counter()))


if __name__ == '__main__':
    assert __debug__
    report(list(map(json.loads,Path(__file__).with_name('orbit_stream.jsonl').read_text().splitlines())))
    proof_checks()
