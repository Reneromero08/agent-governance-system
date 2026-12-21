"""Post-run theory check on sealed transcripts. No new readings.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B cedar_limit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from itertools import islice
import json
from pathlib import Path
from cedar_check import combine,reconstruct,literal,variables
from cedar_induce import worlds


def counts(t):
    """Numbers of minimal true and maximal false assignments."""
    if isinstance(t,int):
        return 1,1
    op,a,b = t
    x,y = counts(a)
    u,v = counts(b)
    return (x*u,y+v) if op=='and' else (x+u,y*v)


def sensitivity(t,x):
    if isinstance(t,int):
        return int(bool(x&t)),t
    op,a,b = t
    l,i = sensitivity(a,x)
    r,j = sensitivity(b,x)
    neutral = int(op=='and')
    return (l if r==neutral else r),((i if r==neutral else 0)|(j if l==neutral else 0))


def extreme(t,x,u):
    y,critical = sensitivity(t,x)
    return critical==(x if y else u^x)


def certificates(t,value):
    # Sets of ones for minimal successes, or zeros for maximal failures.
    if isinstance(t,int):
        yield t
        return
    op,a,b = t
    if value==int(op=='and'):
        for i in certificates(a,value):
            for j in certificates(b,value):
                yield i|j
    else:
        yield from certificates(a,value)
        yield from certificates(b,value)


def audit(t,n,seen):
    u = (1<<n)-1
    total = sum(counts(t))
    paid = sum(extreme(t,x,u) for x in seen)
    missing = total-paid
    assert missing>=0
    witness = None
    if missing:
        for v in (1,0):
            for support in islice(certificates(t,v),paid+1):
                x = support if v else u^support
                if x not in seen:
                    assert extreme(t,x,u) and literal(t,x)==v
                    witness = x
                    break
            if witness is not None:
                break
        assert witness is not None
    return total,paid,missing,witness


def main():
    for n in range(1,6):
        u = (1<<n)-1
        for t in worlds(n).values():
            levels = [set(),set()]
            for x in range(u+1):
                y = literal(t,x)
                support = x if y else u^x
                on_edge = all(literal(t,x^i)!=y for i in variables(support))
                assert on_edge==extreme(t,x,u)
                if on_edge:
                    levels[y].add(support)
            assert counts(t)==(len(levels[1]),len(levels[0]))
            for v in (0,1):
                assert levels[v]==set(certificates(t,v))
    j = json.loads(Path(__file__).with_name('cedar_stream.json').read_bytes())
    f = j['outside']
    def model(record):
        return combine('or',[reconstruct(node) for node in record['program']])
    assert audit(model(f),3,dict(f['observed']))[2:]==(1,1)
    for i,row in enumerate(j['cases']):
        a = row['live']
        n = row['n']
        total,paid,missing,w = audit(model(a),n,dict(a['reads']))
        print(i+1,n,total,paid,missing,w,'fits',missing+len(a['reads'])<=row['cap'])


if __name__=='__main__':
    assert __debug__
    main()
