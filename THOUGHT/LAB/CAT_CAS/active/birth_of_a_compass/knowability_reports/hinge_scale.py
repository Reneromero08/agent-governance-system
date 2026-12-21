"""Post-run audit of calibration, executable ambiguity and growing port count.

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B hinge_scale.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

from hinge import Planner,Compiler,derive,shape
from hinge_check import inspect


def markers():
    # All legal intervals occur by observing every point of agreement.
    e = json.loads(Path(__file__).with_name('hinge_cases.json').read_bytes())
    p = Planner(e['worlds'])
    p.best(p.start,'identity')
    states = {s for s,m in p.cache}
    pairs = {(a,b) for a in p.tables for b in p.tables if a&b==a}
    assert {p.interval(s) for s in states}==pairs and len(states)==len(pairs)
    simple = [s for s in states if p.ready(s,'language')]
    ambiguous = [s for s in simple if not p.ready(s,'uniform')]
    print('intervals, same language, incompatible',len(states),len(simple),len(ambiguous))
    logs = e['logs']
    print('different transcripts',sum(a!=b for a,b in zip(logs['language'],logs['uniform'])))
    for m in logs:
        leaves = set()
        for f,path in zip(p.tables,logs[m],strict=True):
            s = p.start
            for j,b in path:
                assert b == f>>j&1
                s &= p.columns[j] if b else ~p.columns[j]
            assert p.ready(s,m)
            leaves.add(s)
        print(m,'leaf sizes',dict(Counter(s.bit_count() for s in leaves)))
    # Static lower bound. Find a pair differing only on each tested
    # bit whose two languages cannot be decided without that bit.
    needed = {j for j in range(1,15) for a,b in pairs
              if a^b == 1<<j and shape(derive(a,a))!=shape(derive(b,b))}
    print('individually necessary static positions',sorted(needed))
    # Independent wiring challenge from five readings and a sixth probe.
    facts = {1:0,14:0,7:1,11:1,13:1}
    s = sum(1<<i for i,t in enumerate(p.tables)
            if all(t>>j&1==v for j,v in facts.items()))
    assert s in ambiguous and s.bit_count()==8
    lo,hi = p.interval(s)
    rows = [3,5,1]
    c = Compiler(derive(lo,hi),rows,3,Counter())
    assert c.build(7,3) == (None,7)
    # Brute simultaneous six-bit semantic closure of the two endpoints.
    # Each tuple records all three rows at the low and the high gate.
    start = {tuple(x>>i&1 for x in rows*2) for i in range(3)}
    wires = start.copy()
    while True:
        before = tuple(wires)
        for u in product(before,repeat=4):
            col = tuple((lo if j<3 else hi)>>sum(x[j]<<i for i,x in enumerate(u))&1
                        for j in range(6))
            wires.add(col)
        if len(wires)==len(before):
            break
    assert (1,1,0,1,1,0) not in wires
    d,total,j = p.best(s,'uniform')
    assert (d,total,j)==(1,8,3)
    print('challenge',hex(lo),hex(hi),'columns',len(wires),'query',j)
    for reply in (0,1):
        side = s & (p.columns[j] if reply else ~p.columns[j])
        lib = derive(*p.interval(side))
        c = Compiler(lib,rows,3,Counter())
        z,bad = c.build(7,3)
        assert not bad
        for i,t in enumerate(p.tables):
            if side>>i&1:
                inspect(t,rows,3,3,list(c.wires),[z])
        print('reply',reply,'common wiring',list(c.wires),'worlds',side.bit_count())


def vote_check():
    count = 0
    # Directly compute the union of error masks for two positive rows
    # and one negative row, without using the factor-two criterion.
    for n in range(2,10):
        full = (1<<(n+1))-1
        for a in range(1,n):
            def accepted(word,r):
                return bool(word&1) and n-(word>>1).bit_count()<=r
            pos = {full^x for x in range(full+1) if accepted(x,a)}
            double = {x|y for x in pos for y in pos}
            for b in range(a,n):
                neg = {x for x in range(full+1) if not accepted(x,b)}
                valid = any(full^x in neg for x in double)
                assert valid == (b<2*a)
                count += 1
    print('direct mask intervals',count)
    # An independent recurrence of all possible calibration cuts.
    @lru_cache(None)
    def cost(a,b):
        # Search the two disjoint vote groups and a remaining guard block.
        if any(x<=a and b+1-x<=a for x in range(b+2)):
            return 0
        return 1+min(max(cost(a,m),cost(m+1,b)) for m in range(a,b))
    for hi in range(1,129):
        assert cost(1,hi)==(hi.bit_length()-1).bit_length()
    # Sequential feedback, then construct on the entire remaining interval.
    n = 1025
    depths = Counter()
    intervals = set()
    for r in range(1,n):
        def read(votes):
            return int(n-sum(votes)<=r)
        first,last = 0,(n-1).bit_length()-1
        depth = 0
        while first<last:
            pivot = (first+last+1)//2
            if read([0]*(1<<pivot)+[1]*(n-(1<<pivot))):
                first = pivot
            else:
                last = pivot-1
            depth += 1
        depths[depth] += 1
        a,b = 1<<first,min(n-1,(2<<first)-1)
        intervals.add((a,b))
        assert a<=r<=b
        u,v = a,b+1-a
        for g,x,y in product(range(2),repeat=3):
            signals = [x]*u+[y]*v+[g]*(n-u-v)
            assert (g and read(signals)) == (g and (x or y))
    print('votes',n,'intervals',len(intervals),'depths',dict(depths))


if __name__=='__main__':
    assert __debug__
    markers()
    vote_check()
