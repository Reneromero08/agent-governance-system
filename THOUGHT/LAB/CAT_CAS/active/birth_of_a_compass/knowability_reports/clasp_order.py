"""Post-run theorem checker. Every goal may reverse along the sensor order.

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B clasp_order.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from time import process_time

from clasp import compile_branch,labels
from clasp_check import adaptive,oracle


def bits(m):
    while m:
        b = m & -m
        yield b.bit_length()-1
        m ^= b


def policy(rows,cols,goals,cost):
    # Residual height counts remaining downward changes in ANY output.
    m = len(rows)
    above = [[j for j,y in enumerate(rows) if x!=y and x&y==x] for x in rows]
    decreasing = sorted(range(m),key=lambda i:-rows[i].bit_count())
    def drop(i,j):
        return int(any(y>>i&1 and not y>>j&1 for y in goals))

    @lru_cache(None)
    def heights(domain):
        h = {}
        for i in decreasing:
            if domain>>i&1:
                h[i] = max((h[j]+drop(i,j) for j in above[i] if domain>>j&1),default=0)
        return h

    @lru_cache(None)
    def solve(domain,d):
        cost['states'] += 1
        h = heights(domain)
        top = max(h.values())
        if not top and all(any(not y&domain&~c for c in cols) for y in goals):
            return ()
        if not d or top >= 1<<d:
            return None
        # Any successful yes region lies inside one such maximal region.
        safe = sum(1<<i for i in h if h[i] < (1<<(d-1)))
        for y in sorted({safe&c for c in cols},key=lambda z:(-z.bit_count(),z)):
            if not y or y==domain:
                continue
            no = solve(domain^y,d-1)
            if no is None:
                continue
            yes = solve(y,d-1)
            assert yes is not None
            return y,no,yes
        return None

    for d in range(len(cols)+1):
        plan = solve((1<<m)-1,d)
        if plan is not None:
            return d,plan
    raise AssertionError('distinct inputs always separable')


def deploy(lib,rows,cols,goals,plan,cost):
    def make(t,domain):
        if not t:
            return compile_branch(lib,cols,goals,domain,cost)
        y,left,right = t
        assert all(not (rows[i]&rows[j]==rows[i]) for i in bits(y)
                   for j in bits(domain^y))
        return (compile_branch(lib,cols,[y],domain,cost),
                make(left,domain^y),make(right,y))
    tree = make(plan,(1<<len(rows))-1)
    total = Counter()
    def fire(c,i):
        data = [x>>i&1 for x in cols]
        assert c['domain']>>i&1
        for ports in c['wires']:
            x = sum(data[v]<<p for p,v in enumerate(ports))
            data.append(lib['table'][x])
            total['calls'] += 1
            total['reads'] += lib['reads'][x]
        return [data[k] for k in c['outputs']]
    for i in range(len(rows)):
        node,count = tree,0
        while isinstance(node,tuple):
            q = fire(node[0],i)[0]
            node = node[1+q]
            count += 1
        assert fire(node,i) == [x>>i&1 for x in goals]
        total['worst'] = max(total['worst'],count)
        total['replies'] += count
    return total


def check():
    assert __debug__
    start = process_time()
    lib = json.loads(Path(__file__).with_name('clasp_cases.json').read_bytes())['lib']
    rows = list(range(1,7))
    cols = labels(rows,3)
    bank = tuple(oracle(rows,3,[lib['table']])[2])
    work,dist = Counter(),Counter()

    # An independent oracle allows any generated probe, independent
    # recursively chosen continuations, and separate repairs in each leaf.
    for goals in product(range(64),repeat=2):
        @lru_cache(None)
        def opt(d):
            if all(any(not d&(g^z) for z in bank) for g in goals):
                return 0
            return 1+min(max(opt(d&z),opt(d&~z))
                         for z in bank if d&z and d&~z)
        height,tree = policy(rows,cols,goals,work)
        assert height == opt(63)
        dist[height] += 1
        got = deploy(lib,rows,cols,goals,tree,work)
        assert got['worst']==height
    print('all paired labels',dict(dist),dict(work))

    # Two crossing chains. Compare all semantic questions on this
    # unanchored four-port poset, including labels with multiple drops.
    rows = [1,2,3,5,7,8,10,14]
    cols = labels(rows,4)
    bank = tuple(oracle(rows,4,[lib['table']])[2])
    counts = Counter()
    for g in range(256):
        h,t = policy(rows,cols,[g],work)
        assert h == adaptive(bank,255,g)
        assert deploy(lib,rows,cols,[g],t,work)['worst']==h
        counts[h] += 1
    print('crossing',len(bank),dict(counts))

    # With one true and one false sensor add r variable inputs. Require
    # the kth indicator to turn off once k or more variable inputs are on.
    for r in (2,3,4,5,6):
        rows = [2*x+1 for x in range(1<<r)]
        cols = labels(rows,r+2)
        goals = [sum(1<<x for x in range(1<<r) if x.bit_count()<k)
                 for k in range(1,r+1)]
        h,t = policy(rows,cols,goals,work)
        got = deploy(lib,rows,cols,goals,t,work)
        assert h == r.bit_length() == got['worst']
        print('thresholds',r,'root count',t[0].bit_count(),dict(got))
    print('time',process_time()-start,dict(work))


if __name__=='__main__':
    check()
