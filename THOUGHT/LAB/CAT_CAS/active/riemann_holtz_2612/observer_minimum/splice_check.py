"""Exact suffix partitions, matched relays and full differential replay.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_observable_splice
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error splice_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError('require assertions')
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
S = core.S5


def refine(edges, turn=False, stream=True):
    # Every refinement adds one more bit of possible continuation.
    color = [int(turn and s%121==0) for s in range(len(edges))]
    counts = [len(set(color))]
    while True:
        table = {}
        new = []
        for s, ((a,x),(b,y)) in enumerate(edges):
            key = color[s], color[a], color[b], stream and x, stream and y
            new.append(table.setdefault(key,len(table)))
        counts.append(len(table))
        if counts[-1] == counts[-2]:
            return counts
        color = new


def reach(edges, initial):
    seen = set(initial)
    todo = list(seen)
    while todo:
        for t in edges[todo.pop()]:
            if t not in seen:
                todo.append(t)
                seen.add(t)
    return len(seen)


def probe(pair):
    # Each level stores the two current pair indices and initial label.
    levels = [[(b,b*120+c,b*120+c) for b,c in product(range(120),repeat=2)]]
    traces = [0]*14400
    counts = []
    for _ in range(8):
        children = []
        for group in levels:
            for x in (0,1):
                out = []
                for s,t,i in group:
                    a,v = pair[s][x]
                    b,y = pair[t][v]
                    traces[i] = 2*traces[i]+y
                    out.append((a,b,i))
                children.append(out)
        counts.append(len(set(traces)))
        if counts[-1] == len(traces):
            break
        levels = children
    return counts


def mask():
    def rot(a):
        return a//2+64*(a&1)
    edges = [[(rot(a)*128+rot(b),x^(a&1)^(b&1)) for x in (0,1)]
             for a,b in product(range(128),repeat=2)]
    quotient = refine(edges)
    assert quotient == [1,2,4,8,16,32,64,128,128]
    rng = Random(531)
    checks = {}
    for k in (1,2,4,8,16,32,64):
        leaves = [rng.randrange(128) for _ in range(k)]
        a = 0
        for val in leaves:
            a ^= val
        for tick in range(70):
            x = y = rng.getrandbits(1)
            for i,v in enumerate(leaves):
                y ^= v&1
                leaves[i] = rot(v)
            assert y == x^(a&1)
            a = rot(a)
        checks[k] = tick+1
    return dict(quotient=quotient,ticks=checks)


def partitions():
    inv = [S.mul[g].index(0) for g in (S.gR0,S.gR1)]
    left = [[S.step_lr(p,x) for x in (0,1)] for p in range(120)]
    right = [[(S.mul[q][inv[v]],v^S.nlR[q]) for v in (0,1)] for q in range(120)]
    pair = []
    pred = [[] for _ in range(14400)]
    for p,q in product(range(120),repeat=2):
        row = []
        for a,v in left[p]:
            b,y = right[q][v]
            row.append((120*a+b,y))
            pred[120*a+b].append(120*p+q)
        pair.append(row)
    return dict(left=refine(left),right=refine(right),stream=refine(pair),
                turn=refine(pair,True,False),both=refine(pair,True),
                reachable=reach([[a,b] for (a,_),(b,_) in pair],[0]),
                completable=reach(pred,range(0,14400,121)),shared=probe(pair),mask=mask())


from candidates import cand_s5_splice as alg, cand_s5_bundle as flat


class Wire(list):
    def __init__(self, seed):
        super().__init__([seed])
        self.reads = self.writes = 0

    def __getitem__(self, i):
        self.reads += 1
        return super().__getitem__(i)

    def __setitem__(self, i, v):
        self.writes += 1
        super().__setitem__(i,v)


def costs(w,t):
    m = t//2
    h = max(0,m-1).bit_length()
    k = max(w,t,1).bit_length()
    visits = w*m*(m+1)//2
    columns = w*m
    base = 21*m+6*k+68
    tree = base+h*(3*k+4)
    return dict(heads=14*m,seeds=7*m,driver=6*k+68,depth=h,stack=tree-base,
                direct=w+6*k+32,bare=w+7,flat=base,clean=tree,dirty=tree+1,
                source=w*(m+1),pairs=visits,internal=visits-columns,
                products=2*(visits+columns)+m+w*(t&1),turns=visits//w,
                inverse_tests=sum(S.mul[g].index(0)+1 for g in (S.gR0,S.gR1)),
                restores=columns,reads=2*visits+3*columns,writes=2*visits+columns)


def compare(x,t,d):
    expected = core.oracle_balanced_s5_pingpong(x,t)
    for fn,key in ((core._baseline_direct_s5,'bare'),(flat.solve_balanced_s5_pingpong,'flat')):
        meter = core.SpaceMeter()
        assert fn(x,t,S,meter) == expected
        meter.assert_balanced()
        assert meter.peak_total_bits == d[key]
    for seed in (None,0,1):
        checked = 0

        def check(value):
            nonlocal checked
            assert value == seed
            checked += 1

        wire = None if seed is None else Wire(seed)
        meter = core.SpaceMeter()
        actual = alg.evaluate(x,t,S,meter,wire,check if wire else None)
        assert actual == expected
        meter.assert_balanced()
        assert meter.peak_total_bits == d['dirty' if wire else 'clean']
        assert meter.peak_depth == d['depth'] and meter.total_calls == d['internal']
        if wire:
            assert wire == [seed] and checked == d['restores']
            assert wire.reads-checked == d['reads'] and wire.writes == d['writes']
    return expected


def broken(x,t,expected,seed,mode):
    meter = core.SpaceMeter()
    wire = [seed]
    def check(value):
        if value != seed:
            raise ValueError("bank")
    try:
        got = alg.evaluate(x,t,S,meter,wire,check,mode)
    except ValueError as failure:
        assert str(failure) in ('turn','bank')
        return str(failure)
    finally:
        meter.assert_balanced()
    return 'answer' if got != expected else 'silent'


def small():
    rows = []
    for w in range(1,11):
        d = costs(w,w)
        faults = {'repair':Counter(),'link':Counter()}
        digest = sha256()
        for x in product(range(2),repeat=w):
            expected = compare(x,w,d)
            digest.update(bytes([*x,expected[0],*expected[1]]))
            for mode,minw in [('repair',2),('link',4)]:
                if w >= minw:
                    for seed in (0,1):
                        faults[mode][broken(x,w,expected,seed,mode)] += 1
        rows.append(dict(w=w,n=2**w,faults=faults,digest=digest.hexdigest(),cost=d))
    assert sum(row['faults']['repair']['bank'] for row in rows)
    assert sum(row['faults']['link']['answer']+row['faults']['link']['turn'] for row in rows)
    return rows


def transfer():
    rng = Random(22051115)

    def fresh(w):
        z = rng.getrandbits(w)
        return tuple(z>>i&1 for i in range(w))

    def block(w,t,words):
        d = costs(w,t)
        digest = sha256()
        for x in words:
            q,y = compare(x,t,d)
            digest.update(bytes([*x,q,*y]))
        return dict(w=w,t=t,n=len(words),digest=digest.hexdigest(),cost=d)

    main = []
    for w in (8,16,32,64,128):
        words = [fresh(w) for _ in range(8)] + [(0,)*w,(1,)*w,(0,1)*(w//2)]
        main.append(block(w,w,words))
    x = fresh(128)
    return dict(balanced=main,doubling=[block(128,2*m,[x]) for m in (1,2,4,8,16,32,64)])


def main():
    files = [Path(__file__),Path(core.__file__),Path(alg.__file__),Path(flat.__file__),
             HERE/'SPLICE.md', HERE/'splice_audit.py', HERE/'endpoint_audit.py',
             HERE/'endpoint_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  partitions=partitions(),small=small(),transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'splice_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if path.read_text() != data:
            raise ValueError('receipt mismatch')
    else:
        raise SystemExit("use --record or --verify")
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
