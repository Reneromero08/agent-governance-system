"""Independent permutation replay and streamed prefix counts.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_return_heads
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error bundle_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from endpoint_audit import P, E, G, step
from pull_audit import work

if not __debug__:
    raise RuntimeError("assertions required")
HERE = Path(__file__).resolve().parent
R = json.loads((HERE/'bundle_receipt.json').read_text())
I = {p:i for i,p in enumerate(P)}
TABLE = [{(p,b):step(p,b,s) for p in P for b in (0,1)} for s in (0,1)]


def explicit(x):
    y = list(x)
    p = E
    heads = []
    for r in range(len(x)):
        law = TABLE[r%2]
        for j in range(len(x))[::1-2*(r%2)]:
            p,y[j] = law[p,y[j]]
        if r%2:
            heads.append(I[p])
    return I[p],tuple(y),heads


def law_check():
    assert [a['w'] for a in R['law']] == list(range(1,9))
    for a in R['law']:
        w = a['w']
        order, flip = Counter(),Counter()
        for x in product(range(2),repeat=w):
            for start in P:
                p = start
                mids = []
                for b in x:
                    p,v = TABLE[0][p,b]
                    mids.append(v)
                wrong = p
                for v in mids:
                    wrong = TABLE[1][wrong,v][0]
                changed = False
                for v in reversed(mids):
                    prev = p
                    p,b = TABLE[1][p,v]
                    changed |= b != (v ^ (prev[2] == 4 or (prev[4] > prev[3] and prev[1] != 1)))
                order['rejected' if p != wrong else 'unchanged'] += 1
                flip['wrong' if changed else 'unchanged'] += 1
        assert order == a['order'] and flip == a['flip'] and a['cases'] == 120 << w


def census(a):
    w = a['w']
    m = w//2
    # As inputs advance lexicographically, clear the set on every new prefix.
    seen = [set() for _ in range(w)]
    maxima = [0]*w
    seeds = [set() for _ in range(m+1)]
    h = sha256()
    for n,x in enumerate(product((0,1),repeat=w)):
        q,y,path = explicit(x)
        h.update(bytes((q,*y,*path)))
        code = 0
        seeds[0].add(code)
        for j,p in enumerate(path):
            code = code*120+p
            seeds[j+1].add(code)
        out = 0
        for j,b in enumerate(y):
            if n % (1 << (w-j-1)) == 0:
                seen[j].clear()
            out = 2*out+b
            seen[j].add(out)
            maxima[j] = max(maxima[j],len(seen[j]))
    assert a['sha256'] == h.hexdigest()
    assert a['patterns'] == list(map(len,seeds)) and maxima == a['cuts']
    # Shift maps output position i to (i+m) mod (w+1), including the head.
    for k in range(1,w+1):
        free = sum(k <= (i+m)%(w+1) < w for i in range(k))
        assert a['rotation'][k-1] == 1 << free
    assert a['seed_fault'] == ({'rejected':1 << w} if 2 <= w <= 12 else {})


def transfer():
    rng = Random(22041120)
    assert [a['w'] for a in R['transfer']] == [8,16,32,64,128]
    setup = sum(next(j+1 for j,b in enumerate(P) if tuple(g[i] for i in b) == E)
                for g in G[1])
    for a in R['transfer']:
        w = a['w']
        m = w//2
        h = sha256()
        for i in range(11):
            bits = format(rng.getrandbits(w),f'0{w}b')[::-1] if i < 8 else (
                '0'*w,'1'*w,'01'*m)[i-8]
            x = tuple(map(int,bits))
            q,y,path = explicit(x)
            h.update(bytes((*x,q,*y,*path)))
        assert a['sha256'] == h.hexdigest() and a['cases'] == 11
        work(w,a['literal'])
        k = w.bit_length()
        assert a['joint'] == dict(peak=21*m+6*k+68, inverse_checks=setup,
            scans=m+1, reads=w*(m+1), checks=m*(m+1)//2, seeds=m,
            pair_cells=w*m*(m+1)//2, products=w*m*(m+3)+m, predicates=w*m*(m+2))
        assert a['direct'] == dict(bare=w+7, peak=w+6*k+32, products=w*w,
                                   predicates=w*w, reads=w)


if __name__ == '__main__':
    law_check()
    assert [a['w'] for a in R['census']] == [*range(1,13),14,16]
    for a in R['census']:
        census(a)
    transfer()
    print('PASS direct group law, all return prefix and cut counts, costs and 55 fresh/control cases')
