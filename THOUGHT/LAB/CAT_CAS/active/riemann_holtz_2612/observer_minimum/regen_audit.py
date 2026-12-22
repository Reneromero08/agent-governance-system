"""Independent tuple actions, subset projections and backward parity transfer.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: reversible_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error regen_audit.py
"""
from collections import Counter
from hashlib import sha256
import json
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random
from endpoint_audit import E, G, P, step

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('regen_receipt.json').read_text())
INDEX = {p:i for i,p in enumerate(P)}
TABLE = [{(p,b):step(p,b,s) for p in P for b in (0,1)} for s in (0,1)]


def evolve(x):
    tape = list(x)
    p = E
    turns = []
    for r in range(len(x)):
        law = TABLE[r%2]
        for j in range(len(x))[::1-2*(r%2)]:
            p,tape[j] = law[p,tape[j]]
        turns.append(INDEX[p])
    return tuple(tape),tuple(turns)


def backward():
    # Five output indicators packed into a mask. Add one symbol BEFORE
    # the arbitrary suffix already represented by each indicator.
    keys = list(product(P,range(5)))
    vertices = {s:i for i,s in enumerate(keys)}
    values = [1 << p[h] for p,h in keys]
    successors = []
    for p,h in keys:
        items = []
        for b in range(2):
            a,v = step(p,b,0)
            items.append(vertices[a,G[1][v][h]])
        successors.append(items)
    masks = []
    for w in range(1,1201):
        values = [values[a]^values[b] for a,b in successors]
        if w%2 == 0:
            masks.append(values[vertices[E,0]])
    assert len(keys) == 600 and masks[-1] == 27
    assert R['obstruction'] == dict(dimension=len(keys),even_masks=masks)


def bound(values):
    return [max([0]+[(d-1).bit_length()-k*r for k,d in enumerate(values)]) for r in range(8)]


def subset(row):
    w = row['w']
    m = w//2
    turns = [evolve(x)[1][1::2] for x in product((0,1),repeat=w)]
    counts = [0]*5
    for seq in turns:
        counts[P[seq[0]][0]] += 1
    assert row['parity_mask'] == sum((n%2)<<j for j,n in enumerate(counts))
    best = [1]+[0]*m
    prefix = best.copy()
    arg = [()]*(m+1)
    for mask in range(1,1<<m):
        idx = tuple(i for i in range(m) if mask >> i & 1)
        k = len(idx)
        n = len(set(map(itemgetter(*idx),turns)))
        if n > best[k] or (n == best[k] and idx < arg[k]):
            best[k],arg[k] = n,idx
        if mask == (1<<k)-1:
            prefix[k] = n
    assert row['subsets'] == [dict(prefix=prefix[k],best=best[k],first=[j+1 for j in arg[k]])
                               for k in range(m+1)]
    assert bound(best) == row['best'] and bound(prefix) == row['prefix']
    assert row['constant'] == [0]*8 and row['shift'] == [m]+[0]*7
    assert row['fields'] == [(w//7)*(7-r)+max(0,w%7-r) for r in range(8)]


def check_small():
    for a in R['small']:
        w = a['w']
        c = Counter()
        for x in product(range(2),repeat=w):
            y,turns = evolve(x)
            full = w*(w+1)//2 + (w if w%2 == 0 else 0)
            c['full_cells'] += full*w
            for pair in range(1,w//2+1):
                c['requests'] += 1
                c['cold_cells'] += w*pair*(2*pair+1)
            # Each earlier turn meets the zeroed successor at the opposite edge.
            c['rejected' if any(turns[:-1]) else 'unchanged'] += 1
        assert a['counts'] == c and a['words'] == 1 << w


def check_transfer():
    rng = Random(22042525)
    setup = sum(next(j+1 for j,p in enumerate(P) if tuple(g[i] for i in p) == E)
                for pair in G for g in pair)
    assert [a['w'] for a in R['transfer']] == [8,16,32,64,128]
    for a in R['transfer']:
        w = a['w']
        h = sha256()
        for j in range(11):
            bits = format(rng.getrandbits(w),f'0{w}b')[::-1] if j < 8 else (
                '0'*w,'1'*w,'01'*(w//2))[j-8]
            x = tuple(map(int,bits))
            y,q = evolve(x)
            h.update(bytes((*x,q[-1],*y,*q)))
        assert h.hexdigest() == a['sha256'] and a['cases'] == 11
        assert [d['pair'] for d in a['cold']] == [1,w//4,w//2]
        for record in [a['full'],*a['cold']]:
            extra = int('pair' not in record)
            j = record.get('pair',w//2)
            assert record['peak'] == 14*j+6*w.bit_length()+68
            assert record['products'] == record['predicates'] == w*j*(2*j+1+2*extra)
            assert record['inverse_checks'] == setup and record['checks'] == j*(j+extra)
            assert record['reads'] == (2*j+extra)*w and record['scans'] == 2*j+extra


if __name__ == '__main__':
    backward()
    assert [a['w'] for a in R['small']] == list(range(1,11))
    check_small()
    assert [a['w'] for a in R['bounds']] == [*range(2,13),14,16]
    for a in R['bounds']:
        subset(a)
    check_transfer()
    print("PASS backward parity through 1200, probe bounds, small counts and 55 transfer traces")
