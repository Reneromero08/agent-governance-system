"""Transpose elimination, independent permutation evolution and demand counts.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_observables
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pull_audit.py
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from endpoint_audit import P, E, G, step

if not __debug__:
    raise RuntimeError("assertions required")
HERE = Path(__file__).resolve().parent
R = json.loads((HERE/'pull_receipt.json').read_text())
INDEX = {p:i for i,p in enumerate(P)}
TABLE = [[[step(p,b,d) for p in P] for b in (0,1)] for d in (0,1)]


def mul(p,q):
    return tuple(p[i] for i in q)


def algebra():
    for j,rec in enumerate(R['algebra']):
        def label(p):
            if j < 7:
                return INDEX[p] >> j & 1
            return int(p[3] == 0 or (p[0] > p[1] and p[2] != 2)) if j == 7 else int(
                p[2] == 4 or (p[4] > p[3] and p[1] != 1))
        cols = {h:tuple(label(mul(p,h)) for p in P) for h in P}
        errors = sum(sum(x != y for x,y in zip(cols[mul(h,g)],cols[mul(g,h)]))
                     for h in P for g in G[0]+G[1])
        assert rec == dict(cases=57600, translates=len(set(cols.values())),
                           reverse_errors=errors)


def evolution(x):
    head = E
    tape = list(x)
    for r in range(len(x)):
        table = TABLE[r%2]
        for i in range(len(x))[::1-2*(r%2)]:
            head, tape[i] = table[tape[i]][INDEX[head]]
        yield INDEX[head], tuple(tape)


def rank(cols):
    # Eliminate by lowest set bit in the transpose.
    basis = {}
    for c in cols:
        while c:
            bit = c & -c
            if bit not in basis:
                basis[bit] = c
                break
            c ^= basis[bit]
    return len(basis)


def census(row):
    w = row['w']
    n = 1 << (w//2)
    assert row['identity'] == [1,2] and row['equality'] == [n,n]
    cols = [[[0]*n for k in range(w+7)] for _ in range(w)]
    for b in range(n):
        for a in range(n):
            x = tuple(map(int,format(b*n+a,f'0{w}b')[::-1]))
            for d,(q,y) in enumerate(evolution(x)):
                for i,v in enumerate(y):
                    if v:
                        cols[d][i][b] ^= 1 << a
                while q:
                    i = q.bit_length()-1
                    cols[d][w+i][b] ^= 1 << a
                    q ^= 1 << i
    assert len(row['depth']) == w
    for d,layer in enumerate(cols):
        assert len(row['depth'][d]) == w+7
        for i,c in enumerate(layer):
            # Distinct right-half truth tables via parallel partition refinement.
            classes = [(1<<n)-1]
            for mask in c:
                classes = [s for u in classes for s in (u & mask, u & ~mask) if s]
                if len(classes) == n:
                    break
            assert row['depth'][d][i] == [rank(c),len(classes)]


def demands(w,heads,tape):
    # Each node requests one reverse prefix, then complete lower rows.
    # Broadcast the latter via a running total. No scalar forward recurrence.
    requests = [tape]*w
    full, calls, edges = 0,0,0
    for r in range(w,0,-1):
        calls += sum(requests)+heads
        child = [0]*w
        acc = heads+full
        for i in range(w)[::1 if r%2 == 0 else -1]:
            acc += requests[i]
            child[i] = acc
        full += heads+sum(requests)
        edges += sum(child)
        heads,requests = 0,child
    return sum(requests),calls,edges


def work(w,rec):
    leaves,calls,edges = demands(w,7,1)
    solo = demands(w,1,0)[0]
    assert solo >= (w//2)**w
    k = len(bin(max(w+1,8)))-2
    assert rec == dict(head_reads=solo, reads=leaves, calls=calls, products=edges+calls,
                       predicates=calls-7, depth=w, peak=6*k+32+w*(3*k+40))


def transfer():
    rng = Random(22135944)
    assert [z['w'] for z in R['transfer']] == [8,16,32,64,128]
    for z in R['transfer']:
        w = z['w']
        work(w,z['projected'])
        h = sha256()
        for i in range(11):
            x = tuple(map(int, format(rng.getrandbits(w),f'0{w}b')[::-1] if i < 8
                          else ('0'*w,'1'*w,'01'*(w//2))[i-8]))
            for q,y in evolution(x):
                pass
            h.update(bytes(x)+bytes((q,))+bytes(y))
        assert z['sha256'] == h.hexdigest() and z['cases'] == 11
        k = w.bit_length()
        reads = w*(w+1)//2+7*w
        assert z['direct'] == dict(reads=0, calls=0, depth=0, peak=w+6*k+32,
                                   products=w*w, predicates=w*w)
        assert z['bare'] == w+7
        assert z['hybrid'] == dict(reads=reads, calls=w+7, depth=1, peak=w+9*k+72,
                                   products=w*(w-1)+reads+w+7, predicates=w*w)


if __name__ == '__main__':
    algebra()
    assert [z['w'] for z in R['ranks']] == list(range(4,17,2))
    for z in R['ranks']:
        census(z)
    assert [z['w'] for z in R['small']] == list(range(1,7))
    for z in R['small']:
        work(z['w'],z['literal'])
    transfer()
    print("PASS group action, 1302 cut matrices, demand counts and 55 transfer digests")
