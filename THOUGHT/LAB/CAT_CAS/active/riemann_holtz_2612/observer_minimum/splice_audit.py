"""Tuple permutations, suffix trees and direct tape replay.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_observable_splice
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error splice_audit.py
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from endpoint_audit import P, E, step, RIGHT, advance

if not __debug__:
    raise RuntimeError('require assertions')
HERE = Path(__file__).resolve().parent
R = json.loads((HERE/'splice_receipt.json').read_text())


def verify_tables():
    pairs = list(product(P,repeat=2))
    first = {p:[step(p,b,0) for b in (0,1)] for p in P}
    second = {q:[RIGHT[q,b] for b in (0,1)] for q in P}
    steps = {u:[advance(u,x) for x in (0,1)] for u in pairs}
    for name,table in [('left',first),('right',second),('stream',steps),
                       ('turn',steps),('both',steps)]:
        def label(u):
            return int(name in ('turn','both') and u[0]==u[1])
        codes = {u:label(u) for u in table}
        for count in R['partitions'][name]:
            assert len(set(codes.values())) == count
            signatures = {u:(label(u),tuple((codes[v], y if name!='turn' else 0)
                                             for v,y in row)) for u,row in table.items()}
            order = {key:i for i,key in enumerate(sorted(set(signatures.values())))}
            codes = {u:order[key] for u,key in signatures.items()}
        assert len(set(codes.values())) == len(table)
    assert R['partitions']['reachable'] == R['partitions']['completable'] == len(pairs)
    for backward in (False,True):
        edges = {u:[] for u in pairs}
        for u,row in steps.items():
            for v,_ in row:
                a,b = (v,u) if backward else (u,v)
                edges[a].append(b)
        seen = {(p,p) for p in P} if backward else {(E,E)}
        todo = list(seen)
        while todo:
            u = todo.pop()
            for v in edges[u]:
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        assert len(seen) == len(pairs)
    # For each fixed b the first pair emits one word. Evaluate that
    # word only at the 120 second-pair heads having first entry b.
    signatures = [0]*len(pairs)
    for depth,count in enumerate(R['partitions']['shared'],1):
        for word in product(range(2),repeat=depth):
            i = 0
            for b in P:
                s = E,b
                mid = []
                for x in word:
                    s,y = steps[s][x]
                    mid.append(y)
                for c in P:
                    s = b,c
                    for x in mid:
                        s,y = steps[s][x]
                    signatures[i] = signatures[i]*2+y
                    i += 1
        assert len(set(signatures)) == count
    for depth,count in enumerate(R['partitions']['mask']['quotient']):
        assert len({(a^b) % (1<<depth) for a,b in product(range(128),repeat=2)}) == count


def replay(row,words):
    w = row['w']
    t = row.get('t',w)
    digest = sha256()
    n = 0
    for x in words:
        n += 1
        q = E
        tape = list(x)
        for sweep in range(t):
            indices = range(w) if sweep%2==0 else reversed(range(w))
            for i in indices:
                q,tape[i] = step(q,tape[i],sweep%2)
        digest.update(bytes([*x,P.index(q),*tape]))
    assert n == row['n'] and digest.hexdigest() == row['digest']
    d = row['cost']
    m = t//2
    k = max(w,t).bit_length()
    span = m
    frames = 0
    while span>1:
        frames += 3*k+4
        span = (span+1)//2
    assert d['stack'] == frames and d['dirty'] == 7*3*m+69+6*k+frames
    assert d['dirty'] == d['clean']+1 == d['flat']+frames+1
    assert d['products'] == sum((2*i+2)*w+1 for i in range(m)) + w*t
    assert d['internal'] == w*sum(range(m))
    assert d['reads'] == w*sum(2*i+3 for i in range(1,m+1))
    assert d['writes'] == w*sum(2*i+1 for i in range(1,m+1))


def main():
    verify_tables()
    for row in R['small']:
        replay(row,product((0,1),repeat=row['w']))
    rng = Random(22051115)
    def draw(w):
        return tuple(map(int,format(rng.getrandbits(w),f'0{w}b')[::-1]))
    for row,h in zip(R['transfer']['balanced'],R['harness']['records'],strict=True):
        w = row['w']
        replay(row,[draw(w) for _ in range(8)] + [(0,)*w,(1,)*w,(0,1)*(w//2)])
        assert h['peak_bits'] == row['cost']['dirty']
    x = draw(128)
    for row in R['transfer']['doubling']:
        replay(row,[x])
    print("Tuple partitions, probes, answers, work and peak verified.")


if __name__ == '__main__':
    main()
