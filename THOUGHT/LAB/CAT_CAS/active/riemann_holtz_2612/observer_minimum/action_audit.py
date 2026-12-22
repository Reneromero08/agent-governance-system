"""Independent subset, transvection, permutation and accounting checks.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_reversible_action
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error action_audit.py
"""
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random

from endpoint_audit import P, E, step

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('action_receipt.json').read_text())


def monomials():
    # Independent induction on reachable monomial subsets.
    for row in R['series']['ranks']:
        n = row['n']
        assert row['linear']==[n,n]
        assert row['mixed']==[sum(comb(n,j) for j in range(1,min(n-1,d)+1))
                              for d in range(1,n+1)]
    assert R['series']['pairs']==9**2*8*64
    assert R['elementary']==dict(cases=9*8*64,drift=9*7*64,bad_answers=3*2*64)
    rng = Random(22064343)
    for n in range(3,9):
        gates = []
        for target in range(n):
            other = sorted(set(range(n))-{target})
            for k in (1,2):
                for ctrls in combinations(other,k):
                    gates.append((target,ctrls))
        stream = [gates[rng.randrange(len(gates))] for _ in range(128)]
        for row in R['series']['rows']:
            if row['n']!=n:
                continue
            length = row['length']
            d = (1<<n)-2
            digest = sha256()
            flips = 0
            for _ in range(4):
                x = rng.randrange(1<<n)
                seed = rng.getrandbits(d)
                flips += 2*sum(int((m&x)==m) for m in range(1,(1<<n)-1))
                values = list(map(int,format(x,f'0{n}b')[::-1]))
                for j,indices in stream[:length]:
                    if all(values[i] for i in indices):
                        values[j] = 1-values[j]
                y = int(''.join(map(str,values[::-1])),2)
                digest.update(seed.to_bytes((d+7)//8,'little')+bytes((x,y)))
            assert digest.hexdigest()==row['digest'] and row['bank']==d
            assert row['xors']==4*length*sum(m&1 for m in range(1,d+1))
            assert row['injection_xors_four']==flips and row['scans']==(4*length+2)*d


def transvections():
    # Audit the scope counterexample as an identity of actions on all seeds.
    for i,j,k in ((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)):
        for a,b,d in product(range(2),range(2),range(8)):
            s = d
            for _ in range(2):
                s ^= (a&(s>>k))<<i
                s ^= (b&(s>>j))<<k
            assert s==d^((a&b&(d>>j))<<i)


def simulate(x):
    q = E
    a = list(x)
    for r in range(len(x)):
        for j in (range(len(a)) if r%2==0 else reversed(range(len(a)))):
            q,a[j] = step(q,a[j],r%2)
    return P.index(q),a


def sweep_audit():
    counts = []
    for side in (0,1):
        todo = set(product(P,(0,1)))
        cycles = 0
        while todo:
            start = v = next(iter(todo))
            cycles += 1
            while v in todo:
                todo.remove(v)
                v = step(*v,side)
            assert start==v
        counts.append(cycles)
    for row in R['full']:
        w = row['w']
        digest = sha256()
        seen = set()
        for i in range(1<<w):
            x = [int(c) for c in format(i,f'0{w}b')[::-1]]
            q,y = simulate(x)
            output = (q<<w)+int(''.join(map(str,y[::-1])),2)
            seen.add(output)
            digest.update(output.to_bytes(2,'little'))
        assert len(seen)==2**w and digest.hexdigest()==row['digest']
        assert counts==row['cycles'] and row['bank']==120*2**w
        assert row['swaps']==4*w*2**(w-1)*sum(240-counts[j%2] for j in range(w))
    rng = Random(22064344)
    for row in R['local']:
        w = row['w']
        digest = sha256()
        for j in range(row['words']):
            i = j if row['small'] else rng.getrandbits(w)
            x = [int(c) for c in format(i,f'0{w}b')[::-1]]
            q,y = simulate(x)
            digest.update(bytes(x+[q]+y))
            rng.getrandbits(240)
        assert digest.hexdigest()==row['digest']
        assert row['faults']=={'read':row['words'],'repair':row['words']}
        assert row['peak']==w+6*w.bit_length()+96+720+7680
    for r,h in zip(R['local'][-5:],R['harness']['records'],strict=True):
        assert r['peak']==h['peak_bits']


if __name__ == '__main__':
    monomials()
    transvections()
    sweep_audit()
    print('PASS subset dimensions, gates, context counterexample, tuple answers, costs')
