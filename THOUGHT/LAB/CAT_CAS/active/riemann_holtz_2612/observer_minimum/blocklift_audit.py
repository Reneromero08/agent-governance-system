"""Independent integer bounds, tuple transitions, and folded canonical sums.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_block_extension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error blocklift_audit.py
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from endpoint_audit import E, P, RIGHT, step

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('blocklift_receipt.json').read_text())
MOD = 257


def theory():
    assert len(R['bills'])==124
    for k,a,c,m,n in R['bills']:
        def cost(j):
            x = 1<<j
            root = int(x**0.5)
            root += root*root<x
            return (x if a==2 else root),(1<<(k-j))*(root if c else 1)
        assert m==min(max(cost(j)) for j in range(k+1))
        assert n==min(sum(cost(j)) for j in range(k+1))
    left = right = ca = cb = 1
    for i,row in enumerate(R['xor'],1):
        left,right = right,right+left
        ca,cb = cb,(-2*ca*cb)%MOD
        assert row==[i,left,right,cb,1 if i%3==0 else 2]
    digest = sha256()
    for a,b,c in product(range(4),repeat=3):
        accept = (1-a)**2*b+a*a*c
        reject = (1-a)**2*(1-b)+a*a*(1-c)
        trap = 2*a*(1-a)
        digest.update(bytes((a,b,c)))
        for v in (reject,accept,trap):
            digest.update((v%MOD).to_bytes(2,'little'))
    assert digest.hexdigest()==R['adaptive']['digest']


def bits(q,y):
    return [int(b) for b in format(P.index(q),'07b')[::-1]]+[y]


def direct(x,t):
    q = E
    tape = list(x)
    for r in range(t):
        for i in (reversed(range(len(x))) if r&1 else range(len(x))):
            q,tape[i] = step(q,tape[i],r&1)
    return P.index(q),tape


def canonical(z):
    # Guess near return, carry bit zero as an extra output label.
    ans = [0]*8
    for finish in P:
        states = {(E,finish,None):1}
        for p in z:
            new = defaultdict(int)
            for (a,b,y),m in states.items():
                for x,factor in enumerate((1-p,p)):
                    if not factor:
                        continue
                    c,v = step(a,x,0)
                    d,out = RIGHT[b,v]
                    new[c,d,out if y is None else y] += m*factor
            states = {u:n%MOD for u,n in new.items()}
        for (a,b,y),m in states.items():
            if a==b:
                for j,bit in enumerate(bits(finish,y)):
                    ans[j] += bit*m
    return [v%MOD for v in ans]


def fresh(z):
    # Group paths by their first-sweep terminal head. Replay a second
    # outward word starting at each possible origin, followed by its return.
    words = list(product((0,1),repeat=len(z)))
    def mass(word):
        v = 1
        for b,x in zip(word,z):
            v = v*(x if b else 1-x)%MOD
        return v
    ends = defaultdict(int)
    for x in words:
        q = E
        for b in x:
            q,_ = step(q,b,0)
        ends[q] += mass(x)
    ans = [0]*8
    valid = 0
    # A fresh reverse read is accepted exactly when its forward
    # terminal head agrees with the first visit. On that event it
    # produces the ordinary two-sweep answer of the fresh word.
    for u in words:
        end = E
        for b in u:
            end,_ = step(end,b,0)
        w = ends[end]*mass(u)
        q,tape = direct(u,2)
        valid += w
        for j,b in enumerate(bits(P[q],tape[0])):
            ans[j] += w*b
    return [v%MOD for v in ans]+[(1-valid)%MOD]


def main():
    theory()
    rng = Random(22060014)
    for r in R['pairs']:
        w = r['w']
        digest = sha256()
        points = list(product((0,1),repeat=w))
        points += [tuple(rng.randrange(2,MOD) for _ in range(w)) for _ in range(4)]
        for z in points:
            for v in (*z,*fresh(z),*canonical(z)):
                digest.update(v.to_bytes(2,'little'))
        assert digest.hexdigest()==r['digest']
    for r,h in zip(R['scale'],R['harness']['records'],strict=True):
        digest = sha256()
        w = r['w']
        for _ in range(4):
            x = tuple(map(int,format(rng.getrandbits(w),f'0{w}b')[::-1]))
            a,u = direct(x,2)
            b,v = direct(x,w)
            digest.update(bytes([*x,a,*u,b,*v]))
        assert digest.hexdigest()==r['digest']
        assert r['cursor']==h['peak_bits'] and r['queries']==w*(w+1)
    print("PASS cost envelopes, degrees, trap, head matching, canonical fold and full answers")


if __name__ == '__main__':
    main()
