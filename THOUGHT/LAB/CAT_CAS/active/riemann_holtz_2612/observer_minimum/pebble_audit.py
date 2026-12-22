"""Forward game search, permutation answers and bottom-up charge audit.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: local_replay_width
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pebble_audit.py
"""
from itertools import combinations, product
from pathlib import Path
from random import Random
from hashlib import sha256
import json
from endpoint_audit import P,E,step

if not __debug__:
    raise RuntimeError("assertions required")
R = json.loads(Path(__file__).with_name('pebble_receipt.json').read_text())


def cell(side):
    data = []
    for i,b in product(range(120),range(2)):
        p,v = step(P[i],b,side)
        data.append((i,P.index(p),b,v))
    for mask,counts in enumerate(R['cell'][side]):
        for i,c in enumerate(counts):
            if mask >> i & 1:
                assert c is None
                continue
            known = [j for j in range(4) if mask >> j & 1]
            ambiguous = {tuple(a[j] for j in known) for a in data for b in data
                         if a[i] != b[i] and all(a[j] == b[j] for j in known)}
            assert sum(tuple(a[j] for j in known) not in ambiguous for a in data) == c


def reachable(w,mode,cap):
    # Traverse forward with named edges and arbitrary discards.
    free = {('h',j,i) for j in range(w) for i in (0,w)}
    free.update(('v',0,i) for i in range(w))
    target = ('h',w-1,w//2)
    moves = []
    for j,i in product(range(w),repeat=2):
        l,r,a,b = ('h',j,i),('h',j,i+1),('v',j,i),('v',j+1,i)
        all_edges = {l,r,a,b}
        for x,y in combinations((l,r,a,b),2):
            if x[0] == y[0] == 'v':
                continue
            moves.append(({x,y}-free,all_edges-free))
        if mode == 'unary':
            moves.append(({r if j%2 else l}-free,{b}))
        if mode == 'no_head':
            moves.append(({a}-free,all_edges-free))
        if mode == 'no_bit':
            moves.extend([({h}-free,all_edges-free) for h in (l,r)])
    stack = [frozenset()]
    seen = set(stack)
    while stack:
        state = stack.pop()
        for needs,gives in moves:
            if not needs <= state or gives <= state:
                continue
            if target in gives:
                return True
            pool = state|gives
            for subset in combinations(pool,min(cap,len(pool))):
                nxt = frozenset(subset)
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return False


def costs(w,c,nested,cold):
    k = w.bit_length()
    m = w//2
    b = 1
    while b*b < m:
        b += 1
    assert b == c['block']
    passes = checks = frames = creates = raw = 0
    peak = stack = 0
    for i in range(0,m,b):
        s = min(m-i,b)
        reps = s+1-int(cold and i+s == m)
        f = 6*k+52+21*s
        peak = peak+f if nested else max(peak,f)
        stack = stack+1 if nested else 1
        if i == 0:
            raw = reps
        elif nested:
            raw *= reps
            passes *= reps
            checks *= reps
            creates *= reps
            frames *= reps
        passes += reps
        checks += sum(range(reps))
        creates += s
        frames += 1
    row = w if m>b and not nested else 0
    assert c['peak'] == 6*k+68+row+peak
    assert c['stack'] == stack and c['frames'] == frames and c['row'] == row
    assert c['row_writes'] == max(0,frames-1)*row
    assert c['row_reads'] == (passes-raw)*row
    assert c['events'] == dict(pairs=checks,passes=passes,build=creates,raw=raw)
    assert c['source'] == w*(raw+int(w==1))
    assert c['checks'] == checks and c['inverse_checks'] == 68
    assert c['flips'] == w*(w%2+creates+2*checks)
    assert c['products'] == c['flips']+(w+1)*creates


def oracle(x,broken=False):
    a = list(x)
    w = len(a)
    b = 1
    while b*b < w//2:
        b += 1
    p = E
    for r in range(w):
        if broken and r and r%(2*b)==0 and r+1 < w:
            p = E
        for i in range(w)[::1-2*(r%2)]:
            p,a[i] = step(p,a[i],r%2)
    return bytes((P.index(p),*a))


def verify():
    for side in (0,1):
        cell(side)
    assert [a['w'] for a in R['games']] == list(range(2,6))
    for rec in R['games']:
        w = rec['w']
        for mode in ('pairs','unary','no_bit','no_head'):
            peak = rec[mode]['slots']
            assert mode != 'pairs' or peak >= w//2
            assert reachable(w,mode,peak)
            assert peak == 1 or not reachable(w,mode,peak-1)
    assert [a['w'] for a in R['small']] == list(range(1,11))
    for a in R['small']:
        w = a['w']
        h = sha256()
        wrong = 0
        for x in product((0,1),repeat=w):
            result = oracle(x)
            h.update(result)
            wrong += result != oracle(x,True)
        assert a['sha256'] == h.hexdigest() and a['requests'] == (1<<w)*(w//2)
        for name in ('row','nested'):
            assert a['broken'].get(name,0) == wrong
            costs(w,a[name],name=='nested',False)
    rng = Random(22043625)
    assert [a['w'] for a in R['transfer']] == [8,16,32,64,128]
    for a in R['transfer']:
        w = a['w']
        h = sha256()
        for j in range(11):
            s = format(rng.getrandbits(w),f'0{w}b')[::-1] if j < 8 else (
                '0'*w,'1'*w,'01'*(w//2))[j-8]
            x = tuple(map(int,s))
            h.update(bytes(x)+oracle(x))
        assert a['sha256'] == h.hexdigest() and a['cases'] == 11
        assert a['nested_executed'] == (w<=32)
        for name in ('row','nested','row_cold','nested_cold'):
            costs(w,a[name],name.startswith('nested'),name.endswith('cold'))


if __name__ == '__main__':
    verify()
    print("PASS forward games, implications, scalar oracle, boundary faults and live costs")
