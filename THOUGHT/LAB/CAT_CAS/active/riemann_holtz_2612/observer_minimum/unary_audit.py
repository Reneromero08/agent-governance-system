"""Independent edge-closure certificate, permutation replay and code-length audit.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: conditional_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error unary_audit.py
"""
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from hashlib import sha256
import json
from endpoint_audit import P,E,step

if not __debug__:
    raise RuntimeError("require assertions")
R = json.loads(Path(__file__).with_name('unary_receipt.json').read_text())
T = [{(p,b):step(p,b,s) for p in P for b in range(2)} for s in range(2)]


def cell_rules(side):
    # Learn rules by comparing each realized cell to all alternative cells.
    rows = [(q,p,b,v) for (q,b),(p,v) in T[side].items()]
    counts = Counter()
    rules = {}
    for row in rows:
        diff = {sum(1<<j for j in range(4) if row[j]!=other[j]) for other in rows}
        rowrules = []
        for mask in range(16):
            unknown = 0
            for d in diff:
                if not mask & d:
                    unknown |= d
            counts[f'{mask}->{15^unknown}'] += 1
            if unknown != 15^mask and mask.bit_count() <= 2:
                rowrules.append((mask,15^unknown))
        rules[row] = rowrules
    assert counts == R['cell'][side]
    return rules


def lower(w,cells,tables):
    # At capacity d-1 certify closure under every possible last firing.
    # Neighbor labels are tuples, boundary heads and source cost zero.
    d = w//2
    if d == 1:
        return
    gates = []
    for j,i,row in cells:
        edges = [('h',j,i),('h',j,i+1),('v',j,i),('v',j+1,i)]
        if j%2:
            edges[:2] = reversed(edges[:2])
        def internal(mask):
            return frozenset(e for k,e in enumerate(edges) if mask>>k & 1 and
                             (e[2] not in (0,w) if e[0]=='h' else e[1]!=0))
        for need,give in tables[j%2][row]:
            req = internal(need)
            outputs = internal(give)-req
            if outputs:
                gates.append((req,outputs))
    start = frozenset([('h',w-1,d)])
    closed = {start}
    todo = [start]
    for s in todo:
        for req,give in gates:
            if give.isdisjoint(s):
                continue
            pred = (s-give)|req
            assert pred
            if len(pred) < d and pred not in closed:
                todo.append(pred)
                closed.add(pred)


def upper(w,cells):
    # Compute from the free left edge through d columns. After the
    # first input is overwritten, keep the head in its slot. Recreate
    # the missing first write by a single vertical walk at the end.
    d = w//2
    table = {(r,i):z for r,i,z in cells}
    def walk(r,i,p,b):
        for q in ([p] if not r%2 else P):
            h,y = T[r%2][q,b]
            if not r%2 or h == p:
                return (q if r%2 else h),y
        raise AssertionError
    tape = [table[0,i][2] for i in range(d)]
    for r in range(w):
        left = r%2
        p = table[r,0][left]
        for i in range(d):
            p,y = walk(r,i,p,tape[i])
            if i:
                tape[i] = y
        assert p == table[r,d-1][1-left]
        b = table[0,0][2]
        for t in range(r+1):
            _,b = walk(t,0,table[t,0][t%2],b)
        tape[0] = b
        assert tape == [table[r,i][3] for i in range(d)]


def replay(x, tables=None, audit_code=False):
    w = len(x)
    bits = list(x)
    q = E
    cells = []
    naive = exact = cap = offline = 0
    enc = dec = reads = live = peak = stored = 0
    for r in range(w):
        states = {q}
        active = True
        emitted = []
        replay_work = []
        ops = fetches = 0
        for pos,i in enumerate(range(w)[::1-2*(r%2)]):
            b = bits[i]
            law = T[r%2]
            p,y = law[q,b]
            if tables:
                cells.append((r,i,(q,p,b,y)))
            if audit_code:
                naive += law[q,0][1] == law[q,1][1]
                candidates = {law[h,k] for h in states for k in (0,1)}
                assert len(candidates)==2*len(states)
                offline += len(candidates)
                compulsory = any(z!=y for _,z in candidates)
                exact += not compulsory
                states = {h for h,z in candidates if z == y}
                if active:
                    cap += not compulsory
                    enc += len(candidates)
                    ops += len(candidates)
                    fetches += compulsory
                    replay_work.append((ops,fetches))
                else:
                    replay_work.append((0,1))
                emitted.append(int(compulsory or not active))
                active &= len(states)<=2
                if r:
                    live -= previous[-1-pos]
                live += emitted[-1]
                peak = max(peak,live)
            q,bits[i] = p,y
        if audit_code:
            assert live == sum(emitted)
            previous = emitted
            stored += live
            for cost,n in replay_work:
                dec += cost
                reads += n
            if r == w-2:
                short = dict(encode=enc,decode=dec,read=reads,code_peak=peak,stored=stored)
    if tables:
        lower(w,cells,tables)
        upper(w,cells)
    answer = bytes((P.index(q),*bits))
    if not audit_code:
        return answer
    full = dict(encode=enc,decode=dec,read=reads,code_peak=peak,stored=stored)
    for costs,n in ((short,w-1),(full,w)):
        costs.update(peak=costs['code_peak']+100+10*w.bit_length(),
                     transitions=w*w+costs['encode']+costs['decode'],
                     omitted=w*n-costs['stored'])
    return answer,dict(naive=naive,exact=exact,cap=cap,offline_options=offline),full,short


def main():
    tables = [cell_rules(i) for i in (0,1)]
    assert [z['w'] for z in R['games']] == list(range(2,8))
    for z in R['games']:
        w = z['w']
        for x in product((0,1),repeat=w):
            replay(x,tables)
        d = w//2
        assert z['transitions'] == {f'{d}->{d}':1<<w}
        assert z['pair'] == d and z['mixed'] == min(d,2)
    assert [z['w'] for z in R['small']] == list(range(1,11))
    for z in R['small']:
        w = z['w']
        h = sha256()
        for x in product((0,1),repeat=w):
            h.update(replay(x))
        assert h.hexdigest()==z['digest'] and z['requests']==(1<<w)*(w//2)
    rng = Random(22045603)
    assert [z['w'] for z in R['transfer']] == [8,16,32,64,128]
    for z in R['transfer']:
        w = z['w']
        h = sha256()
        assert len(z['cases']) == 11
        for j,case in enumerate(z['cases']):
            s = format(rng.getrandbits(w),f'0{w}b')[::-1] if j<8 else (
                '0'*w,'1'*w,'01'*(w//2))[j-8]
            x = tuple(map(int,s))
            answer,diag,full,cold = replay(x,audit_code=True)
            h.update(bytes(x)+answer)
            assert case==dict(case=j,diagnostic=diag,full=full,cold=cold)
        assert h.hexdigest()==z['digest']
    print("PASS local implications, tight slot certificates, output digests, decoder costs")


if __name__ == '__main__':
    main()
