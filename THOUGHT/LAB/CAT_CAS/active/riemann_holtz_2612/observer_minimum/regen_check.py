"""Cold requests, crossing checks, adaptive probe bounds and transfer.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: reversible_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error regen_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("require assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_regen as alg, cand_s5_bundle as bundle
S = core.S5


def law():
    tables = alg.setup(S)
    rows = []
    for side,op in enumerate((S.step_lr,S.step_rl)):
        stats = Counter()
        for q,b in product(range(120),range(2)):
            p,v = op(q,b)
            assert alg.move(tables,side,True,q,b) == (p,v)
            assert alg.move(tables,side,False,p,b) == (q,v)
            for f in ('inverse','flip'):
                stats[f] += alg.move(tables,side,False,p,b,f) != (q,v)
        rows.append(dict(side=side, tests=480, wrong=stats))
    count = 0
    for a,d,b in product(range(120),range(120),range(2)):
        l,v = S.step_lr(a,b)
        r,y = S.step_rl(d,v)
        for first,second in product(range(2),repeat=2):
            q,mid = alg.move(tables,0,first,a if first else l,b)
            p,out = alg.move(tables,1,second,d if second else r,mid)
            assert (q,mid,p,out) == (l if first else a,v,r if second else d,y)
            count += 1
    return dict(single=rows, stacked=count)


def direct(x, t, trace=False):
    row = list(x)
    turns, cells = [], {}
    q = 0
    for r in range(t):
        step = S.step_rl if r%2 else S.step_lr
        for i in reversed(range(len(x))) if r%2 else range(len(x)):
            before = q
            q,row[i] = step(q,row[i])
            if trace:
                cells[r,i] = (before,q,row[i])
        turns.append(q)
    return (q,tuple(row)),turns,cells


def checks(x, t, full, turns, cells):
    stats = Counter()
    def event(kind, *data):
        stats[kind] += 1
        if kind == 'cell':
            r,i,j,h,v = data
            before,after,bit = cells[j,i]
            assert h == (before if (r-j)%2 else after) and v == bit
        elif kind == 'scan':
            r,q = data
            assert q == turns[min(r,t-1)]
        else:
            stats['search'] += data[0]
    meter = core.SpaceMeter()
    if full:
        got = alg.evaluate(x,t,S,meter,audit=event)
    else:
        got = alg.regenerate(x,t//2,S,meter,event)
    meter.assert_balanced()
    extra = int(full and not t%2)
    assert stats['scan'] == t+extra
    assert stats['cell'] == len(x)*(t*(t+1)//2+extra*t)
    assert meter.peak_total_bits == alg.space(len(x),t)
    return got,stats


def small():
    rows = []
    for w in range(1,11):
        stats = Counter()
        for x in product(range(2),repeat=w):
            expected,turns,cells = direct(x,w,True)
            got,events = checks(x,w,True,turns,cells)
            assert got == expected
            stats['full_cells'] += events['cell']
            for pair in range(w//2,0,-1):
                q,events = checks(x,2*pair,False,turns,cells)
                assert q == turns[2*pair-1]
                stats['cold_cells'] += events['cell']
                stats['requests'] += 1
            meter = core.SpaceMeter()
            try:
                value = alg.evaluate(x,w,S,meter,fault='zero')
            except ValueError:
                stats['rejected'] += 1
            else:
                stats['wrong' if value != expected else 'unchanged'] += 1
            meter.assert_balanced()
        rows.append(dict(w=w,words=1<<w,counts=stats))
    return rows


def lower(counts):
    return [max((n-1).bit_length()-k*r for k,n in enumerate(counts)) for r in range(8)]


def bounds(w):
    m = w//2
    paths = []
    shift = set()
    fields = set()
    odd = 0
    for x in product((0,1),repeat=w):
        _,turns,_ = direct(x,w)
        path = turns[1::2]
        paths.append(sum(h << (7*i) for i,h in enumerate(path)))
        odd ^= 1 << S.perms[path[0]][0]
        # Control outputs are raw fields, not group elements.
        fields.add(tuple(x[i:i+7] for i in range(0,w,7)))
        # Reverse swap with a one-bit head. No change on forward sweeps.
        tape = list(x)
        q = 0
        trace = []
        for j in range(m):
            for i in reversed(range(w)):
                q,tape[i] = tape[i],q
            trace.append(q)
        assert tuple(trace) == x[:m]
        shift.add(tuple(trace))
    assert len(fields) == 1 << w and len(shift) == 1 << m
    entries = []
    for k in range(m+1):
        best,subset = -1,None
        for indices in combinations(range(m),k):
            mask = sum(127 << (7*i) for i in indices)
            d = len({v & mask for v in paths})
            if indices == tuple(range(k)):
                prefix = d
            if d > best:
                best,subset = d,[i+1 for i in indices]
        entries.append(dict(best=best, first=subset, prefix=prefix))
    widths = [min(7,w-i) for i in range(0,w,7)]
    packed = lower([1 << sum(widths[:j]) for j in range(len(widths)+1)])
    assert packed == [sum(max(0,b-r) for b in widths) for r in range(8)]
    return dict(w=w, subsets=entries, best=lower([e['best'] for e in entries]),
                prefix=lower([e['prefix'] for e in entries]), parity_mask=odd,
                constant=lower([1]*(m+1)), fields=packed,
                shift=lower([1 << k for k in range(m+1)]))


def obstruction(small_bounds):
    # Count first-pair return events modulo two on 120 x 5 states.
    # q is the forward head, h is the pending return product applied to 0.
    edges = []
    for q,h in product(range(120),range(5)):
        destinations = []
        for b in (0,1):
            p,mid = S.step_lr(q,b)
            dest = S.perms[S.gR1 if mid else S.gR0][h]
            destinations.append(5*p+dest)
        edges.append(destinations)
    state = [1]+[0]*599
    masks = []
    for w in range(1,1201):
        nxt = [0]*600
        for v,(a,b) in zip(state,edges):
            nxt[a] ^= v
            nxt[b] ^= v
        state = nxt
        if w%2 == 0:
            odd = 0
            for i,v in enumerate(state):
                odd ^= v << S.perms[i//5][i%5]
            masks.append(odd)
    for row in small_bounds:
        if row['w']%2 == 0:
            assert row['parity_mask'] == masks[row['w']//2-1]
    assert masks[-1] & 1
    return dict(dimension=len(state), even_masks=masks)


def costs(w,t,full):
    extra = int(full and t%2 == 0)
    turns = sum((r%2)+len(range(r%2,min(r+1,t)-1,2)) for r in range(t+extra))
    mul = w*(t*(t+1)//2+extra*t)
    return dict(peak=alg.space(w,t), products=mul, predicates=mul,
                reads=w*(t+extra), scans=t+extra, checks=turns,
                inverse_checks=4+sum(map(sum,alg.setup(S)[2])))


def transfer():
    prior = json.loads((HERE/'bundle_receipt.json').read_text())
    rows = []
    rng = Random(22042525)
    for w,old in zip((8,16,32,64,128),prior['transfer'],strict=True):
        assert old['w'] == w
        requests = [1,w//4,w//2]
        h = sha256()
        for i in range(11):
            if i < 8:
                v = rng.getrandbits(w)
                x = tuple(v >> j & 1 for j in range(w))
            else:
                x = [(0,)*w,(1,)*w,(0,1)*(w//2)][i-8]
            expected,turns,_ = direct(x,w)
            for fn,peak in ((alg.solve_balanced_s5_pingpong,alg.space(w,w)),
                            (bundle.solve_balanced_s5_pingpong,old['joint']['peak']),
                            (core._baseline_direct_s5,w+7)):
                meter = core.SpaceMeter()
                assert fn(x,w,S,meter) == expected
                meter.assert_balanced()
                assert meter.peak_total_bits == peak
            for pair in requests:
                meter = core.SpaceMeter()
                assert alg.regenerate(x,pair,S,meter) == turns[2*pair-1]
                meter.assert_balanced()
                assert meter.peak_total_bits == alg.space(w,2*pair)
            h.update(bytes(x)+bytes([expected[0]])+bytes(expected[1])+bytes(turns))
        rows.append(dict(w=w, sha256=h.hexdigest(), cases=11, direct=old['direct'],
                         bundle=old['joint'], full=costs(w,w,True),
                         cold=[dict(pair=j,**costs(w,2*j,False)) for j in requests]))
    return rows


def main():
    files = [Path(__file__),Path(alg.__file__),Path(core.__file__),Path(bundle.__file__),
             HERE/'REGEN.md',HERE/'bundle_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  law=law(), small=small())
    result['bounds'] = [bounds(w) for w in (*range(2,13),14,16)]
    result['obstruction'] = obstruction(result['bounds'])
    result['transfer'] = transfer()
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'regen_receipt.json'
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
