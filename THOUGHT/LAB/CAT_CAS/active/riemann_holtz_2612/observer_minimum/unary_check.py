"""Conditional edge inferences, exact replay games and full costs.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: conditional_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error unary_check.py --verify
"""
from collections import Counter, defaultdict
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


def truth(op):
    cells = [(a,p,b,y) for a,b in product(range(120),range(2)) for p,y in [op(a,b)]]
    masks = Counter()
    for mask in range(16):
        groups = defaultdict(list)
        for z in cells:
            groups[tuple(x for i,x in enumerate(z) if mask>>i&1)].append(z)
        for g in groups.values():
            known = sum(1<<i for i,col in enumerate(zip(*g)) if len(set(col))==1)
            masks[f'{mask}->{known}'] += len(g)
            for a,p,b,y in g:
                unary = op(a,0)[1] == op(a,1)[1]
                complete = any(mask & m == m for m in (3,5,6,10)) or (
                    mask & 9 == 9 and not unary)
                assert known == (15 if complete else mask | (8 if mask & 1 and unary else 0))
    return masks


def profile(x):
    bits = list(x)
    q = 0
    flags = []
    for r in range(len(x)):
        step = S.step_rl if r%2 else S.step_lr
        layer = [False]*len(x)
        for i in range(len(x))[::1-2*(r%2)]:
            layer[i] = step(q,0)[1] == step(q,1)[1]
            q,bits[i] = step(q,bits[i])
        flags.append(layer)
    return flags


def minimum(flags, mode):
    w = len(flags)
    def h(r,i):
        return 0 if i in (0,w) else 1 << (r*(w-1)+i-1)
    def v(r,i):
        return 0 if not r else 1 << (w*(w-1)+(r-1)*w+i)
    rules = defaultdict(list)
    for r,i in product(range(w),repeat=2):
        a,p = h(r,i),h(r,i+1)
        if r%2:
            a,p = p,a
        b,y = v(r,i),v(r+1,i)
        all4 = a|p|b|y
        pairs = [a|b,p|b,p|y,a|p]
        if mode in ('pair','mixed') or not flags[r][i]:
            pairs.append(a|y)
        moves = [(all4,need) for need in pairs]
        if mode == 'mixed' or mode == 'real' and flags[r][i]:
            moves.append((y,a))
        for gives,needs in moves:
            bits = gives & ~needs
            while bits:
                edge = bits & -bits
                rules[edge].append((~gives,needs))
                bits ^= edge
    target = h(w-1,w//2)
    for limit in range(1,w+2):
        work = [target]
        seen = {target}
        while work:
            state = work.pop()
            if not state:
                return limit
            bits = state
            while bits:
                edge = bits & -bits
                bits ^= edge
                for keep,need in rules[edge]:
                    prev = state & keep | need
                    if prev not in seen and prev.bit_count() <= limit:
                        seen.add(prev)
                        work.append(prev)
    raise AssertionError("no schedule")


def games():
    rows = []
    for w in range(2,8):
        flags = profile((0,)*w)
        pair,mixed = (minimum(flags,m) for m in ('pair','mixed'))
        hist = Counter()
        for x in product((0,1),repeat=w):
            flags = profile(x)
            off = minimum(flags,'off')
            real = minimum(flags,'real')
            assert mixed <= real <= off and pair <= off and pair >= w//2
            hist[f'{off}->{real}'] += 1
        rows.append(dict(w=w,pair=pair,mixed=mixed,transitions=hist))
    return rows


from candidates import cand_s5_unary as alg, cand_s5_regen as prior, cand_s5_pebble as slab


def diagnose(x):
    # Full compatible set diagnostic, never given to the solver.
    tape = list(x)
    q = S.id_elem
    totals = Counter()
    for r in range(len(x)):
        op = S.step_rl if r%2 else S.step_lr
        states = {q}
        active = True
        for j in range(len(x))[::1-2*(r%2)]:
            totals['naive'] += op(q,0)[1] == op(q,1)[1]
            q,v = op(q,tape[j])
            tape[j] = v
            totals['offline_options'] += 2*len(states)
            options = [op(h,b) for h in states for b in (0,1)]
            forced = all(y==v for h,y in options)
            totals['exact'] += forced
            totals['cap'] += active and forced
            states = {h for h,y in options if y==v}
            active &= len(states) <= 2
            assert q in states
    return (q,tuple(tape)),totals


def test(x,t,expected,cold=False):
    stats = Counter()
    meter = core.SpaceMeter()
    assert alg.calculate(x,t,S,meter,stats,cold=cold) == expected
    meter.assert_balanced()
    w = len(x)
    assert stats['stored']+stats['omitted'] == w*(t-int(cold or t%2))
    transitions = w*t+stats['encode']+stats['decode']
    fields = ['encode','decode','stored','omitted','read']
    return dict(**{key:stats[key] for key in fields},peak=meter.peak_total_bits,
                code_peak=meter.peak_total_bits-alg.registers(w,t),
                transitions=transitions)


def small():
    rows = []
    for w in range(1,11):
        outcomes = Counter()
        sums = Counter()
        peaks = Counter()
        checks = 0
        digest = sha256()
        for x in product(range(2),repeat=w):
            expected,d = diagnose(x)
            assert expected == core.oracle_balanced_s5_pingpong(x,w)
            digest.update(bytes([expected[0],*expected[1]]))
            sums.update(d)
            full = test(x,w,expected)
            if w%2 == 0:
                assert d['cap'] == full['omitted']
            peaks[full['code_peak']] += 1
            for pair in range(1,w//2+1):
                q,_ = core.oracle_balanced_s5_pingpong(x,pair*2)
                test(x,pair*2,(q,()),True)
                checks += 1
            try:
                got = alg.calculate(x,w,S,core.SpaceMeter(),fault=True)
            except ValueError as err:
                assert str(err) in ('impossible symbol','prefix mismatch')
                outcomes['rejected'] += 1
            else:
                outcomes['wrong' if got != expected else 'same'] += 1
        rows.append(dict(w=w,words=1<<w,digest=digest.hexdigest(),requests=checks,
                         diagnostic=sums, peak_hist=peaks, fault=outcomes))
    return rows


def transfer():
    rng = Random(22045603)
    prev = json.loads((HERE/'pebble_receipt.json').read_text())
    rows = []
    for w,saved in zip((8,16,32,64,128),prev['transfer'],strict=True):
        assert saved['w'] == w
        records = []
        digest = sha256()
        for j in range(11):
            if j<8:
                n = rng.getrandbits(w)
                x = tuple(n >> i & 1 for i in range(w))
            else:
                x = [(0,)*w,(1,)*w,(0,1)*(w//2)][j-8]
            expected,d = diagnose(x)
            for fn,peak in [(prior.solve_balanced_s5_pingpong,saved['cursor']['peak']),
                            (slab.solve_balanced_s5_pingpong,saved['row']['peak']),
                            (core._baseline_direct_s5,w+7)]:
                meter = core.SpaceMeter()
                assert fn(x,w,S,meter) == expected
                meter.assert_balanced()
                assert meter.peak_total_bits == peak
            digest.update(bytes([*x,expected[0],*expected[1]]))
            full = test(x,w,expected)
            assert d['cap'] == full['omitted']
            cold = test(x,w,(expected[0],()),True)
            records.append(dict(case=j,full=full,cold=cold,diagnostic=d))
        rows.append(dict(w=w,cases=records,digest=digest.hexdigest(),direct=saved['direct'],
                         cursor=saved['cursor'],slab=saved['row']))
    return rows


def main():
    files = [Path(__file__),Path(core.__file__),Path(alg.__file__),Path(prior.__file__),
             Path(slab.__file__),HERE/'UNARY.md',HERE/'pebble_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  cell=[truth(op) for op in (S.step_lr,S.step_rl)],
                  games=games(), small=small(), transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'unary_receipt.json'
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
