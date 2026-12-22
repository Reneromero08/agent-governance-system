"""Replay on-demand powers, local transitions and route recovery.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: demand_jumps
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error demand_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError('assertions required')
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
S = core.S5


def trip(s):
    q, x = s
    tape = list(x)
    for i in range(len(x)):
        q, tape[i] = S.step_lr(q, tape[i])
    for i in reversed(range(len(x))):
        q, tape[i] = S.step_rl(q, tape[i])
    return q, tuple(tape)


def demand(state, a, b, action):
    entries = {}
    stats = Counter()

    def get(u, n):
        key = (u, n)
        stats['requests'] += 1
        if key not in entries:
            if n == 1:
                result = action(u)
                stats['leaves'] += 1
            else:
                result = get(get(u, n//2), n-n//2)
            entries[key] = result
        else:
            stats['hits'] += 1
        return entries[key]

    value = get(get(state, a), b)
    stats['nodes'] = len(entries)
    return value, stats


def word(i, w):
    return tuple((i >> j) & 1 for j in range(w))


def first():
    prior = json.loads((HERE/'changed_receipt.json').read_text())
    rows = []
    for ref in prior['runs']:
        w = ref['w']
        n = w//2
        a, b = n//3, n-n//3
        total = Counter()
        digest = sha256()
        for i in range(1 << w):
            x = word(i, w)
            expected = core.oracle_balanced_s5_pingpong(x, w)
            q, tape = expected
            y = (q << w) | sum(v << j for j, v in enumerate(tape))
            digest.update(y.to_bytes(4, 'little'))
            for left, right in ((a, b), (b, a)):
                got, stats = demand((0, x), left, right, trip)
                assert got == expected
                total.update(stats)
                total['cases'] += 1
                total['saved_trips'] += n-stats['leaves']
        assert digest.hexdigest() == ref['endpoint_hash']
        rows.append(dict(w=w, **total))
    got, cyclic = demand(0, 4, 8, lambda x: 1-x)
    assert got == 0 and cyclic['leaves'] == 2 and cyclic['hits']
    return dict(original=rows, two_cycle=dict(cyclic))


from candidates import cand_s5_demand as alg


def eager(k):
    # Charged comparator only. Construct both directions by prefix sharing.
    table = []
    cost = 0
    for side in (0, 1):
        prev = [(q, 0) for q in range(120)]
        step = S.step_rl if side else S.step_lr
        for j in range(k):
            cur = [None]*(2*len(prev))
            for key, (q, tape) in enumerate(prev):
                h, x = divmod(key, 1 << j)
                for b in (0, 1):
                    cost += 1
                    u, y = step(q, b)
                    v = 2*x+b if side else x+(b << j)
                    out = 2*tape+y if side else tape+(y << j)
                    cur[(h << (j+1))+v] = (u, out)
            prev = cur
        table.extend(prev)
    assert cost == 480*((1 << k)-1)
    return table


class Source:
    def __init__(self, x):
        self.x = x
        self.reads = 0

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        self.reads += 1
        return self.x[i]


def measure(x, t, seed, reference, auxiliary):
    w = len(x)
    k = alg.size(w)
    stats = Counter()
    keys = {}
    bank = None if seed is None else [seed]
    src = Source(x)
    meter = core.SpaceMeter()
    short = core.oracle_balanced_s5_pingpong(x, 2)
    mid = short if not seed else core.oracle_balanced_s5_pingpong(x, t-2)
    match = short == mid

    def audit(kind, *info):
        stats[kind] += 1
        if kind == 'fold':
            cells, reached, same = info
            assert same == match
            stats['fold_reads'] += cells
            stats['fold_products'] += 2*cells-int(not reached)
            stats['fold_predicates'] += 2*cells
        elif kind == 'tail':
            stats['tail_steps'] += info[0]
        elif kind in ('hit', 'miss'):
            key, q, y = info
            assert (kind == 'miss') == (key not in keys)
            if kind == 'miss':
                keys[key] = (q, y)
                assert auxiliary[key] == (q, y)
            else:
                assert keys[key] == (q, y)

    ans = alg.evaluate(src, t, S, bank, meter, audit)
    meter.assert_balanced()
    assert ans == reference and (seed is None or bank == [seed])
    assert stats['escape'] == int(seed == 1 and match)
    assert stats['fold'] == (0 if seed is None else 1+int(seed == 1 and not match))
    assert stats['hit']+stats['miss'] == (w//k)*t
    assert stats['tail_steps'] == (w%k)*t
    assert src.reads == w+stats['fold_reads']
    assert meter.peak_total_bits == w+16*max(w, t, 240 << k).bit_length()+66+16*(240 << k)+int(seed is not None)
    generated = k*stats['miss']+stats['tail_steps']
    assert generated + k*stats['hit'] == w*t
    stats.update(generated=generated, products=generated+stats['fold_products'],
                 predicates=generated+stats['fold_predicates'], source=src.reads,
                 clean=meter.peak_total_bits-int(seed is not None),
                 changed=int(seed is not None and not stats['escape'] and mid[1][0] != seed))
    return stats


def paired(x, t, auxiliary):
    ref = core.oracle_balanced_s5_pingpong(x, t)
    plain, short, long = [measure(x, t, seed, ref, auxiliary) for seed in (None, 0, 1)]
    for key in ('hit', 'miss', 'tail_steps', 'clean', 'generated'):
        assert plain[key] == short[key] == long[key]
    return plain, short, long


def exhaustive():
    rows = []
    for w in (6, 8, 10, 12):
        auxiliary = eager(alg.size(w))
        total = Counter()
        for x in product(range(2), repeat=w):
            ref = core.oracle_balanced_s5_pingpong(x, w)
            direct, left, right = paired(x, w, auxiliary)
            total.update(seeded=2, restored=2, hits=direct['hit'], misses=direct['miss'],
                         generated=direct['generated'], fold_reads=left['fold_reads']+right['fold_reads'],
                         escapes=right['escape'], changed=left['changed']+right['changed'])
            for seed in (0, 1):
                for fault in ('route', 'repair'):
                    d = [seed]
                    got = alg.evaluate(x, w, S, d, core.SpaceMeter(), fault=fault)
                    total[fault+'_wrong'] += got != ref
                    total[fault+'_damaged'] += d != [seed]
            if direct['hit']:
                got = alg.evaluate(x, w, S, None, core.SpaceMeter(), fault='hit')
                total['hit_tests'] += 1
                total['hit_wrong'] += got != ref
        assert total['changed'] == total['repair_damaged']
        assert not total['repair_wrong'] and not total['route_damaged']
        rows.append(dict(w=w, **total))
    assert all(sum(r.get(key, 0) for r in rows) for key in ('hit_wrong', 'route_wrong', 'repair_damaged'))
    return rows


def collisions():
    prior = json.loads((HERE/'endpoint_receipt.json').read_text())
    rows = []
    for record in prior['certificates']['witnesses']:
        x = tuple(map(int, record['word']))
        for t in (6, 8):
            direct, short, long = paired(x, t, eager(alg.size(len(x))))
            assert long['escape'] == int(t == 8)
            rows.append(dict(w=len(x), t=t, escape=long['escape'],
                             short_checks=short['fold'], long_checks=long['fold']))
    return rows


import endpoint_audit as prior


def transfer():
    rows = []
    rng = Random(22131428)
    for w in (8, 16, 32, 64, 128):
        k = alg.size(w)
        compare = eager(k)
        for label in [*range(8), 'zero', 'one', 'alternating']:
            if isinstance(label, int):
                x = word(rng.getrandbits(w), w)
            else:
                x = {'zero': (0,)*w, 'one': (1,)*w, 'alternating': (0, 1)*(w//2)}[label]
            plain, left, right = paired(x, w, compare)
            old, _, (head, tape) = prior.costs(x)
            assert (S.index[head], tape) == core.oracle_balanced_s5_pingpong(x, w)
            rows.append(dict(w=w, k=k, case=label, raw=w*w, slots=len(compare),
                             eager=480*((1 << k)-1)+plain['tail_steps'],
                             run_products=old['run_only_products'],
                             run_predicates=old['run_only_predicates'],
                             matched=plain['generated'], clean=plain['clean'],
                             hits=plain['hit'], misses=plain['miss'], tail=plain['tail_steps'],
                             seeded=[dict(products=r['products'], predicates=r['predicates'],
                                          probes=r['fold_reads'], checks=r['fold'],
                                          changed=r['changed'], escape=r['escape'])
                                     for r in (left, right)]))
    return rows


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), HERE/'DEMAND.md',
             HERE/'changed_receipt.json', HERE/'endpoint_receipt.json', Path(prior.__file__)]
    result = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  whole=first(), small=exhaustive(), witnesses=collisions(), held=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'demand_receipt.json'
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
