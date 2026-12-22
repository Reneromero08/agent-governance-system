"""Whole-sweep certificates. Offline graph diagnostics never enter the solver.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: relative_sweep_return
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error sweep_check.py --verify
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
INV = tuple(S.mul[g].index(0) for g in (S.gR0, S.gR1))


def powers(g):
    out = []
    h = g
    while h:
        out.append(h)
        h = S.mul[g][h]
    return out


def allowed(pred, shifts):
    return [all(pred[S.mul[h][q]] == pred[q] for h in shifts) for q in range(120)]


def census(g, forever):
    shifts = powers(g) if forever else [g]
    left, right = allowed(S.nlL, shifts), allowed(S.nlR, shifts)
    start = (0, g)
    path = {start: ''}
    queue = [start]
    edges = {}
    reverse = defaultdict(set)
    while queue:
        u = queue.pop()
        a, b = u
        edges[u] = []
        for bit in (0, 1):
            l, mid = S.step_lr(a, bit)
            if not (left[l] and right[b] and (mid ^ S.nlR[b]) == bit):
                continue
            v = (l, S.mul[b][INV[mid]])
            edges[u].append(v)
            reverse[v].add(u)
            if v not in path:
                path[v] = path[u]+str(bit)
                queue.append(v)
    assert len(edges) <= 120**2
    good = {u for u in edges if u[0] == u[1]}
    queue = list(good)
    while queue:
        for v in reverse[queue.pop()]:
            if v not in good:
                queue.append(v)
                good.add(v)
    remaining = {u: set(edges[u]) & good for u in good}
    queue = [u for u in good if not remaining[u]]
    while queue:
        v = queue.pop()
        for u in reverse[v]:
            if v in remaining[u]:
                remaining[u].remove(v)
                if not remaining[u]:
                    queue.append(u)
    layer = Counter({start: 1})
    counts = []
    for _ in range(128):
        nxt = Counter()
        for u, n in layer.items():
            for v in edges[u]:
                nxt[v] += n
        layer = nxt
        counts.append(sum(n for (l, r), n in layer.items() if l == r))
    examples = [path[u] for u in good if u[0] == u[1] and path[u]]
    return dict(states=len(edges), productive=len(good), cycle=any(remaining.values()),
                counts=counts, example=min(examples, default=None, key=lambda x:(len(x), x)))


def graphs():
    generators = (S.gL0, S.gL1, S.gR0, S.gR1)
    reached = {0}
    while True:
        old = len(reached)
        reached |= {S.mul[q][g] for q in reached for g in generators}
        if old == len(reached):
            break
    assert len(reached) == 120
    out = dict(universal=[h for h in range(120) if all(allowed(S.nlL, [h]))
                         and all(allowed(S.nlR, [h]))])
    for label in ('next', 'forever'):
        data = [census(g, label == 'forever') for g in range(120)]
        out[label] = dict(states=sum(r['states'] for r in data),
                          productive=sum(r['productive'] for r in data),
                          cyclic=[g for g, r in enumerate(data) if r['cycle']],
                          examples={str(g):r['example'] for g,r in enumerate(data) if r['example']},
                          counts=[sum(r['counts'][j] for r in data) for j in range(128)])
    return out


def check_graphs(out):
    stats = Counter()
    for w in range(1, 11):
        fresh = Counter()
        for x in product((0, 1), repeat=w):
            g, y = core.oracle_balanced_s5_pingpong(x, 2)
            if y != x:
                continue
            fresh['tape_returns'] += 1
            # Traverse both sweeps, including the actual intermediate tape.
            tape = list(x)
            q = 0
            observed = []
            for pred, step, indices in ((S.nlL, S.step_lr, range(w)),
                                        (S.nlR, S.step_rl, reversed(range(w)))):
                for i in indices:
                    q, tape[i] = step(q, tape[i])
                    observed.append((q, pred))
            assert q == g and tuple(tape) == x
            for name, shifts in [('next', [g]), ('forever', powers(g))]:
                fresh[name] += all(p[S.mul[h][a]] == p[a] for a,p in observed for h in shifts)
            fresh['blind_errors'] += core.oracle_balanced_s5_pingpong(x, 4) != (S.mul[g][g], x)
        for label in ('next', 'forever'):
            assert fresh[label] == out[label]['counts'][w-1]
        stats.update(fresh)
    out['exhaustive'] = dict(stats)


from candidates import cand_s5_sweep as alg, cand_s5_demand as local


def run(x, group, answer, mode, seed=None):
    bank = [seed] if seed is not None else None
    stats = Counter()

    def event(name, n):
        stats[name] += n

    meter = core.SpaceMeter()
    got = alg.evaluate(x, len(x), group, bank, meter, mode, event)
    assert got == answer and (seed is None or bank == [seed])
    w = len(x)
    assert stats['sweeps'] + stats['skipped'] == w
    cells = w*stats['sweeps']
    stats['cells'] = cells
    stats['products'] = cells+stats['comparisons']+stats['powers']
    stats['predicates'] = cells+2*stats['comparisons']
    stats['source_reads'] = w+stats['source_checks']+stats['repair_reads']
    stats['saved_work'] = int(max(stats['products'], stats['predicates']) < w*w)
    stats['clean_bits'] = meter.peak_total_bits - int(bank is not None)
    if mode != 'cycle':
        stats['parity_updates'] = cells
    return stats


def compare(x, group=S, expected=None):
    if expected is None:
        expected = core.oracle_balanced_s5_pingpong(x, len(x))
    rows = dict(cycle=run(x, group, expected, 'cycle'), clean=run(x, group, expected, 'clean'))
    for b in (0, 1):
        a = run(x, group, expected, 'adaptive', b)
        for key in ('products', 'predicates', 'clean_bits', 'skipped', 'drift', 'prefix'):
            assert a[key] == rows['clean'][key]
        rows[f'seed{b}'] = a
    return rows


def exhaustive():
    table = []
    for w in range(1, 15):
        sums = defaultdict(Counter)
        events = []
        faults = Counter()
        for x in product((0, 1), repeat=w):
            answer = core.oracle_balanced_s5_pingpong(x, w)
            rows = compare(x, S, answer)
            if rows['clean']['skipped']:
                events.append(dict(word=''.join(map(str, x)), clean=rows['clean']))
            for name, stats in rows.items():
                sums[name].update(stats)
            for fault in ('parity', 'blind', 'repair'):
                for seed in (0, 1):
                    bank = [seed]
                    got = alg.evaluate(x, w, S, bank, core.SpaceMeter(), fault=fault)
                    faults[fault+'_wrong'] += got != answer
                    faults[fault+'_damaged'] += bank != [seed]
        for stats in sums.values():
            stats['clean_bits'] //= 1 << w
        table.append(dict(w=w, words=1 << w, runs=sums, skips=events, faults=faults))
    return table


def controls():
    source = json.loads((HERE/'endpoint_receipt.json').read_text())
    flat = core.S5Group()
    flat.nlL = flat.nlR = (0,)*120
    rows = []
    for witness in source['certificates']['witnesses']:
        x = tuple(map(int, witness['word']))
        w = len(x)
        real = compare(x)
        assert real['cycle']['prefix'] == real['clean']['prefix'] == 4
        # Independent product of the two generator words and binary powering.
        g = 0
        for b in x:
            g = S.mul[g][S.gL1 if b else S.gL0]
        for b in reversed(x):
            g = S.mul[g][S.gR1 if b else S.gR0]
        q, paid = g, 2*w
        for digit in bin(w//2)[3:]:
            q = S.mul[q][q]
            paid += 1
            if digit == '1':
                q = S.mul[q][g]
                paid += 1
        linear = compare(x, flat, (q, x))
        assert linear['clean']['skipped'] == w-2
        rows.append(dict(w=w, real=real, flat=linear, flat_trip=g, flat_direct=paid))
    return rows


def transfer():
    rows = []
    rng = Random(22132817)
    for w in (8, 16, 32, 64, 128):
        k = local.size(w)
        for case in [*range(8), 'zero', 'one', 'alternating']:
            if isinstance(case, int):
                v = rng.getrandbits(w)
                x = tuple(v >> j & 1 for j in range(w))
            else:
                x = {'zero': (0,)*w, 'one': (1,)*w, 'alternating': (0, 1)*(w//2)}[case]
            expected = core.oracle_balanced_s5_pingpong(x, w)
            rows4 = compare(x, S, expected)
            stats = Counter()

            def observe(kind, *info):
                stats[kind] += 1
                if kind == 'tail':
                    stats['tail_cells'] += info[0]

            meter = core.SpaceMeter()
            assert local.evaluate(x, w, S, None, meter, observe) == expected
            stats['cells'] = k*stats['miss'] + stats['tail_cells']
            assert stats['cells']+k*stats['hit'] == w*w
            stats['clean_bits'] = meter.peak_total_bits
            rows.append(dict(w=w, case=case, raw=w*w, k=k, local=stats, runs=rows4))
    return rows


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), Path(local.__file__),
             HERE/'SWEEP.md', HERE/'endpoint_receipt.json']
    graph = graphs()
    check_graphs(graph)
    result = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  graph=graph, small=exhaustive(), controls=controls(), held=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'sweep_receipt.json'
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
