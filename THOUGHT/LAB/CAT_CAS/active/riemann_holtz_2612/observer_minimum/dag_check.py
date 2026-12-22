"""Replay the three frozen tests on shared transition DAGs.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_live_dag
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error dag_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_live_dag as alg

if not __debug__:
    raise RuntimeError("require assertions")
S = core.S5


def tree(w):
    # Expand both incoming edge occurrences even with a common parent.
    h, last = 0, [0]*w
    for r in range(w):
        for i in range(w) if not r % 2 else reversed(range(w)):
            h = last[i] = 1 + h + last[i]
    return h


def check(bits, seed, stats, faults=False):
    w = len(bits)
    tape = list(bits)
    q = S.id_elem
    step_no = 0

    def audit(r, i, state, out, old, new, d, after):
        nonlocal q, step_no
        row, col = divmod(step_no, w)
        assert (r, i) == (row, w-1-col if row % 2 else col)
        step_no += 1
        step = S.step_rl if row % 2 else S.step_lr
        q, tape[i] = step(q, tape[i])
        start = i - i % 3
        assert (state, out) == (q, tape[i])
        assert new == sum(x << j for j, x in enumerate(tape[start:start+3]))
        stats['switches'] += (old.bit_count() ^ new.bit_count()) & 1
        stats['dirty_changes_inside'] += int(d != after)

    original = [sum(x << j for j, x in enumerate(seed[i:i+3]))
                for i in range(0, w, 3)]
    dirty = original.copy()
    got = alg.evaluate(bits, w, S, dirty, audit)
    assert step_no == w*w and dirty == original
    assert got == (q, tuple(tape)) == core.oracle_balanced_s5_pingpong(bits, w)
    stats.update(cases=1, restored=1, gates=step_no)
    if faults:
        for fault in ('fixed', 'omit'):
            dirty = original.copy()
            answer = alg.evaluate(bits, w, S, dirty, fault=fault)
            stats[fault+'_wrong_answer'] += int(answer != got)
            stats[fault+'_failed_repair'] += int(dirty != original)


def sharing():
    stats = Counter()
    for w in range(1, 7):
        for bits, seed in product(product((0, 1), repeat=w), repeat=2):
            check(bits, seed, stats, True)
    assert stats['fixed_failed_repair'] and stats['omit_failed_repair']
    return dict(stats)


def transform(x):
    return x ^ (4 if x & 3 == 3 else 0)


def rows_first(rows, inputs):
    answers = []
    for row in rows:
        y = 0
        for j, x in enumerate(inputs):
            if (row >> j) & 1:
                y ^= x ^ (((x & 1) * ((x >> 1) & 1)) << 2)
        answers.append(y)
    return answers


def stream(rows, inputs, bank=None):
    # Unmasked baseline uses just the accumulating array.
    acc = [0]*len(rows) if bank is None else bank.copy()
    for j, x in enumerate(inputs):
        v = transform(x)
        for i, row in enumerate(rows):
            if (row >> j) & 1:
                if bank is None:
                    acc[i] ^= v
                else:
                    a, d = acc[i], bank[i]
                    y = a ^ d
                    acc[i], bank[i] = alg.put(y ^ v, alg.original(a, d, y))
    if bank is not None:
        for i, d in enumerate(bank):
            a = acc[i]
            acc[i] = y = a ^ d
            bank[i] = alg.original(a, d, y)
    return acc


def certificate(rows, w):
    hist = Counter()
    for subset in range(1, 1 << len(rows)):
        y = 0
        for i, row in enumerate(rows):
            if (subset >> i) & 1:
                y ^= row
        hist[y.bit_count()] += 1
    assert sum(hist.values()) == 2**len(rows)-1
    return min(hist)


def late():
    assert sorted(map(transform, range(8))) == list(range(8))
    results = []
    for w in (32, 64, 128):
        k = w//8
        rng = Random(22122026+w)
        rows = [rng.getrandbits(w) for _ in range(k)]
        weak = [1 << i for i in range(k)]
        distance = certificate(rows, w)
        assert certificate(weak, w) == 1
        bound_num = (2**k-1)*sum(comb(w, j) for j in range(k+1))
        assert bound_num < 2**w
        for _ in range(32):
            x = [rng.randrange(8) for _ in range(w)]
            seed = [rng.randrange(8) for _ in range(k)]
            d = seed.copy()
            ys = stream(rows, x, d)
            assert d == seed and ys == rows_first(rows, x) == stream(rows, x)
            assert [transform(x[i]) for i in range(k)] == rows_first(weak, x)
        results.append(dict(w=w, k=k, rows=rows, min_weight=distance,
                            cut_lower_if_certified=3*k if distance > k else None,
                            terms=sum(row.bit_count() for row in rows),
                            row_sums=2**k-1, pairs=32, answers=32*k,
                            one_hot_cut_bits=0))
    return results


def capacity(w, k, labels):
    # One source bit per question. Relax to joint access to their union.
    maximum = 0
    for places in combinations(range(w), k):
        mask = sum(1 << i for i in places)
        buckets = Counter((x & mask, y) for x, y in enumerate(labels))
        largest = {}
        for (key, _), count in buckets.items():
            largest[key] = max(largest.get(key, 0), count)
        if sum(largest.values()) > maximum:
            maximum, witness = sum(largest.values()), places
    return dict(max_class=maximum, probe_set=witness,
                clean_lower=w-(maximum.bit_length()-1))


def one_probe(w, k):
    labels, identity, seen = [], [], set()
    for x in range(1 << w):
        bits = tuple((x >> i) & 1 for i in range(w))
        q, tape = core.oracle_balanced_s5_pingpong(bits, w)
        seen.add((q, tape))
        labels.append((q, tape[:k-1]))
        identity.append((S.id_elem, bits[:k-1]))
    assert len(seen) == 1 << w
    weak = capacity(w, k, identity)
    assert weak['clean_lower'] == 0
    return dict(w=w, k=k, full_outputs=len(seen), actual=capacity(w, k, labels),
                identity=weak)


def metered(solver):
    result = core.evaluate_balanced_s5_solver(solver)
    for row in result['records']:
        row.pop('tracemalloc_peak_bytes')
    return result


def transfer():
    for step in (S.step_lr, S.step_rl):
        assert len({step(q, b) for q in range(120) for b in (0, 1)}) == 240
    adaptive = metered(alg.solve_balanced_s5_pingpong)
    direct = metered(core._baseline_direct_s5)
    rng = Random(22122027)
    saved = []
    for row in adaptive['records']:
        w = row['w']
        stats = Counter()
        for _ in range(4):
            check(tuple(rng.randrange(2) for _ in range(w)),
                  tuple(rng.randrange(2) for _ in range(w)), stats)
        assert row['peak_bits'] == 2*w+alg.budget(w, w)
        saved.append(dict(w=w, adaptive_clean=w+alg.budget(w, w), borrowed=w,
                          direct_clean=w+alg.budget(w, w)-18,
                          final_q_tree=tree(w), **stats))
    return dict(holdouts=saved, adaptive=adaptive, direct=direct,
                single=[one_probe(w, k) for w, k in [(8, 2), (10, 3), (12, 4)]])


def main():
    files = [HERE/'DAG.md', Path(__file__), Path(alg.__file__), Path(core.__file__)]
    receipt = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                   small=sharing(), late=late(), core=transfer())
    data = json.dumps(receipt, sort_keys=True, indent=2)+'\n'
    path = HERE/'dag_receipt.json'
    if sys.argv[1:] == ['--verify']:
        if data != path.read_text():
            raise ValueError('receipt mismatch')
    elif sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    else:
        raise SystemExit('use --verify or --record')
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
