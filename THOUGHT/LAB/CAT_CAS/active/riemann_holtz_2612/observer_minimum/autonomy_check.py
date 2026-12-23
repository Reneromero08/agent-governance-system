"""Full finite census, controls, and all adaptive cut certificates.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: autonomous_question
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: single-bit diagnostic and exhaustive truth-space tests.
REPRO: python3 -B -W error autonomy_check.py --verify
"""
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
from random import Random
import sys

import numpy as np

import autonomy as a

if not __debug__:
    raise RuntimeError('require assertions')
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as h
from candidates import cand_s5_projection as old


def census(w, coords, indices):
    expected = {}
    for i in indices:
        x = tuple(i >> j & 1 for j in range(w))
        q, y = h.oracle_balanced_s5_pingpong(x, w)
        expected[i] = x, y+tuple(q >> j & 1 for j in range(7))
    answers = 0
    for j in coords:
        truth = a.pull(w, w, h.S5, j)
        tables = [a.compile_order(w, truth, d) for d in (0, 1)]
        if j == 0:
            first = truth
            info = [a.costs(table) for table in tables]
            wrong = a.pull(w, w, h.S5, j, True)
            fault = (wrong ^ first).bit_count()
            assert fault
        for x, values in expected.values():
            assert a.fixed(x, tables[0]) == values[j]
            for d in (0, 1):
                bank = [d]
                assert a.evaluate(x, tables, bank) == values[j] and bank == [d]
                assert a.evaluate(x, tables, bank, True) == values[j] and bank != [d]
                answers += 1
    data = dict(width=w, inputs=len(expected), coordinates=len(coords),
                seeded_answers=answers, omitted_toggle_failures=answers,
                wrong_prehead_bit0_full_domain=fault, bit0_tables=info,
                bit0_sha256=sha256(first.to_bytes(1 << (w-3), 'little')).hexdigest(),
                predicate_bits=120 << w, routed_bits=(120 << w)*w*w)
    return first, data


def cuts(truth, w, r):
    # One axis per address, from low to high. Pack each little-endian residual.
    raw = truth.to_bytes(1 << (w-3), 'little')
    cube = np.unpackbits(np.frombuffer(raw, dtype='u1'), bitorder='little')
    cube = cube.reshape((2,)*w, order='F')
    dtype = np.dtype('<u8' if r == 6 else '<u4')
    masks = np.array([a.zeros(r, i) for i in range(r)], dtype=dtype)
    n = 1 << (w-r)
    missing = repeated = 0
    first = None
    best = n
    for free in combinations(range(w), r):
        bound = tuple(i for i in range(w) if i not in free)
        a2 = cube.transpose(bound+free[::-1]).reshape(n, 1 << r)
        z = np.packbits(a2, axis=1, bitorder='little').view(dtype).ravel()
        # Each derivative needs only the rows with argument i set to zero.
        dep = np.ones(n, dtype=bool)
        for i, mask in enumerate(masks):
            dep &= ((z ^ (z >> (1 << i))) & mask) != 0
        distinct = len(np.unique(z))
        best = min(best, distinct)
        missing += n-int(dep.sum())
        repeated += n-distinct
        if first is None and (distinct < n or not dep.all()):
            first = dict(free=list(free), distinct=distinct, missing=n-int(dep.sum()))
    return dict(w=w, r=r, sets=comb(w, r), restrictions=n*comb(w, r),
                min_distinct=best, excess_copies=repeated, incomplete_support=missing,
                first_exception=first)


def build():
    rng = Random(202612232105)
    tests, cert = [], []
    for w in (8, 10, 12, 14, 16):
        cases = rng.sample(range(1 << w), 128) if w == 10 else range(1 << w)
        coords = range(w+7) if w in (8, 10) else [0]
        truth, results = census(w, coords, cases)
        tests.append(results)
        if w >= 12:
            cert.append(cuts(truth, w, 6))
        if w == 16:
            cert.append(cuts(truth, w, 5))
    parity = sum((x.bit_count() & 1) << x for x in range(1 << 12))
    control = cuts(parity, 12, 6)
    assert control['min_distinct'] == 2 and not control['incomplete_support']
    assert a.costs(a.compile_order(12, parity, 0))['label_bits'] == 1
    ref = h.evaluate_balanced_s5_solver(old.solve_balanced_s5_pingpong)
    assert ref['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING'
    return dict(tests=tests, cuts=cert, parity=control,
                prior_hybrid=[x['peak_bits'] for x in ref['records']],
                digests={p.name: sha256(p.read_bytes()).hexdigest() for p in
                         map(Path, [__file__, a.__file__, h.__file__, old.__file__, HERE/'AUTONOMY.md'])})


if __name__ == '__main__':
    result = json.dumps(build(), sort_keys=True, indent=2)+'\n'
    if sys.argv[1:] == ['--verify']:
        assert result == (HERE/'autonomy_receipt.json').read_text()
        print('All seeded answers, costs, adaptive cuts and controls match')
    elif not sys.argv[1:]:
        print(result, end='')
    else:
        raise SystemExit('use --verify or no arguments')
