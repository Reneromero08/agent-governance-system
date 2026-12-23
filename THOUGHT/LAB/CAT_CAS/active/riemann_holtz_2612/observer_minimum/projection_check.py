"""Audit restored requests, all waiting frames and full transfer.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: streamed_projection
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: individual requests only. Stock core for the full task.
REPRO: python3 -B -W error projection_check.py --verify
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("require assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as h
from candidates import cand_s5_projection as c


class Source:
    def __init__(self, x):
        self.x = x
        self.reads = 0

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        assert 0 <= i < len(self.x)
        self.reads += 1
        return self.x[i]


class Count:
    id_elem = h.S5.id_elem
    steps = 0

    def step_lr(self, q, bit):
        self.steps += 1
        return h.S5.step_lr(q, bit)

    def step_rl(self, q, bit):
        self.steps += 1
        return h.S5.step_rl(q, bit)


class Audit(h.SpaceMeter):
    # Independent test-only witnesses. The solver gets no cursor snapshot.
    def __init__(self, bank):
        super().__init__()
        self.bank = bank
        self.entries = []

    def push_frame(self, bits):
        self.entries.append(self.bank[0])
        super().push_frame(bits)

    def pop_frame(self):
        assert self.entries.pop() == self.bank[0]
        super().pop_frame()


def packed(y, j, k):
    return sum(bit << i for i, bit in enumerate(y[j*k:(j+1)*k]))


def run(x, t, d, mode, expected, hybrid=False):
    w = len(x)
    params = c.setup(w)
    k, p, n, size, _, _ = params
    base, frame = c.charges(w, t, params)
    bank = [d]
    m, src, s = Audit(bank), Source(x), Count()
    if hybrid:
        assert c.full(src, t, s, m, bank, mode) == expected
    else:
        m.alloc_reg(base)
        for j in range(n):
            q, digit = c.digit(src, t, j, s, bank, params, m, frame, mode)
            assert (q, digit) == (expected[0], packed(expected[1], j, k))
            assert bank == [d]
        m.free_reg(base)
    m.assert_balanced()
    assert bank == [d] and not m.entries
    depth = 1 if hybrid else t
    factor = n*size
    calls = n*sum(factor**i for i in range(depth))
    assert m.total_calls == calls and m.peak_depth == depth
    assert src.reads == w*factor**depth
    assert s.steps == w*(size*calls + (t-1 if hybrid else 0))
    assert m.peak_total_bits == base + frame*depth + (w if hybrid else 0)
    return dict(reads=src.reads, steps=s.steps, peak=m.peak_total_bits,
                restored_calls=calls, powers=calls*size*(n+2),
                modular_products=calls*(size*(n+1)+1))


def census(w, t):
    params = c.setup(w)
    k = params[0]
    counts = dict(cases=0, frozen_errors=0, undo_errors=0)
    for x in product(range(2), repeat=w):
        target = h.oracle_balanced_s5_pingpong(x, t)
        for d in range(1 << k):
            a = run(x, t, d, 'feedback', target)
            assert a == run(x, t, d, 'fixed', target)
            counts['cases'] += 1
            if t == 1:
                for mode in ('frozen', 'no_undo'):
                    bank = [d]
                    ans = c.digit(x, 1, 0, h.S5, bank, params, h.SpaceMeter(), 0, mode)
                    if mode == 'frozen':
                        counts['frozen_errors'] += ans != (target[0], packed(target[1], 0, k))
                    else:
                        counts['undo_errors'] += bank != [d]
    if t == 1:
        assert counts['frozen_errors'] and counts['undo_errors']
    else:
        counts = dict(cases=counts['cases'])
    return dict(w=w, depth=t, per_schedule=counts, per_answer=a)


def holdouts():
    rng = Random(202612232054)
    rows = []
    for w in (8, 16, 32, 64, 128):
        k, p, n, size, g, _ = c.setup(w)
        for d in (0, (1 << k)-1, rng.randrange(1 << k), rng.randrange(1 << k)):
            for _ in range(4):
                x = tuple(rng.getrandbits(1) for i in range(w))
                target = h.oracle_balanced_s5_pingpong(x, w)
                a = run(x, w, d, 'feedback', target, True)
                assert a == run(x, w, d, 'fixed', target, True)
        rows.append(dict(w=w, k=k, p=p, n=n, N=size, generator=g,
                         cases_per_schedule=16, hybrid=a))
    return rows


def screen():
    assert not h.check_candidate_ast(Path(c.__file__))
    out = {}
    for key, f in [('feedback', c.solve_balanced_s5_pingpong), ('direct', h._baseline_direct_s5)]:
        r = h.evaluate_balanced_s5_solver(f)
        assert r['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING'
        out[key] = dict(verdict=r['verdict'], marginal=r['marginal_vs_sqrtT'],
                        bits=[row['peak_bits'] for row in r['records']])
    return out


if __name__ == '__main__':
    data = dict(census=[census(*a) for a in [(4, 4), (8, 1), (8, 2)]],
                holdouts=holdouts(), core=screen(),
                digests={p.name:sha256(p.read_bytes()).hexdigest()
                         for p in map(Path, [__file__, c.__file__, h.__file__, HERE/'PROJECTION.md'])})
    raw = json.dumps(data, sort_keys=True, indent=2)+'\n'
    if sys.argv[1:] == ['--verify']:
        assert raw == (HERE/'projection_receipt.json').read_text()
        print("Census, nested restoration, costs, holdouts and core match")
    elif not sys.argv[1:]:
        print(raw, end='')
    else:
        raise SystemExit('use --verify or no arguments')
