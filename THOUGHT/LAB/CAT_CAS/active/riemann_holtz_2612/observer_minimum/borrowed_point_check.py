"""Exact census and full-state differential, no training.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: one-bit observer is diagnostic only.
REPRO: python3 -B -W error borrowed_point_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as h
from candidates import cand_s5_borrowed_point as c


class Source:
    def __init__(self, bits):
        self.bits = bits
        self.count = 0

    def __len__(self):
        return len(self.bits)

    def __getitem__(self, i):
        self.count += 1
        return self.bits[i]


def checked(a, b, d, target, w, k):
    x, y, bank = Source(a), Source(b), [d]
    ok = c.compare(x, y, bank)
    assert bank == [d] and ok == target
    extra = x.count-w
    assert y.count == w+extra and extra in {0, w-k}
    sham = c.compare(a, b, bank, omit=True)
    assert bank == [d] and sham == bool(extra)
    return int(sham and not target)


def census():
    words = list(product(range(2), repeat=8))
    end = [h.oracle_balanced_s5_pingpong(x, 8) for x in words]
    assert len(set(end)) == len(words)
    failures = [0]*8
    hist = Counter()
    for i, x in enumerate(words):
        for j, y in enumerate(words):
            n = 0
            for d in range(8):
                bad = checked(x, y, d, end[i] == end[j], 8, 3)
                n += bad
                failures[d] += bad
            if i != j:
                hist[n] += 1
    assert max(hist) <= 2 and min(failures) > 0
    assert all(checked(words[8+d], words[16], d, False, 8, 3) for d in range(8))
    for x, target in zip(words, end):
        for d in range(8):
            full(x, 8, d, target)
    return dict(pairs_with_n_bad_points=dict(sorted(hist.items())),
                collisions_by_seed=failures, wrong_without_fallback=sum(failures),
                exact_and_restored=256*256*8, full_endpoints_and_restorations=256*8,
                unequal_extra_x_reads=sum(failures)*5, unequal_cases=256*255*8,
                equal_cases=256*8, equal_extra_x_reads=5, worst_extra_x_reads=5)


def full(bits, w, d, target):
    x, m, bank = Source(bits), h.SpaceMeter(), [d]
    got = c.full(x, w, h.S5, m, bank)
    k, _ = c.params(w)
    m.assert_balanced()
    assert got == target and bank == [d] and x.count == 2*w-k


def wider():
    rng = Random(20261223203225)
    out = []
    for w in (8, 16, 32, 64, 128):
        k, p = c.params(w)
        assert (1 << k) < p < (2 << k)
        assert all(p%i for i in range(2, isqrt(p)+1))
        for d in (0, 1, (1 << k)-1, rng.randrange(1 << k)):
            a, b = [tuple(rng.randrange(2) for i in range(w)) for _ in range(2)]
            full(a, w, d, h.oracle_balanced_s5_pingpong(a, w))
            checked(a, a, d, True, w, k)
            checked(a, b, d, a == b, w, k)
            # For every point d, digits (1,0) and (0,d) collide.
            u, v = [tuple(map(int, format(j, '0%db' % w))) for j in (1 << k, d)]
            assert checked(u, v, d, False, w, k) == 1
        out.append([w, k, p, (w-k)*((w-1)//k)/(1 << k)])
    return out


def core():
    assert not h.check_candidate_ast(Path(c.__file__))
    tests = {}
    for name, fn in [('borrowed', c.solve_balanced_s5_pingpong),
                     ('direct', h._baseline_direct_s5)]:
        a = h.evaluate_balanced_s5_solver(fn)
        assert a['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING'
        tests[name] = dict(verdict=a['verdict'], marginal=a['marginal_vs_sqrtT'],
                           bits=[v['peak_bits'] for v in a['records']])
    return tests


if __name__ == '__main__':
    data = dict(census=census(), width_k_prime_max_mean_bound=wider(), full_core=core(),
                sha256={f.name:sha256(f.read_bytes()).hexdigest()
                        for f in map(Path,[__file__, c.__file__, h.__file__])})
    raw = json.dumps(data, indent=2, sort_keys=True)+'\n'
    if sys.argv[1:] == ['--verify']:
        assert (HERE/'borrowed_point_receipt.json').read_text() == raw
        print("Matched exact census, seeded controls and full harness")
    elif not sys.argv[1:]:
        print(raw, end='')
    else:
        raise SystemExit('use --verify or no arguments')
