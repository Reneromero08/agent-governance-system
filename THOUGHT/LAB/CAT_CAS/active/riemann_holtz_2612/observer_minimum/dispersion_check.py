"""Census of input-steered probes and restored comparisons.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: endogenous_point_coverage
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: late comparisons only. Full transfer uses stock solver checks.
REPRO: python3 -B -W error dispersion_check.py --verify
"""
from collections import Counter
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
from candidates import cand_s5_dispersion as c


def minority(x, y, bank, k):
    # Count masked ones in the borrowed register plus one carry at width 8.
    # d occupies k clean bits throughout. Only d, carry and bank cross.
    d = bank[0]
    carry = 0
    mask = (1 << k)-1
    for i, b in enumerate(x):
        z = bank[0]+(b ^ ((d >> (i % k)) & 1))
        bank[0] = z & mask
        carry += z >> k
    count = (carry << k)+bank[0]-d
    bank[0] = d
    rare = int(2*count <= len(x))
    need = count if rare else len(x)-count
    reads = 0
    for i, b in enumerate(y):
        if (b ^ ((d >> (i % k)) & 1)) == rare:
            if reads == need:
                return False, reads
            reads += 1
            if x[i] != b:
                return False, reads
    return reads == need, reads


def full(x, seed, target):
    m = h.SpaceMeter()
    bank = [seed]
    assert c.full(x, len(x), h.S5, m, bank) == target
    m.assert_balanced()
    assert bank == [seed]


def census():
    words = list(product((0, 1), repeat=8))
    end = [h.oracle_balanced_s5_pingpong(x, 8) for x in words]
    assert len(set(end)) == 256
    rows = []
    for d in range(8):
        bank = [d]
        counts = Counter()
        paths = set()
        for i, x in enumerate(words):
            full(x, d, end[i])
            trace = []
            c.walk(x, bank, 3, 11, 8, trace=trace)
            assert set(trace) == set(range(8)) and bank == [d]
            paths.add(tuple(trace))
            for j, y in enumerate(words):
                eq = end[i] == end[j]
                for mode in ('feedback', 'fixed'):
                    trail = []
                    got, steps, _ = c.walk(x, bank, 3, 11, 3, y, mode=mode, trace=trail)
                    assert got == eq and bank == [d] and len(set(trail)) == steps
                    counts[mode+str(steps)] += 1
                same, used = minority(x, y, bank, 3)
                assert same == eq and used <= 4 and bank == [d]
                counts['minority'+str(used)] += 1
                if not eq:
                    counts['direct_late_reads'] += 9-(i ^ j).bit_length()
                else:
                    counts['direct_late_reads'] += 8
                for key, mode, n in [('frozen_false', 'frozen', 3),
                                     ('short_false', 'feedback', 2)]:
                    pred = c.walk(x, bank, 3, 11, n, y, mode=mode)[0]
                    assert bank == [d]
                    counts[key] += pred != eq
                broken = [d]
                c.walk(x, broken, 3, 11, 3, y, undo=False)
                counts['bad_restore'] += broken != [d]
        assert counts['short_false'] and counts['frozen_false'] and counts['bad_restore']
        assert len(paths) > 1
        rows.append(dict(seed=d, paths=len(paths), **counts))
    return rows


def wider():
    rng = Random(20261223203956)
    rows = []
    for w in (8, 16, 32, 64, 128):
        k, p, n = c.setup(w)
        assert p**(n-1) < 2**w <= p**n and n <= 2**k
        assert all(p%j for j in range(2, int(p**0.5)+1))
        cases = 0
        for d in (0, 1, (1 << k)-1, rng.randrange(1 << k)):
            for x in [(0,)*w,(1,)*w,tuple(i%2 for i in range(w)),
                      tuple(rng.randrange(2) for _ in range(w))]:
                target = h.oracle_balanced_s5_pingpong(x,w)
                full(x, d, target)
                cases += 1
                y = list(x)
                y[rng.randrange(w)] ^= 1
                for z in (x, tuple(y)):
                    bank = [d]
                    assert c.walk(x,bank,k,p,n,z)[0] == (x == z) and bank == [d]
                    ok, reads = minority(x,z,bank,k)
                    assert ok == (x == z) and reads <= w//2 and bank == [d]
        rows.append([w,k,p,n,cases])
    return rows


def screen():
    assert not h.check_candidate_ast(Path(c.__file__))
    out = {}
    for key, f in [('feedback', c.solve_balanced_s5_pingpong), ('direct',h._baseline_direct_s5)]:
        r = h.evaluate_balanced_s5_solver(f)
        assert r['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING'
        out[key] = dict(verdict=r['verdict'], marginal=r['marginal_vs_sqrtT'],
                        bits=[row['peak_bits'] for row in r['records']])
    return out


if __name__ == '__main__':
    data = dict(census=census(), widths_k_p_n_fullchecks=wider(), core=screen(),
                digests={p.name:sha256(p.read_bytes()).hexdigest()
                         for p in map(Path, [__file__, c.__file__, h.__file__])})
    raw = json.dumps(data, sort_keys=True, indent=2)+'\n'
    if sys.argv[1:] == ['--verify']:
        assert raw == (HERE/'dispersion_receipt.json').read_text()
        print("Full census, holdouts and harness match")
    elif not sys.argv[1:]:
        print(raw, end='')
    else:
        raise SystemExit('use --verify or no arguments')
