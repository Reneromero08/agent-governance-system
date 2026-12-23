"""Check selective late probes against the unchanged oracle.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reprobe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: single-bit cut. Full output checked separately.
REPRO: python3 -B -W error reprobe_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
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
from candidates import cand_s5_reprobe as c


class Source:
    def __init__(self, x):
        self.x = x
        self.probes = []

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        self.probes.append(i)
        return self.x[i]


def word(u, w):
    return tuple(u >> j & 1 for j in range(w))


def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            i = v.bit_length()
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    return len(pivots)


def coverage(rows):
    # Normalize replies by the first answer. Each four-row set must
    # split all eight ways as the 512 suffixes vary.
    count = 0
    for i, j, k in combinations(range(127), 3):
        a, b = rows[i] ^ rows[j], rows[i] ^ rows[k]
        p, q = a & b, a & ~b
        r, s = ~a & b, ((1 << 512)-1) ^ (a | b)
        for l in range(k+1, 128):
            z = rows[i] ^ rows[l]
            if not (p & z and p & ~z and q & z and q & ~z and
                    r & z and r & ~z and s & z and s & ~z):
                return dict(passed=count, witness=[i, j, k, l])
            count += 1
    return dict(passed=count, witness=None)


def exhaustive():
    rows = [0]*128
    histogram = [Counter(), Counter()]
    bad = undo = clean = 0
    for value in range(1 << 16):
        x = word(value, 16)
        expected = h.oracle_balanced_s5_pingpong(x, 16)[1][0]
        rows[value & 127] |= expected << (value >> 7)
        for d in (0, 1):
            src, bank = Source(x), [d]
            got = c.question(src, 16, h.S5, bank)
            assert got == expected and bank == [d]
            assert src.probes[:43] == list(range(7)) + 4*list(range(7, 16))
            assert len(src.probes) in (43, 44)
            i = src.probes[43] if len(src.probes) == 44 else -1
            assert -1 <= i < 7
            histogram[d][str(i)] += 1
            if i != -1:
                bad += (got ^ x[i] ^ x[(i+1) % 7]) != expected
            # The only dirty write before undo is the encoder toggle.
            z = [d]
            c.encode(x, z)
            undo += z != [d]
    assert bad and undo == 131072
    for u in range(128):
        x = word(u, 7)
        base = u ^ c.MASKS[(u >> 4) & 3]
        for y in range(512):
            bits = [(rows[base ^ m] >> y) & 1 for m in c.MASKS]
            assert c.select(x, base, bits) == (rows[u] >> y) & 1
            clean += 1
    odd = [y for y in range(512) if sum((v >> y) & 1 for v in rows) & 1]
    return dict(addresses=[dict(c) for c in histogram], rotated_errors=bad,
                no_return_errors=undo, clean_checks=clean, rank=rank(rows),
                distinct=len(set(rows)), coverage=coverage(rows),
                odd_columns=len(odd), first_odd=next(iter(odd), None),
                truth_sha256=sha256(b''.join(v.to_bytes(64, 'little') for v in rows)).hexdigest())


def fixed(x, t, defer=False):
    # Store 0..4 and recover 5,6 after reading the suffix.
    row = [0]*len(x)
    for i in range(5):
        row[i] = x[i]
    if not defer:
        for j in (5, 6):
            _ = x[j]
        del _
    for i in range(7, len(x)):
        row[i] = x[i]
    row[5], row[6] = x[5], x[6]
    return c.run(row, t, h.S5), tuple(row)


def full():
    rng = Random(202612232113)
    data = []
    for w in (8, 16, 32, 64, 128):
        hist = Counter()
        for _ in range(16):
            x = word(rng.getrandbits(w), w)
            expected = h.oracle_balanced_s5_pingpong(x, w)
            f = Source(x)
            assert fixed(f, w) == expected and len(f.probes) == w+2
            f = Source(x)
            assert fixed(f, w, True) == expected and len(f.probes) == w
            for d in (0, 1):
                src, bank, m = Source(x), [d], h.SpaceMeter()
                assert c.full(src, w, h.S5, m, bank) == expected and bank == [d]
                m.assert_balanced()
                assert m.peak_total_bits == c.charge(w, w, 4)
                assert src.probes[:w] == list(range(w))
                assert all(0 <= i < 7 for i in src.probes[w:])
                hist[len(src.probes)-w] += 1
                assert c.question(x, w, h.S5, bank) == expected[1][0] and bank == [d]
        data.append(dict(w=w, seeded=32, peak_full=c.charge(w,w,4),
                         peak_single=c.charge(w,w,1), extra_reads=dict(hist),
                         full_steps=4*w*w, direct_steps=w*w))
    return data


def screen():
    assert not h.check_candidate_ast(Path(c.__file__))
    ans = {}
    for name, f in [('selector', c.solve_balanced_s5_pingpong), ('direct', h._baseline_direct_s5)]:
        trial = h.evaluate_balanced_s5_solver(f)
        assert trial['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING'
        ans[name] = dict(bits=[row['peak_bits'] for row in trial['records']],
                         verdict=trial['verdict'], marginal=trial['marginal_vs_sqrtT'])
    return ans


if __name__ == '__main__':
    result = dict(census=exhaustive(), full=full(), screen=screen(),
                  digests={p.name: sha256(p.read_bytes()).hexdigest() for p in
                           map(Path,[__file__,c.__file__,h.__file__,HERE/'REPROBE.md'])})
    raw = json.dumps(result, indent=2, sort_keys=True)+'\n'
    if sys.argv[1:] == ['--verify']:
        assert raw == (HERE/'reprobe_receipt.json').read_text()
        print('All words, tapes, address tests, holdouts and core match')
    elif not sys.argv[1:]:
        print(raw, end='')
    else:
        raise SystemExit('use --verify or no arguments')
