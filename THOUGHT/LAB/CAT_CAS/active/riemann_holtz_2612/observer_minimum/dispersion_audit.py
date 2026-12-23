"""Independent partition counts, direct certificate, and exact core bills.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: endogenous_point_coverage
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: independent equality controls only.
REPRO: python3 -B -W error dispersion_audit.py
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json

if not __debug__:
    raise RuntimeError("assertions required")
HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/'dispersion_receipt.json').read_text())


def verify_partition(seed, feedback):
    # Each bucket groups inputs that have provided identical replies so far.
    groups = {tuple(range(256)): ([], set(range(8)))}
    counts = []
    for depth in range(8):
        more = {}
        for members, (path, free) in groups.items():
            if depth == 0:
                z = seed
            else:
                z = min(free, key=lambda a: (a-seed) % 8)
                if feedback and value(members[0], path[-1]) % 2:
                    z = max(free, key=lambda a: (a-seed) % 8)
            parts = defaultdict(list)
            for x in members:
                parts[value(x, z)].append(x)
            for group in parts.values():
                more[tuple(group)] = path+[z], free-{z}
        groups = more
        counts.append(sum(len(m)**2 for m in groups))
    assert counts[2:] == [256]*6
    return counts, len({tuple(path) for path, _ in groups.values()})


def value(x, z):
    return ((x//64)*z**2 + ((x//8)%8)*z + x%8) % 11


def clean_counts():
    # No mask, no dirty tape. Compare the specified positions with bit sets.
    reads = Counter()
    for x in range(256):
        ones = x.bit_count()
        invert = ones > 4
        n = min(ones, 8-ones)
        for y in range(256):
            bits = y ^ (255 if invert else 0)
            used = 0
            while bits and used < n:
                b = bits.bit_length()-1
                used += 1
                if (x ^ y) & (1 << b):
                    break
                bits ^= 1 << b
            assert (bits == 0 and used == n) == (x == y)
            reads['minority'+str(used)] += 1
    return reads


def two_reply_trap():
    # For a fixed unequal pair, how many initial tapes fail twice?
    worst = [0, 0]
    for x, y in combinations(range(256), 2):
        bad = {z for z in range(8) if value(x, z) == value(y, z)}
        fixed = sum((z+1)%8 in bad for z in bad)
        steered = sum((z+1-2*(value(x,z)%2))%8 in bad for z in bad)
        if (x,y) == (8,64):
            assert bad == {0,1} and (fixed,steered) == (1,2)
        worst = [max(worst[0],fixed),max(worst[1],steered)]
    assert worst == [1,2]
    print('Worst seeds still tied after two replies (fixed, feedback):', worst)


def main():
    two_reply_trap()
    clean = clean_counts()
    totals = Counter()
    for d, row in enumerate(DATA['census']):
        assert row['seed'] == d
        totals.update(row)
        for key, v in clean.items():
            assert row[key] == v
        for mode in ('feedback','fixed'):
            (one, two, *_), paths = verify_partition(d, mode == 'feedback')
            assert [row[mode+str(j)] for j in (1, 2, 3)] == [65536-one, one-two, two]
            assert row['frozen_false'] == one-256 and row['bad_restore'] == one
            assert row['direct_late_reads'] == sum(65536 >> i for i in range(8))
            if mode == 'feedback':
                assert paths == row['paths'] and two-256 == row['short_false']
            else:
                assert paths == 1
    for i, (w, k, p, n, cases) in enumerate(DATA['widths_k_p_n_fullchecks']):
        assert all(p%j for j in range(2,p)) and 2**k < p < 2**(k+1)
        assert p**(n-1) < 2**w <= p**n
        assert n <= 2**k and (n-1)*k < w <= n*k and cases == 16
        assert DATA['core']['feedback']['bits'][i] == (n+14)*(k+1)+k+8*w.bit_length()+16
        assert DATA['core']['direct']['bits'][i] == w+7
    print('Clean minority histogram per seed:', sorted(clean.items()))
    for mode in ('feedback','fixed','minority'):
        print(mode, sum(i*totals[mode+str(i)] for i in range(5)))
    print('Independent partitions, probe counts, transcript bound and space bills agree.')


if __name__ == '__main__':
    main()
