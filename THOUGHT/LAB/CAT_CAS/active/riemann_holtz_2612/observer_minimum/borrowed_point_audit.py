"""Independent digit formula, direct cache and tiny certificate census.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: comparison controls only, no candidate promotion.
REPRO: python3 -B -W error borrowed_point_audit.py
"""
import json
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")


def direct(k):
    # Keep the leading k bits. Read the rest only if the leads agree.
    # End the comparison at the first mismatch. Count unequal ordered pairs.
    total = cases = worst = 0
    for x in range(256):
        for y in range(256):
            if x == y:
                continue
            probe = max(0, 9-k-(x ^ y).bit_length())
            worst = max(worst, probe)
            total += probe
            cases += 1
    return total, worst, cases


def check_certificates():
    # Every fiber of 3-bit prefixes. Count members isolable in r bit tests.
    for subset in range(1, 256):
        members = [x for x in range(8) if subset >> x & 1]
        for r in range(4):
            masks = [sum(1 << i for i in bits) for bits in combinations(range(3), r)]
            isolated = sum(any(all(x == y or (x ^ y) & mask for y in members)
                               for mask in masks) for x in members)
            assert isolated <= sum(comb(3, j) for j in range(r+1))


def main():
    data = json.loads(Path(__file__).with_name('borrowed_point_receipt.json').read_text())
    c = data['census']
    def residues(i):
        a, b, e = i >> 6, (i >> 3) & 7, i & 7
        return tuple((a*d*d + b*d + e) % 11 for d in range(8))
    table = [residues(i) for i in range(256)]
    totals = [sum(v*(v-1) for v in Counter(col).values()) for col in zip(*table)]
    hist = Counter(sum(i == j for i, j in zip(u, v))
                   for u, v in combinations(table, 2))
    assert c['collisions_by_seed'] == totals
    assert c['pairs_with_n_bad_points'] == {str(k):2*v for k, v in hist.items()}
    assert c['wrong_without_fallback'] == sum(totals)
    assert c['unequal_extra_x_reads'] == 5*sum(totals)
    assert c['exact_and_restored'] == 8*256**2
    assert max(hist) == 2 and min(totals) > 0
    for w, k, p, bound in data['width_k_prime_max_mean_bound']:
        assert all(p%i for i in range(2, p))
        assert bound == (w-k)*((w+k-1)//k-1)/2**k
    check_certificates()
    print('All 255 small fibers and all collision counts agree.')
    for k in (4, 7):
        total, worst, cases = direct(k)
        assert total == sum(256*((1 << (8-i))-1) for i in range(k, 8))
        print('cache bits, unequal late reads, worst, unequal cases:',k,total,worst,cases)
    print('borrowed mean late reads on unequal pairs:',
          c['unequal_extra_x_reads']/c['unequal_cases'])


if __name__ == '__main__':
    main()
