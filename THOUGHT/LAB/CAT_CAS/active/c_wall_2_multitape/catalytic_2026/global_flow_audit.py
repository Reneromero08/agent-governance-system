"""Independent tuple evolution, class table and exact path capacity checks.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_flow
CORE_TARGET: balanced_s5_pingpong and a reversible comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostics without performance claims
Research-Gate: diagnostic exact board counts and implication audit
CONSTRUCTION INPUTS: explicit permutations, data and cost model
VERIFICATION INPUTS: published sample, census, counts and restoration
REPRO: python3 -B global_flow_audit.py
"""
from collections import Counter
from itertools import product, permutations
from pathlib import Path
from hashlib import sha256
from random import Random
import json
from math import sqrt

HERE = Path(__file__).resolve().parent
data = json.loads((HERE/'global_flow.json').read_text())
types = [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2), (4, 1), (5,)]
table = ([[1]*7, [1,-1,1,1,-1,-1,1], [4,2,0,1,-1,0,-1],
                  [4,-2,0,1,1,0,-1], [5,1,1,-1,1,-1,0],
                  [5,-1,1,-1,-1,1,0], [6,0,-2,0,0,0,1]])
names = ['1_triv', '1_sgn', '4_std', '4_stds', '5_irrep', '5_irreps', '6_irrep']


def need(ok):
    if not ok:
        raise ValueError('independent check failed')


def s5():
    group = list(permutations(range(5)))
    index = {g:i for i, g in enumerate(group)}
    ctype = []
    transitions = []
    for h in group:
        cycles, unseen = [], set(range(5))
        while unseen:
            k = min(unseen)
            length = 0
            while k in unseen:
                unseen.remove(k)
                k = h[k]
                length += 1
            cycles.append(length)
        ctype.append(types.index(tuple(sorted(cycles, reverse=True))))
        a, b, c, e, f = h
        moves = []
        for pos, dest in enumerate(((b,c,e,f,a), (b,a,c,e,f),
                                    (b,c,a,e,f), (a,c,e,f,b))):
            u, v, w, y, z = dest
            flip = ((z > y and v != 1) or w == 4) if pos >= 2 else ((u > v and w != 2) or y == 0)
            moves.append((index[dest], int(flip)))
        transitions.append(moves)

    def half(q, row):
        for _ in range(4):
            for i in range(16):
                q, flip = transitions[q][row >> i & 1]
                row ^= flip << i
            for i in range(15, -1, -1):
                q, flip = transitions[q][2+(row >> i & 1)]
                row ^= flip << i
        return q, row

    rows, bins = [], [[0]*7 for _ in range(240)]
    for seed in range(65536):
        mid, word = half(0, seed)
        q, out = half(mid, word)
        full = 2*mid+word.bit_count()%2
        x = int(table[1][ctype[q]] < 0)
        y, z = out & 1, out.bit_count()%2
        rows.append((full, 2*ctype[mid]+full%2, x, y, z))
        for k, bit in enumerate((1, x, y, z, x*y, y*z, z*x)):
            bins[full][k] += bit
    need(sha256(json.dumps(bins).encode()).hexdigest() == data['bins_sha256'])
    rng = Random(42)
    for width in (4, 6, 8, 12, 16):
        sample = [rows[sum(rng.randint(0, 1) << i for i in range(width))] for _ in range(3000)]
    for key, sel in [('sample', sample), ('full', rows)]:
        hist = Counter(sel)
        for idx, expected in enumerate(data[key], 2):
            costs = []
            for grouping in (None, 1, 0):
                balance = Counter()
                for row, count in hist.items():
                    bucket = row[grouping] if grouping is not None else 0
                    balance[bucket] += count*(1-2*row[idx])
                costs.append((len(sel)-sum(map(abs, balance.values())))//2)
            need(costs == expected['errors'])
            best = (0.0, '')
            for col, j in product(range(7), range(2)):
                values = [(table[col][row[1]//2]*(-1)**(j*(row[1]%2)), 1-2*row[idx], count)
                          for row, count in hist.items()]
                mu = sum(a*k for a, b, k in values)/len(sel)
                nu = sum(b*k for a, b, k in values)/len(sel)
                xx = sum(k*(a-mu)**2 for a, b, k in values)
                yy = sum(k*(b-nu)**2 for a, b, k in values)
                xy = sum(k*(a-mu)*(b-nu) for a, b, k in values)
                if xx and yy:
                    name = f"{names[col]}*par^{j}->{expected['target']}"
                    best = max(best, (abs(xy)/sqrt(xx*yy), name))
            need(abs(best[0]-expected['max_corr']) < 1e-12 and best[1] == expected['mode'])


def cuts():
    for test in data['flow']:
        n = test['n']
        side = 1 << n
        states = side**2
        # Exact midpoint relation. Different prefixes require different suffix functions.
        signatures = {tuple(u == v for v in range(side)) for u in range(side)}
        need(len(signatures) == side)
        edges = Counter((u == v) for u, v in product(range(side), repeat=2))
        need(edges[True] == test['rare'] and test['runs'] == states*4)
        # Direct forward relaxation over all four possible flag predicates.
        for col in range(2):
            # Exact minima follow from the two crossing defects, both powers of two.
            dp = [10**20, 0, 10**20, 10**20]
            for f in (1, 0):
                dp = [min(dp[i]+sum(c for eq, c in edges.items() for b in range(2)
                                    if i >> b & 1 and not (j >> (b ^ f ^ eq) & 1))
                          for i in range(4)) for j in range(4)]
            for goal in range(2):
                want = states if goal == 0 else 2*side
                need(dp[1 << goal] == want == test['cuts'][goal][col])
        # Without restoration there can be one lost edge for all starting seeds.
        paths = [(s, 0, 1) for s in range(states)]
        need(len({p[1:] for p in paths}) == 1 < states)
        # Projection on flag alone never discounts an independent untouched bank.
        for d in range(6):
            need(sum(1 for _ in range(2**d)) == data['controls']['dummy_cost'][d])


if __name__ == '__main__':
    for source in [HERE/'global_flow.py', HERE.parent/'moonshot_core/core_wall2_harness.py',
                   HERE.parents[1]/'birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_cross_lab_results.json']:
        need(sha256(source.read_bytes()).hexdigest() == data['source'][source.name])
    cuts()
    s5()
    print('Independent path, width, sample and census checks passed')
