"""Check the frozen receipt without executing the adaptive algorithm.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reentry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reentry_audit.py
"""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

assert __debug__
base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[1]/'c_wall_2_multitape/moonshot_core'))
from core_wall2_harness import _tree_node_fn as core
z = json.loads((base/'reentry_receipt.json').read_text())
g = json.loads((base/'subtree_once_receipt.json').read_text())['challenge']['latin']


def check_decisions(law, row):
    # Possible answers given the old prefix and then one known grandchild.
    # Enumerate full sets, with no early exit or replay logic.
    for key, orders in [('adaptive', [0, 1]), ('fixed', [0])]:
        counts = Counter()
        for x in product(range(8), repeat=4):
            children = [law(1, i, x[2*i], x[2*i+1], 3) for i in range(2)]
            for side in orders:
                low = children[side] & 6
                args = children.copy()
                args[side] ^= 1
                if law(2, 0, *args, 3) == law(2, 0, *children, 3):
                    counts['skip'] += 1
                    continue
                slot = children[1-side] % 2
                allowed = {law(1, side, a, b, 3) for a, b in product(range(8), repeat=2)
                           if (a, b)[slot] == x[2*side+slot]}
                choices = len(allowed & {low, low+1})
                assert choices in (1, 2)
                counts['half' if choices == 1 else 'full'] += 1
        assert all(counts[k] == row[key].get(k, 0) for k in ['skip', 'half', 'full'])
        assert sum(counts.values()) == row[key]['runs']


for row in z['single']:
    law = {'latin': lambda h, i, x, y, b: g[x][y],
           'projection': lambda h, i, x, y, b: x if h == 1 else x ^ y, 'core': core}
    check_decisions(law[row['law']], row)
for row in z['transfer']['runs']:
    n = 1 << row['h']
    for key, count in [('adaptive', 8), ('fixed', 4)]:
        v = row[key]
        assert v['runs'] == count
        assert v['ordinary_reads'] == n*count
        assert v['total_reads'] == n*count+v['replay_words']
        if row['law'] == 'latin':
            assert v['distinct_repeated'] == (n-2)*count
            assert v['total_reads'] == n*count*(row['h']+1)//2
assert z['bounds']['partial_by_coverage'] == {str(j): x for j, x in enumerate([2, 64, 768, 4096, 8200])}
print('Independent completion sets, full-replay costs and decoder counts matched.')
