"""Check the printed witness by row/column cycle signatures alone.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_single_entry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error subtree_rigidity.py
"""
from pathlib import Path
import json

assert __debug__
gate = json.loads(Path(__file__).with_name('subtree_once_receipt.json').read_text())['challenge']['latin']


def cycles(first, second):
    p = dict(zip(first, second))
    lengths = []
    while p:
        start = next(iter(p))
        i, length = start, 0
        while i in p:
            i = p.pop(i)
            length += 1
        assert i == start
        lengths.append(length)
    return tuple(sorted(lengths))


def fixed(rows):
    for row in rows:
        assert sorted(row) == list(range(8))
    signatures = [sorted(cycles(row, other) for other in rows) for row in rows]
    return [i for i, sig in enumerate(signatures) if signatures.count(sig) == 1]


rows = fixed(gate)
cols = fixed(list(zip(*gate)))
assert rows == [0, 1, 2, 4, 5, 6]
assert cols == [0, 1, 4, 5, 6, 7]
symbols = {gate[i][j] for i in rows for j in cols}
assert symbols == set(range(8))
# With all symbols fixed, one fixed row forces every column fixed,
# and one fixed column forces every row fixed.
print('Independent rigidity check passed:', rows, cols, sorted(symbols))
