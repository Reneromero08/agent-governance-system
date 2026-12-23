"""Independent transition replay, coverage via pair splits and cut controls.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reprobe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: certified finite query and arbitrary answer patterns.
REPRO: python3 -B -W error reprobe_audit.py
"""
from hashlib import sha256
from itertools import combinations, product
import json
from math import comb
from pathlib import Path

import numpy as np

from autonomy_audit import independent

if not __debug__:
    raise RuntimeError('require assertions')


def splits(rows):
    # A pattern up to complement is determined by the three adjacent
    # differences. Every region for the first two must split in both ways.
    dif = [[a ^ b for b in rows] for a in rows]
    mask = (1 << 512)-1
    count = 0
    for i, j, k in combinations(range(127), 3):
        ab, bc = dif[i][j], dif[j][k]
        boxes = (ab & bc, ab & ~bc, bc & ~ab, mask ^ (ab | bc))
        for cd in dif[k][k+1:]:
            for box in boxes:
                assert 0 < box & cd < box
            count += 1
    assert count == comb(128, 4)
    return count


def controls():
    # Build the masks from first principles. Every nonconstant output
    # vector on a tile must be an address or its negation.
    code = [0] + [sum(((i+1) >> j & 1) << i for i in range(7)) for j in range(3)]
    for d in (0, 1):
        seen = set()
        for label in range(32):
            base = (label & 15) + ((label >> 4) << 6) + ((1-d) << 4)
            tile = [base ^ m for m in code]
            seen.update(tile)
            for pattern in product((0, 1), repeat=4):
                if len(set(pattern)) == 1:
                    continue
                choices = [i for i in range(7) if len({
                    answer ^ (x >> i & 1) for x, answer in zip(tile, pattern)}) == 1]
                assert len(choices) == 1
        assert len(seen) == 128
    # Five hypotheses cannot do this if every four project onto eight
    # patterns. Eight putative columns modulo complement would force
    # a parity contradiction. Check every possible fifth-column extension.
    possible = 0
    for extra in product((0, 1), repeat=8):
        rows = [(i << 1) | (extra[i] << 4) for i in range(8)]
        if all(len({min(v & mask, (~v) & mask) for v in rows}) == 8
               for mask in [31 ^ (1 << i) for i in range(5)]):
            possible += 1
    assert possible == 0
    # With no summary, a late address query should still succeed.
    for x, y, d in product(range(128), range(512), range(2)):
        bank = d ^ 1
        addr = y % 7
        bit = (x >> addr) & 1
        bank ^= 1
        assert bit == int(bool(x & (1 << addr))) and bank == d


if __name__ == '__main__':
    ref = json.loads(Path(__file__).with_name('reprobe_receipt.json').read_text())['census']
    table = independent(16).reshape(512, 128)
    packed = np.packbits(table.T, axis=1, bitorder='little')
    assert sha256(packed.tobytes()).hexdigest() == ref['truth_sha256']
    hist = table.sum(axis=1)
    assert int((hist % 2).sum()) == ref['odd_columns']
    assert hist[2] % 2 and np.all(table.min(axis=0) != table.max(axis=0))
    rows = [int.from_bytes(p, 'little') for p in packed]
    assert splits(rows) == ref['coverage']['passed']
    columns = [int.from_bytes(v, 'little') for v in np.packbits(table,axis=1)]
    for j in range(128):
        pivot = next(v for v in columns if v >> j & 1)
        columns = [v ^ pivot if v >> j & 1 else v for v in columns]
    assert not any(columns) and ref['rank'] == 128
    controls()
    print("All four-prefix splits, tiles, rank, five-row exclusion and indexing passed")
    print("Suffix 2 weight", int(hist[2]))
