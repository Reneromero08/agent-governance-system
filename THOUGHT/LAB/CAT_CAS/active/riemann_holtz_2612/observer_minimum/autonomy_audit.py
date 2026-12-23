"""Independent S5 transitions and residual equivalence across different cuts.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: autonomous_question
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite, read-once, final-bit certificate.
REPRO: python3 -B -W error autonomy_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("assertions required")


def independent(w):
    # Compose permutations as actual five-tuples. No core or solver imports.
    ps = list(permutations(range(5)))
    gates = [((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)),
             ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1))]
    words = np.arange(1 << w, dtype=np.int32)
    q = np.zeros(len(words), dtype=np.int32)
    for r in range(w):
        gen = gates[r & 1]
        step = np.array([[ps.index(tuple(p[i] for i in g)) for g in gen] for p in ps])
        if r & 1:
            flip = [int((e > d and b != 1) or c == 4) for a,b,c,d,e in ps]
        else:
            flip = [int((a > b and c != 2) or d == 0) for a,b,c,d,e in ps]
        flips = np.array(flip, dtype=np.int32)
        for i in reversed(range(w)) if r & 1 else range(w):
            q = step[q, (words >> i) & 1]
            words ^= flips[q] << i
    return (words & 1).astype('u1')


def offsets(positions):
    out = np.array([0], dtype='i4')
    for i in positions:
        out = np.concatenate((out, out + (1 << i)))
    return out


def census(y, row):
    w, r = row['w'], row['r']
    seen = Counter()
    copies = []
    deficient = {}
    penalties = 0
    for free in combinations(range(w), r):
        fixed = tuple(i for i in range(w) if i not in free)
        bases = offsets(fixed)
        matrix = y[bases[:, None] + offsets(free)]
        vals = np.packbits(matrix, axis=1).view('u8' if r == 6 else 'u4').ravel()
        unique, counts = np.unique(vals, return_counts=True)
        seen[len(unique)] += 1
        for v in unique[counts > 1]:
            copies.append((free, [int(b) for b in bases[vals == v]]))
        # Differentiate by exchanging column pairs, independent of word order.
        bad = set()
        for j in range(r):
            view = matrix.reshape(len(bases), -1, 2, 1 << j)
            equal = (view[:, :, 0] == view[:, :, 1]).all(axis=(1, 2))
            bad.update(np.flatnonzero(equal).tolist())
        for pos in bad:
            a = matrix[pos]
            ix = np.arange(len(a))
            support = tuple(i for j, i in enumerate(free) if np.any(a != a[ix ^ (1 << j)]))
            assert support, "early terminal"
            mask = sum(1 << i for i in support)
            sig = (support, a[(offsets(free) & ~mask) == 0].tobytes())
            if sig in deficient and deficient[sig] != free:
                penalties += 1
            deficient[sig] = free
    assert min(seen) == row['min_distinct'] and sum(seen.values()) == row['sets']
    assert sum(len(b)-1 for _, b in copies) == row['excess_copies']
    assert len(deficient)+penalties == row['incomplete_support']
    print(w, r, 'distinct histogram', dict(seen), 'cross-set losses', penalties, 'merges', copies)
    if r == 5:
        assert len(copies) == 2 and not penalties
        (u, p), (v, q) = copies
        # One first probe separates the two duplicate pairs if constant within
        # each pair and opposite across pairs. Pick the matching cut thereafter.
        separating = [i for i in range(w) if i not in u+v and
                      len({b >> i & 1 for b in p}) == len({b >> i & 1 for b in q}) == 1
                      and (p[0] ^ q[0]) >> i & 1]
        assert separating == [2]
        print('separating addresses', separating)
        # Exhaustively realize the information states at the cut. The
        # offline dictionary is intentionally not a workspace claim.
        ix = separating[0]
        labels = {}
        for x in range(1 << w):
            free = u if not ((x ^ p[0]) >> ix & 1) else v
            mask = sum(1 << i for i in free)
            bound = x & ~mask
            key = (free, bound)
            if key not in labels:
                labels[key] = (free, y[bound + offsets(free)].tobytes())
            addresses, vector = labels[key]
            off = sum(((x >> i) & 1) << j for j, i in enumerate(addresses))
            assert vector[off] == y[x]
        assert len(labels) == 2048 and len(set(labels.values())) == 2046
        print('achieved 2046 adaptive states at the cut on all 65536 words')


if __name__ == '__main__':
    receipt = json.loads(Path(__file__).with_name('autonomy_receipt.json').read_text())
    for record in receipt['tests']:
        w = record['width']
        y = independent(w)
        assert sha256(np.packbits(y, bitorder='little').tobytes()).hexdigest() == record['bit0_sha256']
        for row in receipt['cuts']:
            if row['w'] == w:
                census(y, row)
    print("Independent gate replay and cut checks passed")
