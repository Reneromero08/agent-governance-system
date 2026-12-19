"""Check how much the measured recursive outputs depend on the B5 bit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B -W error root_sensitivity.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, sensitivity of the saved 17-bit recursive fixture
BRANCH_STATUS: OPEN
OFF_MOONSHOT: host counterfactual on saved depth-10 timing fixtures
"""
from collections import Counter
from functools import reduce
import json
from operator import xor

from pathlib import Path
import runpy
from types import SimpleNamespace

run = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("run.py"))))

FULL = 131071


def fixtures(seed):
    step = run.sequence["step"]
    v = 0x754ca4b1 ^ ((seed * 0x9e3779b9) & 0xffffffff)
    trees = [[], []]
    for i in range(1024):
        v = step(v)
        trees[0].append(v & FULL)
        if i % 8 < 2:
            trees[1].append(FULL)
        else:
            v = step(v)
            trees[1].append(131040 | (v & 31))
    return trees


def parent(left, right, drop=False):
    bit = int(not drop and (left & right) == FULL)
    return ((left ^ (right << 1)) & (FULL - 1)) | bit


def reduce_tree(leaves, drop=False):
    levels = [leaves]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        levels.append([parent(x, y, drop) for x, y in zip(prev[::2], prev[1::2])])
    return levels


def suppress_one(levels, height, i):
    # The chosen gate returned one in its low bit. Recompute its ancestors.
    v = levels[height][i] & ~1
    for row in levels[height:-1]:
        v = parent(row[i-1], v) if i & 1 else parent(v, row[i+1])
        i //= 2
    return v


def main():
    run.require(run.report(run.HERE) == (run.HERE / "results.json").read_text(), "receipt replay")
    blocks = (run.HERE / "held.txt").read_text().split(">>> ")[1:]
    logs = dict(block.split("\n", 1) for block in blocks)
    truth = logs[f"{run.WIN} 0"].splitlines()[:6]
    tables = [int.from_bytes(bytes.fromhex(row.split()[2]), "little") for row in truth]
    run.require(len(tables) == 6 and reduce(xor, tables) == 0, "inactive readout XOR")
    # Move the same all-ones pair to a right child. Its bit then survives.
    for start, expected in [(0, 0), (2, 2)]:
        leaves = [0] * 1024
        leaves[start:start+2] = [FULL, FULL]
        run.require(reduce_tree(leaves)[-1][0] == expected == run.tree["reference"](leaves)[0],
                    "left/right control")
        run.require(reduce_tree(leaves, drop=True)[-1][0] == 0, "muted control")
    counts = Counter()
    changed = []
    for seed in run.SEEDS:
        for kind, leaves in enumerate(fixtures(seed)):
            levels = reduce_tree(leaves)
            root = levels[-1][0]
            muted = reduce_tree(leaves, drop=True)[-1][0]
            run.require(root == run.tree["reference"](leaves)[0], "wrong parent model")
            counts["trees"] += 1
            counts["unchanged_roots"] += root == muted
            if root != muted:
                changed.append([seed, run.LABELS[kind], root, muted])
            for arm in run.ARMS:
                for row in logs[f"{arm} {2*seed}"].splitlines()[1:-1]:
                    _, _, case, _, observed, _ = row.split()
                    if int(case) // 90 == kind:
                        run.require(int(observed) == root, "measured root mismatch")
                        counts["timed_rows"] += 1
                        counts["unchanged_rows"] += int(observed) == muted
            for h, row in enumerate(levels[1:], 1):
                for i, value in enumerate(row):
                    a, b = levels[h-1][2*i:2*i+2]
                    counts["parents"] += 1
                    counts["active"] += (a & b) >= 131040
                    counts["active_above_bottom"] += h > 1 and (a & b) >= 131040
                    if value & 1:
                        counts["ones"] += 1
                        counts["left_ones"] += i % 2 == 0
                        counts["individually_visible"] += suppress_one(levels, h, i) != root
    print(json.dumps(dict(counts=counts, changed=changed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
