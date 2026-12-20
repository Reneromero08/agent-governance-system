"""Prospective gates for recursive nonlinear calibration. Fail before timing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
"""
from collections import Counter

FULL = (1 << 17) - 1
DELTA = 0x12d6b
HEIGHTS = (6, 9, 11)
FAMILIES = ("cover", "runs")
ARMS = ("direct", "uniform", "split", "table")
SEEDS = range(65, 97)
BLOCKS = range(8)
GEOMETRY_GAIN = 1.05


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rotate(x, n):
    return ((x << n) & FULL) | (x >> (17-n))


def argument(a, b, family):
    if family == 0:
        return a | b | rotate(a, 5) | rotate(b, 9)
    z = a ^ rotate(b, 11)
    return z | rotate(z, 1) | rotate(z, 2) | rotate(z, 3)


def combine(a, b, family, force=None):
    bit = argument(a, b, family) == FULL if force is None else force
    # Unequal invertible linear maps. A common rotation would retain
    # only the parity of the gate outputs at a given level.
    left = a ^ ((a << 5) & FULL)
    return rotate(left, 3) ^ rotate(b, 7) ^ (DELTA if bit else 0)


def leaves(seed, height):
    v = (seed * 0x9e3779b9 ^ height * 0x85ebca6b) & 0xffffffff
    row = []
    for _ in range(1 << height):
        v ^= (v << 13) & 0xffffffff
        v ^= v >> 17
        v ^= (v << 5) & 0xffffffff
        row.append(v & FULL)
    return row


def layers(seed, height, family):
    rows = [leaves(seed, height)]
    for _ in range(height):
        row = rows[-1]
        rows.append([combine(a, b, family) for a, b in zip(row[::2], row[1::2])])
    return rows


def clamp(rows, family, level, bit):
    # Replace every gate at one height, then recompute all its ancestors.
    # Level zero means replace every gate in the entire tree.
    row = rows[max(0, level-1)]
    first = True
    while len(row) > 1:
        value = bit if first or level == 0 else None
        row = [combine(a, b, family, value) for a, b in zip(row[::2], row[1::2])]
        first = False
    return row[0]


def flip(rows, family, level, i):
    # Change exactly one nonlinear output. Recompute only its ancestor path.
    v = rows[level][i] ^ DELTA
    changed_gate = False
    for h in range(level, len(rows)-1):
        row = rows[h]
        a, b = (row[i-1], v) if i & 1 else (v, row[i+1])
        before = argument(row[i & ~1], row[i | 1], family) == FULL
        changed_gate |= (argument(a, b, family) == FULL) != before
        v = combine(a, b, family)
        i //= 2
    return v, changed_gate


def gate(stats, height, ntrees):
    require(len(stats) == height+1, "incomplete coverage")
    require(stats[0]["mute"] * 4 >= 3*ntrees, "all-zero substitution survives")
    for level, s in enumerate(stats[1:], 1):
        require(s["nodes"] == ntrees << (height-level), "missing nodes")
        require(0 < s["ones"] < s["nodes"], "constant gate")
        require(min(s["zero"], s["one"])*8 >= ntrees, "level clamp invisible")
        require(s["visible"]*100 >= 98*s["nodes"], "gate flips disappear")
        if level < height:
            require(s["downstream"] > 0, "no nonlinear propagation")
        if level <= height-4:
            require(s["distinct"] >= 5*ntrees, "effects collapse to level parity")


def qualify(height, family, seeds):
    stats = [Counter() for _ in range(height+1)]
    expected = {}
    for seed in seeds:
        rows = layers(seed, height, family)
        root = rows[-1][0]
        muted = clamp(rows, family, 0, 0)
        stats[0]["mute"] += root != muted
        answers = [root, muted]
        for level in range(1, height+1):
            s = stats[level]
            for bit, label in enumerate(("zero", "one")):
                other = clamp(rows, family, level, bit)
                s[label] += other != root
                answers.append(other)
            effects = set()
            for i in range(len(rows[level])):
                a, b = rows[level-1][2*i:2*i+2]
                s["ones"] += argument(a, b, family) == FULL
                s["nodes"] += 1
                v, changed_gate = flip(rows, family, level, i)
                effects.add(v ^ root)
                s["visible"] += v != root
                s["downstream"] += changed_gate
            s["distinct"] += len(effects - {0})
        expected[seed, height, family] = answers
    gate(stats, height, len(seeds))
    return stats, expected


def qualify_all(seeds=SEEDS):
    stats, expected = {}, {}
    for family, name in enumerate(FAMILIES):
        for height in HEIGHTS:
            key = f"{name}-{height}"
            stats[key], answers = qualify(height, family, seeds)
            expected.update(answers)
    return stats, expected
