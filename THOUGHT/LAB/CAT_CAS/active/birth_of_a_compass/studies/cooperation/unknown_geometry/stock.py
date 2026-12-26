"""Build fixed distance codes on a learned shape with any number of fault layers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter


def base_code(chart):
    """Assign private words, keeping the zero word free on each multi-family subtree."""
    cols, tokens, syntax = iter(chart.columns), iter(chart.tokens), iter(chart.shape)

    def build():
        if next(syntax) == ".":
            return (next(cols),), {next(tokens): 1, next(tokens): 0}
        left, low = build()
        right, high = build()
        if len(low) == len(high) == 2:
            x, y = low
            u, v = high
            return left+left+right, {x: 1, y: 2, u: 3, v: 7}
        if len(high) == 2:
            left, right, low, high = right, left, high, low
        if len(low) == 2:
            # Use an unassigned nonzero word in the other subtree.
            occupied = set(high.values())
            tag = next(k for k in range(1, len(occupied)+2) if k not in occupied)
            if tag >= 1 << len(right):
                raise ValueError("No spare word")
            low = {x: w | (tag << len(left)) for x, w in low.items()}
        return left+right, {**low, **{x: w << len(left) for x, w in high.items()}}

    return build()


def reports(chart, matrix, faults):
    cols, words = base_code(chart)
    probes = []
    for j, p in enumerate(cols):
        code = {}
        for x, row in enumerate(matrix):
            bit = words[x] >> j & 1
            if code.setdefault(row[p], bit) != bit:
                raise ValueError("Word depends on an inaccessible distinction")
        probes.append((p, sum(value << letter for letter, value in code.items())))
    markers = [(p, 1 << matrix[x][p]) for p, pair in
               zip(chart.columns, zip(chart.tokens[::2], chart.tokens[1::2])) for x in pair]
    return probes+markers*faults


def verify_code(chart, matrix, faults):
    probes = reports(chart, matrix, faults)
    stock = Counter(p for p, mask in probes if 0 < mask < 127)
    if sum(stock.values()) != len(probes) or any(
            stock[p] != 2*faults+1+int(p in chart.extras) for p in chart.columns):
        raise ValueError("Invalid fixed inventory")
    readings = {(p, k): 0 for p in chart.columns for k in range(7)}
    for j, (p, mask) in enumerate(probes):
        for k in range(7):
            readings[p, k] |= (mask >> k & 1) << j
    words = [sum(readings[p, z] for p, z in enumerate(row)) for row in matrix]
    distance = min((a ^ b).bit_count() for i, a in enumerate(words) for b in words[:i])
    if distance < 2*faults+1:
        raise ValueError("Insufficient Hamming distance")
    return distance
