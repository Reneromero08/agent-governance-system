"""Check the response for every table and every legal mask by bit-parallel simulation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter

from learner import expand, search
from ring import rank, require, turns


def patterns(p):
    # Bit f of column i is the reading at cursor i for response table f.
    for i in range(p):
        size = 1 << i
        stripe = ((1 << size)-1) << size
        stride = 2*size
        while stride < 1 << p:
            stripe |= stripe << stride
            stride *= 2
        yield stripe


def subset_xors(columns):
    sums = [0]
    for column in columns:
        sums += [v ^ column for v in sums]
    return sums


def census(p, code):
    require(p in (8, 16), "Census restricted to finite populations at 8 and 16")
    width = 1 << p
    full = (1 << width)-1
    # Exclude the two constant truth tables. Group all others by measured
    # rotation rank, independent of the mask generator or the device sampler.
    population = [bytearray(width//8) for _ in range(p)]
    for f in range(1, width-1):
        h = rank(f, p)-1
        population[h][f//8] |= 1 << (f % 8)
    groups = [int.from_bytes(row, "little") for row in population]
    counts = [g.bit_count() for g in groups]
    require(counts == [0]+[1 << j for j in range(1, p)], "Unexpected rank counts")
    silent = [0]
    for group in groups[:-1]:
        silent.append(silent[-1] | group)
    half = p//2
    columns = list(patterns(p))
    left = subset_xors(columns[:half])
    right = subset_xors(columns[half:])
    small = (1 << half)-1
    valid = sum(groups)
    levels = {}
    for mask in range(1, width):
        if mask.bit_count() % 2:
            continue
        always_one, always_zero = valid, valid
        # Evaluate all hidden starting cursors, in parallel over truth tables.
        for shifted in turns(mask, p):
            answer = left[shifted & small] ^ right[shifted >> half]
            always_one &= answer
            always_zero &= full ^ answer
        level = p-rank(mask, p)
        require(always_one == groups[level] and always_zero == silent[level],
                f"Incorrect comparison at mask {mask}")
        levels[mask] = level
    masks = expand(p, code)
    successes = 0
    for h in range(1, p):
        def feedback(m):
            if h == levels[m]:
                return "split"
            return "variable" if h > levels[m] else "unchanged"
        chosen = search(p, feedback, masks, code & 1)
        if chosen is not None and levels[chosen] == h:
            successes += counts[h]
    return dict(tables=width-2, hits=successes, masks=len(levels),
                comparisons=(width-2)*len(levels), rank_counts=counts[1:],
                masks_by_level=dict(Counter(levels.values())),
                best_fixed=max(counts), learned_order=[levels[m] for m in masks])
