"""Maximize the number of answer strings left usable by either sign.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from learner import ALL, SITES, check


def weights(layers):
    """A row at deadline t remains possible on 2**(r-t) complete answer strings."""
    return [(rows, bit, 1 << (len(layers)-i-1)) for i, (rows, bit) in enumerate(layers)]


def branch_sizes(layers, cols):
    terms = weights(layers)
    total = sum(rows.bit_count()*size for rows, bit, size in terms)
    space = 1 << (len(layers)-1)
    out = []
    for col in cols:
        one = sum((rows & (col ^ (bit*ALL))).bit_count()*size for rows, bit, size in terms)
        out.append((min(total-one, space), min(one, space)))
    return out


def winners(layers, cols):
    ranks = [(a+b, min(a, b)) for a, b in branch_sizes(layers, cols)]
    top = max(ranks)
    return tuple(j for j in SITES if ranks[j] == top)


def use_forecast(model):
    return 2*model.unit*model.direct.bit_count() > model.mass()


def check_chart(layers, cols, row_map, site_map, flips):
    """A second ordering receives only the live row sets and anonymous columns."""
    check(sorted(row_map) == list(range(96)) and sorted(site_map) == list(SITES), "Invalid chart")
    def rename(mask):
        return sum(1 << j for i, j in enumerate(row_map) if mask >> i & 1)
    changed = [0]*16
    for i, j in enumerate(site_map):
        changed[j] = rename(cols[i]) ^ (ALL*(flips >> j & 1))
    shifted = [(rename(rows), need) for rows, need in layers]
    check({site_map[i] for i in winners(layers, cols)} == set(winners(shifted, changed)),
          "Chart-dependent best actions")
