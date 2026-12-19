"""Cross-check orbit membership and all hyperplane implications.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, find minimal obstructions by subspace containment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite kernel lattice
"""
from collections import Counter

from . import census

require = census.require


def hyperplanes(b):
    # One hyperplane per nonzero dual word. Solve for its lowest pivot.
    for f in range(1, 1 << len(b)):
        i = (f & -f).bit_length()-1
        yield tuple(v ^ (b[i] if (f >> j) & 1 else 0)
                    for j, v in enumerate(b) if j != i)


def check_cover(root, kernels, sat):
    """Compute every downward edge from scratch, independently of coset extension."""
    require(set(kernels) == set(sat) and sat[()], "missing classification")
    stats = {}
    for d in range(1, 7):
        level = [b for b in kernels if len(b) == d]
        mass = 0
        incoming = Counter()
        minimal = []
        # The reference word transform uses the opposite slot convention.
        # It still permutes all five slots and applies one common GL(4).
        changed = [tuple(census.ref.transform_kernel_word(x, [3,6,12,8], [1,2,3,4,0])
                         for x in reversed(b)) for b in level]
        require(census.identify(root, changed) == level, "relabeling changed an orbit")
        if d == 1:
            parents = iter([()] * len(level))
        else:
            parents = iter(census.identify(root, [p for b in level for p in hyperplanes(b)]))
        for b in level:
            hits = 0
            for _ in range((1 << d)-1):
                p = next(parents)
                require(p in kernels and len(p) == d-1, "missing parent")
                incoming[p] += kernels[b]
                mass += kernels[b]
                hits += not sat[p]
            require(not (sat[b] and hits), "quotient monotonicity violated")
            if not sat[b] and not hits:
                minimal.append(b)
        for p, count in incoming.items():
            require(count % kernels[p] == 0, "nonintegral extension count")
        stats[d] = dict(incidence=mass, minimal=minimal)
    return stats
