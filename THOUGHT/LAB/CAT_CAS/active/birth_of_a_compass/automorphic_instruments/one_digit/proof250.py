"""Audit a transcript without buying new replies. Return a two- or three-bit refutation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import defaultdict


def check(rows, paid):
    """paid[(row, singleton)] is (purchased pattern bitset, raw answer bitset).

    Return a contradiction or one stable completion. A completion only
    certifies compatibility with the observed bits. It need not be unique.
    """
    rank = sorted(range(8), key=lambda q: sum(f[q] for f in rows.values()))
    thresholds = {}
    for i, f in rows.items():
        seq = [f[q] for q in rank]
        if sorted(seq) != seq or set(seq) != {0, 1}:
            raise ValueError("Non-threshold calibration")
        thresholds[i] = seq.index(1)
    changed = defaultdict(int)
    for (i, a), (masks, raw) in paid.items():
        if a not in (1, 2, 4) or masks < 1 or raw < 0 or raw & ~masks:
            raise ValueError("Invalid log")
        changed[a] |= raw ^ (masks if rows[i][a] else 0)
    active = [a for a, diff in changed.items() if diff]
    if not active:
        return dict(compatible=True, example=None)

    def forcing(a, bits):
        h = (bits & -bits).bit_length()
        bit = 1 << (h-1)
        for (i, b), (masks, raw) in paid.items():
            if b == a and masks & bit and bool(raw & bit) != rows[i][a]:
                return i, a, h, int(bool(raw & bit))
        raise ValueError("Missing activation")

    if len(active) > 1:
        return dict(compatible=False, witness=[forcing(a, changed[a]) for a in active[:2]])
    a, = active
    hits = changed[a]
    lower, upper = (0, None), (8, None)
    for (i, b), (masks, raw) in paid.items():
        if a != b:
            continue
        # At a pattern with any observed change the switch must be on.
        # Therefore *all* its paid bits bound the common replacement rank.
        yes = hits & raw
        no = hits & (masks ^ raw)
        t = thresholds[i]
        if yes and t > lower[0]:
            lower = (t, (i, a, (yes & -yes).bit_length(), 1))
        if no and t < upper[0]:
            upper = (t, (i, a, (no & -no).bit_length(), 0))
    if lower[0] < upper[0]:
        return dict(compatible=True, example=(a, rank[lower[0]], hits))

    proof = [lower[1], upper[1]]
    # Prefer a direct contradiction on a single pattern if one exists.
    # At a given threshold, process every zero before testing ones.
    zeroes = 0
    for t in range(1, 8):
        at = [i for i in rows if thresholds[i] == t and (i, a) in paid]
        for i in at:
            m, raw = paid[i, a]
            zeroes |= m ^ raw
        for i in at:
            both = paid[i, a][1] & zeroes
            if both:
                bit = both & -both
                h = bit.bit_length()
                j = next(k for (k, b), (m, y) in paid.items()
                         if b == a and thresholds[k] <= t and (m ^ y) & bit)
                return dict(compatible=False, witness=[(i, a, h, 1), (j, a, h, 0)])
    # At least one bound conflicts with the original rank. Any unchanged
    # bound on another pattern also needs a bit proving activation there.
    for i, b, h, v in proof[:]:
        if v == rows[i][b] and not any(j == h and z != rows[k][b] for k, _, j, z in proof):
            proof.append(forcing(a, 1 << (h-1)))
    return dict(compatible=False, witness=proof)
