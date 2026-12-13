"""Independent exhaustive count-rule checks and lower/upper certificate verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from math import prod

from evidence import EXTERIOR, SYMBOLS, bounds, check, rank, verify


def supports(size):
    return [(4 << i) for i in range(size)] + [
        (4 << i) | (4 << j) for i, j in combinations(range(size), 2)]


def cost(h, mask):
    return sum(v for j, v in h.items() if not ((4 << j) & mask))


def merge(possible, full):
    lo, hi = full, 0
    for s in possible:
        lo &= s
        hi |= s
    return lo, hi


def exhaustive():
    size = 4
    full, masks = ((1 << size)-1) << 2, supports(size)
    records = [Counter(xs) for k in range(5)
               for xs in combinations_with_replacement(range(size), k)]
    counts = Counter()
    for left, right in product(records, repeat=2):
        rows = [left, right]
        pairs = [(u, v, cost(left, u)+cost(right, v)) for u, v in product(masks, repeat=2)]
        ranks = [rank(h) for h in rows]
        for e in range(4):
            fits = [(u, v) for u, v, k in pairs if k <= e]
            slack = e-sum(r[0] for r in ranks)
            check(bool(fits) == (slack >= 0), "Consistency")
            counts["cases"] += 1
            counts["worlds"] += len(fits)
            if not fits:
                counts["inconsistent"] += 1
                continue
            projections = tuple(zip(*fits))
            if prod(len(set(z)) for z in projections) > len(fits):
                counts["coupled"] += 1
            for h, values, (_, b, c) in zip(rows, projections, ranks):
                check(merge(values, full) == bounds(h, b, c, slack, full), "Wrong envelope")
    return dict(counts)


def audit(result, table, e, bad):
    """Rebuild all counts from the charged transcript, then check each proof."""
    ledger, plan, cert = result.ledger, result.plan, result.proof
    hist = {cell: Counter() for cell in ledger.cells}
    observed_errors = 0
    for p, i, x in ledger.calls:
        hist[p, i][x] += 1
        observed_errors += not bool(table[p][i] & (4 << x))
    check(observed_errors == bad <= e and hist == ledger.cells, "Calibration drift")
    # Score each observed one- or two-letter support directly. For the
    # 64-symbol alphabet all absent symbols play identical roles.
    def alternatives(h):
        seen = sorted(h)
        absent = [x for x in range(SYMBOLS) if x not in h]
        ids = seen+absent[:2]
        options = [4 << j for j in ids]+[(4 << j) | (4 << k) for j, k in combinations(ids, 2)]
        return [(s, cost(h, s)) for s in options], absent

    local = {k: alternatives(h) for k, h in hist.items()}
    base = {k: min(c for _, c in opts) for k, (opts, _) in local.items()}
    slack = e-sum(base.values())
    check(slack == ledger.slack >= 0, "Global slack")
    unclear = 0
    for k, (opts, absent) in local.items():
        fits = [s for s, c in opts if c <= base[k]+slack]
        lo, hi = merge(fits, EXTERIOR)
        if absent and hi & (4 << absent[0]):
            hi |= sum(4 << x for x in absent)
        check((lo, hi) == ledger.envelope[k], "Cellwise version space")
        p, i = k
        check(lo & table[p][i] == lo and hi & table[p][i] == table[p][i], "Lost truth")
        unclear += lo != hi
    if plan:
        depth = verify(ledger.table(1), plan, cert)
        forced = ledger.table(0)
        for group in cert["disjoint"]:
            for p in (0, 1):
                hit = {group[0]}
                while len(hit) < len(group):
                    layer = {j for j in group if j not in hit and
                             any(forced[p][j] & forced[p][i] for i in hit)}
                    check(layer, "Unproved lower bound")
                    hit.update(layer)
    else:
        depth = None
    return unclear, depth
