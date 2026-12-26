"""Compute the maximal menus of ordered probe types and a separating set of prices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from collections import Counter
from fractions import Fraction

from order_source import HOME, SETTINGS, check, seal, source_hashes
from edge_moments import Integrator, search
from lifts import families

LOCK = {
    "PROFILE_QUESTION.md": "4336521fddbbd59a35149402226a9cdcadad7f1fc77bc2f3ed4df89ebfdc2f78",
    "transfer.json": "116a4af5777be81479a1a01ad5a9a60be7acc4ad2ebbadf0083a21445f869716",
}
TWICE = (22, 29, 35)


def describe(h):
    x = [(h >> j) & 1 for j in range(11)]
    border = [x[i]+x[(i+1) % 11] for i in range(11)]
    key = sum(x), min(2, border.count(0)), min(2, border.count(2))
    # Types 0 and 1 are warm marks. Types 2, 3 and 4 are unseen
    # positions with zero, one and two bordering warm hits.
    kinds = [j for a, b in zip(x, border) for j in (a, b+2)]
    menus = set()
    for i, a in enumerate(kinds):
        mask = 0
        for j, b in enumerate(kinds):
            relation = 2 if i == j else int(abs(i-j) in (1, 21))
            mask |= 1 << (3*b+relation)
        menus.add((a, mask))
    keep = [(a, mask) for a, mask in menus if not any(
        a == t and mask != larger and (mask & larger) == mask for t, larger in menus)]
    # Check every dropped option is dominated by a retained option.
    for a, mask in menus:
        check(any(a == t and mask & larger == mask for t, larger in keep), "Lost option")
    return key, tuple(sorted(keep))


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Question changed")
    solver = Integrator(SETTINGS[0], families()["full"])
    table, menus, count = {}, {}, Counter()
    for h in range(2048):
        k, menu = describe(h)
        count[k] += 1
        check(menus.setdefault(k, menu) == menu, "Different legal continuations")
        n, c = solver.tables(h)
        weighted = 246*n+196*c
        values = []
        for twice in TWICE:
            z = twice*weighted-2*8978*n
            scores = search(solver.setting, z, [1, 1, 1, 0])[0]
            values.append(Fraction(scores["feedback"], 2*8978*67**2*n[22, 22]))
        check(table.setdefault(k, values) == values, "Different exact values")
    check(len(menus) == len({(k[0], v) for k, v in menus.items()}) == 26, "Menu count")
    check(len({(m, a if m > 5 else b) for m, a, b in menus}) == 26, "Minority form")
    rounded = {k: tuple(int(v*10**9) for v in vals) for k, vals in table.items()}
    check(len(set(rounded.values())) == 26, "Prices fail to distinguish profiles")
    results = dict(hashes=source_hashes(HOME, [*LOCK, "shape_certificate.py"]), twice_returns=TWICE,
                   histories=sum(count.values()), profiles=[
                       dict(key=k, multiplicity=count[k], menus=menus[k],
                            exact=[str(v) for v in table[k]], floor_billionths=rounded[k])
                       for k in sorted(table)])
    seal("shapes.json", results, write)
    print("History profiles", len(table), "distinct price triples", len(set(rounded.values())),
          flush=True)
    return results
