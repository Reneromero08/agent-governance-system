"""Build paired receivers with the same offer and contradictory strict best actions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel
"""
from functools import cache

import numpy as np

from sensor import (HOME, PINS, basis, check, packets, recenter, seal, source_hashes, universe)


@cache
def representatives():
    table, corners = universe()
    # Each block of maps has a single target corner.
    out = {}
    for c in range(5):
        block = np.flatnonzero(corners == c)
        for local in range(12):
            for physical in range(12):
                matches = np.flatnonzero(table[block, local] == physical)
                if len(matches):
                    out[c, local, physical] = int(block[matches[0]])
    return out


def cost(row, c):
    edges = recenter(c)[1]
    p = basis.prices(tuple(edges[e] for e in row["prefix"]), edges[row["edge"]])
    return p["take"]-p["wait"], p["paths"]


def run(write=False):
    # This step accesses values only after fixing the comparisons.
    # Original and contrary receivers have identical observable streams.
    rep = representatives()
    pairs = []
    for i, row in enumerate(packets()):
        margin, paths = cost(row, row["corner"])
        check(margin == row["margin"], "Different original incentive")
        for c in range(5):
            key = c, row["offer"], row["edge"]
            if key not in rep:
                continue
            alt, denom = cost(row, c)
            check(paths == denom and bool(row["menus"][c] >> row["edge"] & 1) == (alt >= 0),
                  "Different policy or probability")
            if margin*alt < 0:
                pairs.append(dict(i=i, before=row["truth"], after=rep[key], offer=row["offer"],
                                  edge=row["edge"], margin=margin, other=alt, paths=paths))
                break
    data = dict(hashes=source_hashes(HOME, [*PINS, "sensor.py", "misreport.py"]),
                same_offer_opposites=pairs)
    seal("misreport.json", data, write)
    print("Indistinguishable strict reversals", len(pairs))
    return data
