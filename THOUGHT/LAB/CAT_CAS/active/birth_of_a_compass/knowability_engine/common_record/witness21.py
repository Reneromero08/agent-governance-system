"""Falsify extension to mode questions and audit a four-register digital tie.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B witness21.py --check
"""
from fractions import Fraction as F
from itertools import combinations
from archive import read, need, save, S, E

Q = 1 << 56
T = 1 << 24


def verify(block, groups, plan):
    # A rounded mixture of calibration centers is an admissible raw reading.
    # Error per component <= 1 calibration unit + 1/2 rounding unit.
    need(2 * (3 * E)**2 < (2 * S)**2, "rounded center outside disk")

    def packet(indices):
        return [round(F(sum(site[i][k] for i in indices), len(indices)))
                for site in block for k in (0, 1)]

    def output(values, arm):
        return [round(F(T * sum(a*b for a, b in zip(row, [S]+values, strict=True)), Q*S))
                for row in plan[arm]]

    counts = []
    for j, group in enumerate(groups):
        raw = [packet([i]) for i in group]
        need(all(output(x, "five") == [T*int(j == i) for i in range(5)]
                 for x in raw), "mode distinction retained")
        # The full instrument can tell these pure atoms apart under the disk law.
        for a, b in combinations(raw, 2):
            peak = max(S, 2 * max(map(abs, a+b)) + 2)
            need(max(abs(x-y) for x, y in zip(a, b, strict=True)) >
                 2 * (1 + (peak+E-1)//E), "full distinction unchecked")
        counts.append(len(raw)*(len(raw)-1)//2)
    outer = [g[0] for g in groups[:5]]
    inner = groups[5][0]
    stored = output(packet([inner]), "four")
    need(stored == output(packet(outer), "four"), "digitization separated rivals")
    need(output(packet([inner]), "five") != output(packet(outer), "five"), "fifth unused")
    return dict(pure_pairs=counts, outer=outer, inner=inner, shared=stored)


if __name__ == "__main__":
    rows = [verify(block, info["parts"], plan)
            for block, info, plan in zip(read("../entropy/menu"),
                                         read("../entropy/groups")["groups"],
                                         read("language")["plans"], strict=True)]
    print("Within-field pairs lost", sum(sum(r["pure_pairs"]) for r in rows), rows)
    save("witnesses", rows)
