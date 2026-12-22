"""Test complete order loss using the equal-magnitude locus alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh boundary292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

from audit292 import listing
from design282 import check,pin,save
from verify290 import decode,mask


def common_scale(boxes):
    check(all(l<h for l,h in boxes),"positive widths")
    floor = max(0,*(l for l,h in boxes[:3]))
    ceiling = min(*(h for l,h in boxes),*(-l for l,h in boxes[3:]))
    return floor,ceiling


def run():
    inputs = ["spatial290.json","audit292.json"]
    data,audit = [json.loads(Path(p).read_bytes()) for p in inputs]
    rows = [r["channels"] for r in data["rows"]]
    lost = []
    types = Counter()
    signs = listing()
    for (i,j),opts in zip(combinations(range(76),2),audit["orders"],strict=True):
        z = decode(rows[i],rows[j],data["scale"])
        l,h = common_scale(z)
        check((l<h)==(len(opts)==36),"diagonal test")
        if l<h:
            lost.append(dict(pair=[i,j],mask=mask(z),lower=l,upper=h))
        if len(opts)==2:
            u,v = opts
            diffs = sum(v.index(a)>v.index(b) for a,b in combinations(u,2))
            types["sign" if signs[u]!=signs[v] else "same"] += 1
            types["flips_"+str(diffs)] += 1
    print(types,[(r["pair"],r["mask"]) for r in lost])
    save("boundary292.json",dict(inputs={p:pin(p) for p in inputs},complete=lost,
                                 denominator=2*(100*data["scale"])**2,twos=dict(types)))


if __name__=="__main__":
    run()
