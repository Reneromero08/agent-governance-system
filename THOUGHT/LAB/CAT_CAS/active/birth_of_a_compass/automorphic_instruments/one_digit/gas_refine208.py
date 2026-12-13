"""Resolve loose disk bounds by subdivision and challenge every competing pair on the same input ranges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_refine208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations, product

import mpmath as mp

from band208 import check, finish, options, pins, require
from gas_boxes208 import compare, enclose
from gas_gap208 import NAMES, PRIMES, align, bounds, readings
from gas_sites208 import SRC, disks

SOURCES = ("gas_refine208.py", "sites.json", *SRC)


def inputs():
    data = {k: check(k+".json") for k in NAMES}
    forms = align(data["catalogue"]["forms"], data["eleven"]["packets"], 11)
    maps = {k: {f["index"]: f for f in data[k][name]}
            for k, name in (("base", "rows"), ("high", "rows"), ("next", "rows"), ("direct", "forms"))}
    cases = {}
    for f, packet, old, late, held in zip(forms, data["eleven"]["packets"], data["extension"]["rows"],
                                          data["four"]["rows"], data["fifth"]["rows"], strict=True):
        i = f["index"]
        args = [maps[k][i] for k in ("base", "high", "next")]
        cells = readings(f, old, late, held, *args, packet)[0]["expanded"]
        targets = [tuple(bounds(x, Q(1, 10**7)) for x in zip(a, b, strict=True))
                   for a, b in zip(*maps["direct"][i]["ratios"], strict=True)]
        cases[i] = cells, targets
    return cases


def subdivide(cells, targets, chosen, k):
    # Keep the entire original range, including the shared endpoints.
    p = PRIMES.index(int(k))
    a, b = cells[p]
    results = []
    with mp.workdps(80):
        for count in (1, 2, 4, 8, 16, 32):
            knots = [a+(b-a)*j//count for j in range(count+1)]
            require(knots[0] == a and knots[-1] == b and knots == sorted(knots), "Partition gap")
            scores = []
            for lo, hi in zip(knots[:-1], knots[1:], strict=True):
                local = list(cells)
                local[p] = (lo, hi)
                scores.append(disks(local, targets, chosen)[k])
            lower = min(map(max, scores))
            results.append(dict(n=count, endpoints=knots, levels=scores, minimum=lower))
            if lower > 1e-5:
                break
    return results


def challenge(pair, records, cases):
    candidates = []
    for r in sorted(records, key=lambda v: v["index"]):
        for k, t in sorted(r["budgets"].items(), key=lambda kv: int(kv[0])):
            statuses = [t["expanded"][j]["state"] for j in pair]
            if statuses == ["inside", "inside"]:
                return dict(index=r["index"], last=k, whole=True)
            if "excluded" not in statuses:
                candidates.append((r["index"], k))
    for i, k in candidates:
        cells, target = cases[i]
        m = PRIMES.index(int(k))+1
        for x, y in product((1, 0, 2), repeat=2):
            choices = [1]*(m-2)+[x, y]
            w = [a+(b-a)*v//2 for (a, b), v in zip(cells[:m], choices, strict=True)]
            require(all(a <= value <= b for (a, b), value in zip(cells[:m], w, strict=True)), "Outside")
            base, *den = enclose(PRIMES[:m], [(u, u) for u in w])
            tests = [compare(base, den[j], target[j]) for j in pair]
            if all(v["state"] == "inside" for v in tests):
                return dict(index=i, last=k, whole=False, points=w, tests=tests)
    return None


def run(write):
    src = pins(*SOURCES)
    cases = inputs()
    sites = check("sites.json")
    records = check("gas_gap.json")["rows"]
    require(sites["common"] == [[5, 6]], "Selection changed")
    pair = (5, 6)
    extra = [dict(index=i, last=k, steps=subdivide(*cases[i], pair, k))
             for k, ids in sites["disk_unconfirmed"].items() for i in ids]
    rest = [dict(pair=v, example=challenge(v, records, cases)) for v in combinations(range(7), 2) if v != pair]
    print("Disk subdivisions", [(r["index"], [q["minimum"] for q in r["steps"]]) for r in extra])
    print("Joint witnesses", sum(t["example"] is not None for t in rest), "of", len(rest),
          "remaining", [v["pair"] for v in rest if not v["example"]])
    finish("refined.json", src, write, disks=extra, competitors=rest,
           scope="Follow-up on loose bounds. Disk estimates are numerical. Competing pairs get the "
           "same real weight assignment at both sites, compared with the entire target rectangles.")


if __name__ == "__main__":
    run(options(__doc__).write)
