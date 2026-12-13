"""Give passing assignments for individual sites and pairs, with one common weight vector per test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations

from band210 import check, finish, options, pins, require
from batch210 import both, SECONDARY
from choose210 import FIXED, LENGTHS
from game210 import K, SITES, game, mask, read_lower, signature
from gas_boxes208 import compare, enclose, units, SCALE
from gas_gap208 import CUTS, NAMES, PRIMES, align, bounds, readings
from menu210 import CUTOFF

SRC = ("witness210.py", "game210.py", "gas_boxes208.py", "gas_gap208.py", "batch210.py",
       "choose210.py", "menu210.py", "score198.py", "gas_gap.json", "decisions.json",
       "extra_results.json", "results.json", "retry.json", *(k+".json" for k in NAMES if k != "results"))
PAD = Q(1, 10**7)


def inside(box, value):
    # The two outward endpoints may overreach by strictly less than one tick.
    # Stay strictly inside both to give a valid point in the original range.
    a, b = box
    require(a+1 <= value <= b-1, "Weight or target outside the original range")
    return (value, value)


def nearest(base, denom, ranges):
    # A candidate, never assumed optimal. Use the centers only to pick a point.
    (a, b), (u, v) = ([s+t for s, t in z] for z in (base, denom))
    n = u*u+v*v
    require(n > 0, "Undefined ratio")
    targets = []
    for coord, box in zip((a*u+b*v, b*u-a*v), ranges, strict=True):
        t = min(max(round(Q(SCALE*coord, n)), box[0]+1), box[1]-1)
        targets.append(inside(box, t))
    return tuple(targets)


def upper(base, d, r):
    value = compare(base, d, r)
    return Q(value["distance2"][1], value["denominator2"][0])/CUTOFF


def trial(weights, cells, refs):
    size = len(weights)
    values = [inside(c, w) for c, w in zip(cells[:size], weights, strict=True)]
    base, *den = enclose(PRIMES[:size], values)
    targets, padded, direct = [], [], []
    for j, d in enumerate(den):
        observations = [mesh[j] for mesh in refs]
        boxes = tuple(bounds(pair, PAD) for pair in zip(*observations, strict=True))
        r = nearest(base, d, boxes)
        targets.append([t[0] for t in r])
        padded.append(upper(base, d, r))
        direct.append(max(upper(base, d, tuple(units(Q(x), Q(x)) for x in z)) for z in observations))
    return padded, direct, targets


def greedy(cells, weights, refs, j):
    # Probe inner endpoints while retaining a single admissible assignment.
    # Rank candidates on the worse of the two actual numerical references.
    w = list(weights)
    best = trial(w, cells, refs)[1][j]
    for h, (a, b) in enumerate(cells[:len(w)]):
        choice = w[h]
        for x in (a+1, b-1):
            w[h] = x
            value = trial(w, cells, refs)[1][j]
            if value < best:
                best, choice = value, x
        w[h] = choice
        if best < 1:
            break
    return w


def attempts(cells, center, inferred, refs, low):
    n = len(inferred)
    outcomes = {}

    def add(tag, weights):
        padded, direct, targets = trial(weights, cells, refs)
        require(all(x <= y and x <= z for x, y, z in zip(low, padded, direct, strict=True)),
                "A feasible point contradicted a lower bound")
        outcomes[tag] = dict(weights=weights, targets=targets, padded=padded, direct=direct)

    add("center", [round(Q(x)*SCALE) for x in center[:n]])
    if any(x < 1 <= y for x, y in zip(low, outcomes["center"]["direct"], strict=True)):
        add("estimate", [round(Q(x)*SCALE) for x in inferred])
        add("midpoint", [(a+b)//2 for a, b in cells[:n]])
        for j in SITES:
            if low[j] < 1 and min(z["direct"][j] for z in outcomes.values()) >= 1:
                add("greedy"+str(j), greedy(cells, outcomes["center"]["weights"], refs, j))
    return outcomes


def cases():
    bank = {k: both(k+".json") for k in NAMES}
    packets = bank["eleven"]["packets"]
    forms = align(bank["catalogue"]["forms"], packets, 11)
    maps = {k: {r["index"]: r for r in bank[k][field]} for k, field in
            (("base", "rows"), ("high", "rows"), ("next", "rows"), ("direct", "forms"))}
    for f, p, ext, four, fifth, rec, choice in zip(forms, packets, bank["extension"]["rows"],
            bank["four"]["rows"], bank["fifth"]["rows"], check("gas_gap.json")["rows"],
            check("decisions.json")["rows"], strict=True):
        i = f["index"]
        require(i == rec["index"] == choice["index"], "Packet order")
        grids = [maps[k][i] for k in ("base", "high", "next")]
        boxes, center, old, more = readings(f, ext, four, fifth, *grids, p)
        yield choice, read_lower(rec, LENGTHS), maps["direct"][i]["ratios"], boxes["expanded"], center, old, more


def serialize(v):
    return {k: list(map(str, z)) if k in ("padded", "direct") else z for k, z in v.items()}


def combine(case):
    choice, lower, refs, cells, center, old, more = case
    i = choice["index"]
    points = []
    for k, n in enumerate(CUTS):
        estimated = (old if n <= 25 else more)[:n]
        points.append(attempts(cells, center, estimated, refs, [v[k] for v in lower]))
    high = [[min(min(r["padded"][j], r["direct"][j]) for r in attempts.values())
             for attempts in points] for j in SITES]
    direct = [[min(r["direct"][j] for r in attempts.values()) for attempts in points] for j in SITES]
    # A mesh value is itself in the padded rectangle, so its upper bound
    # can also witness existence in that rectangle.
    lo, hi = game(lower), game(high)
    require(signature(lower) == choice["game"] and lo["a"] <= hi["a"] and lo["b"] <= hi["b"], "Bounds")
    pairs = []
    for pair in combinations(SITES, 2):
        for k, excluded in enumerate(mask(lower, pair)):
            if excluded:
                continue
            row = dict(sites=list(pair), last=LENGTHS[k], direct=None, padded=None)
            for tag, r in points[k].items():
                if max(r["direct"][j] for j in pair) < 1:
                    row["direct"] = tag
                if max(min(r["padded"][j], r["direct"][j]) for j in pair) < 1:
                    row["padded"] = tag
            pairs.append(row)
    unproved = [[j, LENGTHS[k]] for j in SITES for k in K if lower[j][k] < 1 <= high[j][k]]
    return dict(packet=choice["packet"], index=i, reference_ok=choice["valid"], secondary=choice["packet"] in SECONDARY,
                low=choice["game"], upper=signature(high), raw=signature(direct),
                radius_lower=str(max(Q(0), (lo["b"]-hi["a"])/2)),
                radius_upper=str((hi["b"]-lo["a"])/2),
                forced=hi["a"] < 1 <= lo["b"], forced_on_mesh=game(direct)["a"] < 1 <= lo["b"],
                open_cells=unproved, pairs=pairs,
                attempts=[{tag: serialize(r) for tag, r in z.items()} for z in points])


def quarantine(decisions, results):
    # Keep the failed comparator in the arithmetic audit. It receives no credit.
    faults = [[17, "wave"], [17, "first triple"]]
    require(not decisions["valid"] and len(decisions["rows"]) == 32 and
            [(v["packet"], v["index"]) for v in decisions["rows"] if not v["valid"]] == [(0, 17)],
            "Unexpected reference exclusions")
    for data in results:
        require(data["legacy"]["checks"]["faults"] == faults and not data["tests"]["reference"]
                and 17 in data["joint"]["wave_gas"]["failed"], "Changed reference fault")
    for group in decisions["groups"].values():
        require(0 in group["absent"] and all(17 in m["failed"] for m in group["methods"].values()),
                "Excluded state earned credit")
    return [17]


def run(write):
    src = pins(*SRC)
    excluded = quarantine(check("decisions.json"), [check(k) for k in ("results.json", "extra_results.json")])
    rows = [combine(case) for case in cases()]
    positive = [t["index"] for t in rows if t["reference_ok"] and Q(t["radius_lower"]) > 0]
    cases_for_pair = [dict(index=r["index"], **p) for r in rows for p in r["pairs"] if tuple(p["sites"]) == FIXED]
    print("Positive radius despite uncertainty", len(positive), "open cells", sum(len(r["open_cells"]) for r in rows))
    print("Fixed pair failures", cases_for_pair)
    print("Forced", [r["index"] for r in rows if r["forced"]], "raw", [r["index"] for r in rows if r["forced_on_mesh"]])
    finish("witnesses.json", src, write, rows=rows, excluded=excluded, positive=positive, fixed=cases_for_pair, scale=SCALE,
           scope="State 17 is arithmetic only and excluded from credit. Rational inner points for the expanded boxes, compared with both numerical meshes and "
           "with permitted target rectangles. No common assignment across different product lengths assumed.")


if __name__ == "__main__":
    run(options(__doc__).write)
