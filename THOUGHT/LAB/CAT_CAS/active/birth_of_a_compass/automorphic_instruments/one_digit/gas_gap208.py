"""Bound the best possible normalized gas agreement in two families of finite Euler products.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_gap208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median

import numpy as np

from band208 import check, finish, options, pins, require
from gas_boxes208 import SCALE, SITES, compare, enclose, units
from gas196 import POINTS, errors, pairs
from score198 import align, numbers

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
          67, 71, 73, 79, 83, 89, 97, 101, 103, 107)
CUTS = (11, 25, 27, 28)
NAMES = ("catalogue", "eleven", "base", "high", "next", "extension", "four", "fifth",
         "direct", "results", "checked", "predictions")
SOURCES = ("gas_gap208.py", "GAP208.md", "gas_boxes208.py", "gas196.py", "score198.py",
           "score208.py", "check_four208.py", "four208.py", "predict208.py",
           *(k+".json" for k in NAMES))


def bounds(values, pad):
    real = list(map(Q, values))
    return units(min(real)-pad, max(real)+pad)


def references(p, f, base, high, new):
    k = str(p)
    if p <= 47:
        return [f[s][p-1] for s in ("first", "second")]
    if p <= 97:
        grid = base if p <= 79 else high
        terms = [grid[s]["primes"][k] for s in ("first", "second")]
        return terms+([grid["project"][k]] if k in grid["project"] else [])
    return [new["solve"]["primes"][k], *(new["projections"][s][k] for s in ("first", "second"))]


def point(weights):
    q = np.exp(-np.outer(POINTS, np.log(PRIMES[:len(weights)])))
    v = np.prod(1/(1-np.array(weights)*q+q*q), axis=1)
    return pairs(v[1:]/v[0])


def ratios(terms, truth):
    losses = [errors(terms, z) for z in truth]
    return dict(maximum=max(map(max, losses)), by_mesh=list(map(max, losses)))


def readings(f, old, late, held, base, high, new, packet):
    actual = [references(p, f, base, high, new) for p in PRIMES]
    public = [Q(n, 10**6) for n in packet]
    earlier = old["product"]["weights"]
    require(len(earlier) == 25 and tuple(map(float, public)) == tuple(earlier[:11]), "Budget changed")
    # Point control keeps earlier estimates at 59 and 61, including their known miss.
    added = [Q(late["late"][str(p)]["point"]) for p in (89, 97, 101, 103)]
    forecast = [*public, *map(Q, earlier[11:23]), *added, Q(held["test"]["next107"]["point"])]
    wide = [list(v)+[x] for v, x in zip(actual, forecast, strict=True)]
    for i, w in enumerate(earlier):
        wide[i].append(w)
    for p in (59, 61):
        wide[PRIMES.index(p)].append(old["fits"]["3"]["values"][str(p)])
    narrow_boxes = [bounds(v, Q(1, 2000000)) for v in actual]
    wide_boxes = [bounds(v, Q(1, 2000000)) for v in wide]
    for (a, b), (c, d) in zip(narrow_boxes, wide_boxes, strict=True):
        require(c <= a <= b <= d, "Nonnested boxes")
    centers = [float((min(map(Q, v))+max(map(Q, v)))/2) for v in actual]
    return dict(reference=narrow_boxes, expanded=wide_boxes), centers, earlier, list(map(float, forecast))


def audit(data):
    forms = align(data["catalogue"]["forms"], data["eleven"]["packets"], 11)
    ids = {f["index"] for f in forms}
    maps = {k: {f["index"]: f for f in data[k][name]}
            for k, name in (("base", "rows"), ("high", "rows"), ("next", "rows"), ("direct", "forms"))}
    require(all(set(m) == ids for m in maps.values()), "Lost state")
    require(tuple(complex(a/2, b) for a, b in SITES) == tuple(POINTS) and
            data["direct"]["points"] == pairs(POINTS[1:]), "Wrong sites")
    out = []
    for f, packet, old, late, held, wave, prior in zip(
            forms, data["eleven"]["packets"], data["extension"]["rows"], data["four"]["rows"],
            data["fifth"]["rows"], data["predictions"]["rows"]["fixed"], data["results"]["gas"]["rows"],
            strict=True):
        i = f["index"]
        require(i == prior["index"], "Packet mismatch")
        truth = maps["direct"][i]["ratios"]
        require(len(truth) == 2, "Mesh count")
        targets = [tuple(bounds(pair, Q(1, 10**7)) for pair in zip(x, y, strict=True))
                   for x, y in zip(*truth, strict=True)]
        refs = [numbers(r) for r in truth]
        item = dict(index=i, budgets={}, wave=ratios(wave["ratios"], refs))
        out.append(item)
        require(item["wave"]["by_mesh"] == prior["wave"], "Wave baseline")
        if not old or not old["product"] or not late["late"] or not held["test"] or not held["test"]["next107"]:
            continue
        boxes, centers, prefix, more = readings(f, old, late, held, maps["base"][i],
                                               maps["high"][i], maps["next"][i], packet)
        for count in CUTS:
            w = prefix[:count] if count <= 25 else more[:count]
            estimates = ratios(point(w), refs)
            if count in (11, 25):
                require(estimates["by_mesh"] == prior["eleven" if count == 11 else "extended"], "Control drift")
            record = dict(estimated=estimates, center=ratios(point(centers[:count]), refs))
            for name, ranges in boxes.items():
                base, *den = enclose(PRIMES[:count], ranges[:count])
                record[name] = [compare(base, d, r) for d, r in zip(den, targets, strict=True)]
            require(all(b["state"] != "excluded" or a["state"] == "excluded"
                        for a, b in zip(record["reference"], record["expanded"], strict=True)), "Containment")
            item["budgets"][str(PRIMES[count-1])] = record
    return out


def stats(values):
    return dict(available=len(values), passed=sum(a < 1e-5 for a in values),
                maximum=max(values, default=None), median=median(values) if values else None)


def report(rows, p):
    valid = {t["index"]: t["budgets"][p] for t in rows if p in t["budgets"]}
    summary = {k: stats([c[k]["maximum"] for c in valid.values()]) for k in ("estimated", "center")}
    for k in ("reference", "expanded"):
        by_site = [sorted(i for i, v in valid.items() if v[k][j]["state"] == "excluded") for j in range(7)]
        excluded = set().union(*by_site)
        inside = {i for i, v in valid.items() if all(w["state"] == "inside" for w in v[k])}
        summary[k] = dict(count=len(excluded), excluded=sorted(excluded), inside=sorted(inside),
                          open=sorted(set(valid)-excluded-inside), by_site=by_site)
    return summary


def run(write):
    src = pins(*SOURCES)
    data = {k: check(k+".json") for k in NAMES}
    rows = audit(data)
    n = len(rows)
    report_all = {k: report(rows, k) for k in map(str, (31, 97, 103, 107))}
    missing = sorted(r["index"] for r in rows if len(r["budgets"]) != 4)
    wave = stats([r["wave"]["maximum"] for r in rows])
    tests = dict(references=data["results"]["tests"]["reference"] and data["checked"]["tests"]["reference"],
                 complete=not missing, close97=5*report_all["97"]["expanded"]["count"] >= 4*n,
                 close107=2*report_all["107"]["expanded"]["count"] >= n)
    print("Gas exclusions", tests, "missing", missing, "wave", wave)
    for p, t in report_all.items():
        print(p, t["reference"]["count"], t["expanded"]["count"], t["estimated"], t["center"])
    finish("gas_gap.json", src, write, rows=rows, budgets=report_all, tests=tests, missing=missing,
           scale=SCALE, wave=wave, sites=SITES, primes=PRIMES,
           scope="Exact integer rectangle comparisons around numerical inputs and two GP targets. "
           "Enclosures are conditional on the given intervals. No guarantee on the full L-function.")


if __name__ == "__main__":
    run(options(__doc__).write)
