"""Compare every forecast with rigorous finite-product exclusions and explicit passing assignments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh enclose212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band212 import check, committed, finish, options, pins, require
from choose212 import K, LENGTHS, SITES
from gas196 import errors
from gas_gap208 import CUTS, NAMES, PRIMES, align, bounds, readings
from game210 import read_lower
from measure212 import FROZEN
from score198 import numbers
from support210 import projected
from witness210 import PAD, SCALE, attempts, serialize

SOURCES = ("enclose212.py", "choose212.py", "choose210.py", "support210.py", "witness210.py",
           "game210.py", "menu210.py", "measure212.py", "gas_gap208.py", "gas_boxes208.py", "gas196.py",
           "score198.py", "choices.json", "gas_gap.json", "judge.json", "feedback.json",
           *(n+".json" for n in NAMES))


def records():
    data = {k: check(k+".json") for k in NAMES}
    packets = data["eleven"]["packets"]
    forms = align(data["catalogue"]["forms"], packets, 11)
    grids = {name: {v["index"]: v for v in data[name][kind]} for name, kind in
             (("base","rows"), ("high","rows"), ("next","rows"), ("direct","forms"))}
    missing = data["results"]["legacy"]["checks"]["faults"]
    faults = set(data["checked"]["faults"]+check("judge.json")["faults"]+check("feedback.json")["faults"])
    faults.update(v[0] for v in missing)
    require(data["results"]["tests"]["catalogue"] and len(forms) == len(packets), "Panel mismatch")
    choices = check("choices.json")
    gap = check("gas_gap.json")
    require(choices["sites"] == gap["sites"][1:] and choices["lengths"] == list(LENGTHS)
            and gap["scale"] == SCALE and gap["primes"] == list(PRIMES), "Site or prime drift")
    for i, (f, p, ext, four, fifth, g, pred) in enumerate(zip(forms, packets, data["extension"]["rows"],
            data["four"]["rows"], data["fifth"]["rows"], gap["rows"], choices["rows"], strict=True)):
        idx = f["index"]
        require(g["index"] == idx, "Forecast order")
        raw = grids["direct"][idx]["ratios"]
        info = dict(packet=i, index=idx, reference_ok=idx not in faults, available=pred is not None)
        if pred is None:
            yield info, None
            continue
        tables = [grids[k][idx] for k in ("base", "high", "next")]
        boxes, center, old, more = readings(f, ext, four, fifth, *tables, p)
        for k, product in pred["products"].items():
            require([max(errors(product,numbers(r))) for r in raw] == g["budgets"][k]["estimated"]["by_mesh"],
                    "Different point product used to select and score")
        yield info, (read_lower(g, LENGTHS), raw, boxes["expanded"], center, old, more)


def assess(lower, trials, j, pad):
    # For an exclusion use a uniform lower bound. For a fit a single
    # strictly interior assignment suffices. The two roles must not swap.
    candidates = [(v["direct"][j], tag, "direct") for tag, v in trials.items()]
    if pad:
        candidates.extend((v["padded"][j], tag, "padded") for tag, v in trials.items())
    high, tag, which = min(candidates)
    require(lower <= high, "Lower bound contradicts a passing assignment")
    return dict(lower=str(lower), upper=str(high), anchor=tag, target=which,
                status="out" if lower >= 1 else "fits" if high < 1 else "open")


def tighten(info, j, cells, target, trials):
    if info["status"] != "open":
        return
    tag = info["anchor"]
    z = trials[tag]
    # Clamp only the direction anchor to the interior. The enclosure
    # covers every permitted target, including its endpoints.
    r = [max(a+1, min(x, b-1)) for x,(a,b) in zip(z["targets"][j], target, strict=True)]
    new, proof = projected(cells, j, target, z["weights"], r)
    require(new <= Q(info["upper"]), "Impossible projected bound")
    info.update(projection=dict(anchor=tag, reading=r, certificate=proof))
    if new > Q(info["lower"]):
        info["lower"] = str(new)
    if new >= 1:
        info["status"] = "out"


def compare_case(case):
    table, refs, cells, center, old, more = case
    values, points = [[] for _ in SITES], []
    for k, n in enumerate(CUTS):
        size = cells[:n]
        forecast = (old if n <= 25 else more)[:n]
        trials = attempts(cells, center, forecast, refs, [r[k] for r in table])
        points.append({tag:serialize(v) for tag,v in trials.items()})
        for j in SITES:
            low = table[j][k]
            components = list(zip(*(r[j] for r in refs), strict=True))
            padded = assess(low,trials,j,True)
            tighten(padded,j,size,tuple(bounds(q,PAD) for q in components),trials)
            raw = assess(Q(padded["lower"]),trials,j,False)
            # A tiny outward pad allows a direction anchor even for a
            # zero imaginary component. Raw upper tests use both meshes exactly.
            tighten(raw,j,size,tuple(bounds(q,Q(1,10**24)) for q in components),trials)
            require(Q(raw["lower"]) >= Q(padded["lower"]) and
                    Q(raw["upper"]) >= Q(padded["upper"]), "Lost rectangle nesting")
            values[j].append(dict(rectangle=str(low), padded=padded, raw=raw))
    return dict(cells=values, attempts=points)


def run(write):
    committed(*FROZEN, "waves", "matches", "fourths")
    src = pins(*SOURCES)
    rows = [dict(meta, **(compare_case(case) if case else {})) for meta,case in records()]
    missing = [v["index"] for v in rows if not v["available"]]
    rejected = [v["index"] for v in rows if not v["reference_ok"]]
    print("Missing", missing, "reference failures", rejected)
    for tag in ("padded","raw"):
        cells = [c[tag] for r in rows for line in r.get("cells",[]) for c in line]
        print(tag, len(cells), "cells", sum("projection" in c for c in cells), "projected",
              {s:sum(c["status"] == s for c in cells) for s in ("out","fits","open")})
    finish("enclosures.json", src, write, rows=rows, missing=missing, rejected=rejected, scale=SCALE,
           scope="Exact integer comparisons conditional on specified weight and target boxes. "
           "Open cells fail to certify. Direct witnesses use one weight vector on both integration meshes.")


if __name__ == "__main__":
    run(options(__doc__).write)
