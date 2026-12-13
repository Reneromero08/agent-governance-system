"""Grade a point separately from the claimed radius and the resolution of the reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B judge208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import fsum
from statistics import median

from band208 import require
from grade206 import SIDES3

CUTS = {"tight": Q(1, 1000), "standard": Q(3, 100), "loose": Q(1, 10)}


def assess(estimate, column, refs, radius=None):
    point = Q(estimate)
    e = {s: point-Q(refs[s][column]) for s in SIDES3}
    low, high = min(e.values()), max(e.values())
    worst = max(abs(low), abs(high))
    ok = [name for name, cut in CUTS.items() if worst <= cut]
    result = dict(error={s: float(v) for s, v in e.items()}, maximum=float(worst), within=ok)
    if radius is not None:
        r, gap = Q(radius), high-low
        require(r >= 0, "Inverted radius")
        inside = worst <= r
        state = ("unresolved" if gap*2 > r else "inside" if inside else
                 "outside" if low > r or high < -r else "boundary")
        result.update(radius=float(r), raw=inside, grade=state, gap=float(gap),
                      impossible=gap > 2*r, excess=float(worst-r))
    return result


def scores(facts, extra, refs):
    fits, d = extra["fits"], extra["repair"]
    results = {}
    for k, fit in fits.items():
        for p, err in fit["errors"].items():
            results[k+"_"+p] = assess(fit["values"][p], p, refs, err["radius"]["primary"])
    if extra["feedback"]:
        for k in ("original", "signed", "reverse"):
            results[k+"_71"] = assess(extra["feedback"][k], "71", refs)
    if d["valid"]:
        for j, k, p in ((0, "u", "89"), (1, "v", "97")):
            results["repair_"+p] = assess(d[k], p, refs, d["radii"][j])
        results["raw_97"] = assess(d["raw97"], "97", refs)
        results["reverse_89"] = assess(d["reverse89"], "89", refs)
    y = facts["second"]["A"]["raw"][8]
    results["old_67"] = assess(y, "67", refs)
    return results


def summary(rows, name):
    values = {v["index"]: v["scores"][name] for v in rows if name in v["scores"]}
    missing = sorted(v["index"] for v in rows if v["index"] not in values)
    tests = {test: sorted(i for i, v in values.items() if test not in v["within"]) for test in CUTS}
    def mean(s):
        return fsum(v["error"][s]**2 for v in values.values())/len(values) if values else None
    result = dict(n=len(values), missing=missing, maxima=max((v["maximum"] for v in values.values()), default=None),
                  failed=tests, passed={k: len(values)-len(t) for k, t in tests.items()},
                  mse={s: mean(s) for s in SIDES3})
    if values and "radius" in next(iter(values.values())):
        result.update(raw_outside=sorted(i for i, v in values.items() if not v["raw"]),
                      impossible=sorted(i for i, v in values.items() if v["impossible"]),
                      classes={g: sorted(i for i, v in values.items() if v["grade"] == g)
                               for g in ("inside", "outside", "boundary", "unresolved")},
                      radii=[fn(v["radius"] for v in values.values()) for fn in (min, median, max)])
    return result


def compare(rows, a, b):
    group = [v for v in rows if a in v["scores"] and b in v["scores"]]
    def loss(name, k):
        return fsum(v["scores"][name]["error"][k]**2 for v in group)
    ratios = {k: loss(a, k)/loss(b, k) if loss(b, k) else None for k in SIDES3}
    return dict(n=len(group), ratio=ratios, wins={k: sum(abs(v["scores"][a]["error"][k]) <
                abs(v["scores"][b]["error"][k]) for v in group) for k in SIDES3})


def trust(rows, name):
    panel = [v for v in rows if v["trust"]]
    groups = {k: sorted(v["index"] for v in panel if v["trust"][name] == k)
              for k in ("pass", "miss", "open", "inconsistent")}
    good, bad = [], []
    for v in panel:
        decision = v["trust"][name]
        if decision in ("pass", "miss"):
            (good if v["actual"] == [decision] else bad).append(v["index"])
    return dict(groups=groups, decisions=len(good)+len(bad), wrong=sorted(bad),
                available=len(panel), extra=sum(v["trust"]["consulted"] for v in panel)
                if name == "sequential" else 0 if name == "before" else len(panel))
