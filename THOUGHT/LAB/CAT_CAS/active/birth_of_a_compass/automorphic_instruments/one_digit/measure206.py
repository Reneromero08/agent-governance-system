"""Evaluate the signed discrepancies and all interval calls against a given numerical reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import fsum
from statistics import median

from band206 import require
from pairbox206 import CUT, FLOORS, classify

AT67 = ("difference", "original", "A", "B", "C", "corrected", "midpoint")
AT71 = ("difference", "C")


def assess(record, err, independent=False):
    if independent:
        lo, hi = map(Q, record["separate"])
        decision = record["independent"]
    else:
        decision = record["decision"]
        if decision == "inconsistent":
            require(abs(Q(record["delta"])) > Q(record["capacity"]), "False inconsistency")
            return dict(decision=decision, covered=False, width=None, false=False)
        lo, hi = (Q(record[k]["error"]) for k in ("lower", "upper"))
    require(decision == classify(lo, hi), "Decision changed")
    bad = (decision == "pass" and abs(err) > CUT) or (decision == "miss" and abs(err) <= CUT)
    return dict(decision=decision, covered=lo <= err <= hi, false=bad,
                width=float(hi-lo) if lo <= hi else None)


def measure(facts, reference):
    early, v = facts["first"], facts["second"]
    c = facts["ten"]["raw"]
    box = v["intervals"]
    u = Q(reference["67"])
    w = Q(reference["71"])
    def err(z, y):
        return None if z is None else float(Q(z)-y)
    a = Q(v["A"]["raw"][8])-u
    errors = dict(difference=err(early["difference"], u), original=err(facts["joint"]["raw"][8], u),
                  A=float(a), B=err(v["B"]["raw"][8], u), C=err(c[8], u),
                  corrected=err(v["corrected"], u), midpoint=err(box["primary"]["midpoint"], u))
    tail = dict(difference=err(v["hidden71"], w), C=err(c[9], w))
    calls = {k: assess(box[k], a) for k in FLOORS}
    calls["independent"] = assess(box["primary"], a, True)
    return dict(at67=errors, at71=tail, calls=calls, actual="pass" if abs(a) <= CUT else "miss")


def stats(pairs):
    clean = [(i, e) for i, e in pairs if e is not None]
    xs = [abs(e) for i, e in clean]
    return dict(passed=sum(v <= .10 for v in xs), tight=sum(v <= .001 for v in xs),
                mse=fsum(v*v for v in xs)/len(xs) if xs else None, maximum=max(xs, default=None),
                missing=[i for i, e in pairs if e is None],
                over_tenth=[i for i, e in clean if abs(e) > .10],
                over_thousandth=[i for i, e in clean if abs(e) > .001])


def comparison(panel, target, left, right, factor=1):
    common = [(v[target][left], v[target][right]) for _, v in panel
              if v[target][left] is not None and v[target][right] is not None]
    return bool(common) and factor*fsum(a*a for a, _ in common) < fsum(b*b for _, b in common)


def calls(panel, k):
    q = [(i, z["calls"][k]) for i, z in panel]
    groups = {key: sorted(i for i, v in q if v["decision"] == key)
              for key in ("pass", "miss", "open", "inconsistent")}
    widths = [v["width"] for _, v in q if v["width"] is not None]
    return dict(groups=groups, decided=len(groups["pass"])+len(groups["miss"]),
                correct_misses=sorted(i for i, v in q if v["decision"] == "miss" and not v["false"]),
                false=sorted(i for i, v in q if v["false"]),
                uncovered=sorted(i for i, v in q if not v["covered"]),
                median=median(widths) if widths else None)


def summarize(rows, side):
    n = len(rows)
    panel = [(q["index"], q["higher"][side]) for q in rows if q["higher"]]
    errors = {k: {arm: stats([(q["index"], q["higher"][side][k][arm] if q["higher"] else None)
                              for q in rows]) for arm in names}
              for k, names in (("at67", AT67), ("at71", AT71))}
    forecasts = {k: calls(panel, k) for k in (*FLOORS, "independent")}
    main, other = forecasts["primary"], forecasts["independent"]
    tests = dict(first=5*errors["at67"]["difference"]["passed"] >= 4*n,
                 beats=comparison(panel, "at67", "difference", "original"),
                 recenter=comparison(panel, "at67", "A", "original", 100),
                 louder=comparison(panel, "at67", "A", "B"),
                 all_corrected=errors["at67"]["corrected"]["tight"] == n,
                 all_midpoint=errors["at67"]["midpoint"]["tight"] == n,
                 all_C=errors["at67"]["C"]["tight"] == n,
                 tail_difference=5*errors["at71"]["difference"]["passed"] >= 4*n,
                 tail_C=5*errors["at71"]["C"]["passed"] >= 4*n,
                 coverage=not main["uncovered"] and len(panel) == n,
                 width=main["median"] is not None and other["median"] is not None and
                 2*main["median"] < other["median"],
                 half=2*main["decided"] >= n, more=main["decided"] > other["decided"],
                 correct=not main["false"], one_miss=bool(main["correct_misses"]))
    return dict(**errors, calls=forecasts, tests=tests)
