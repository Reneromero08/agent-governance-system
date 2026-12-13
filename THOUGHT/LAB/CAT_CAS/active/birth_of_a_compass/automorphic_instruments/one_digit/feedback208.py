"""Test the fifth residual as a correction and certify its best uniform linear weight.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B feedback208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median

from band208 import check, finish, options, pins, require
from four208 import LATE, prepare
from four_box208 import TARGETS, estimate, fifth, mix, unpack
from gauge208 import assess, compare, summary
from grid_four208 import SRC
from missing208 import norm
from pairbox206 import witness

SOURCES = ("feedback208.py", "FEEDBACK208.md", "gauge208.py", "grade206.py", "base.json",
           *SRC, "checked.json", "check_four208.py")


def support(a, g, w):
    return norm([x-w*y for x, y in zip(a, g, strict=True)])


def optimal(a, g):
    terms = sorted((x/y, abs(y)) for x, y in zip(a, g, strict=True) if y)
    total = norm(g)
    acc, w = Q(0), Q(0)
    for w, weight in terms:
        acc += weight
        if 2*acc >= total:
            break
    r = support(a, g, w)
    cert = witness(a, g, Q(0), w, r, 1)
    # The same witness supplies a lower bound for every multiplier.
    require(r == Q(cert["support"]) <= norm(a), "Uniform bound")
    return w, r, cert


def correct(b, t, c):
    solution, B = estimate([unpack(b["fits"][str(i)], c) for i in LATE])
    require(solution == b["late"], "New solution")
    held = unpack(t["reading"], c)
    require(fifth(held, solution, B) == t["test"], "New innovation")
    if not solution:
        return {}
    m, _, e, _ = held
    g = [v-u for v, u in zip(e, mix(m, B), strict=True)]
    d = Q(t["test"]["residual"])
    out = {}
    for key, a in zip(TARGETS, B, strict=True):
        k = str(key)
        point = Q(solution[k]["point"])
        w, radius, cert = optimal(a, g)
        record = dict(opt=str(point-w*d), radius=str(radius), witness=cert,
                      w=str(w), ratio=float(radius/norm(a)), same=False)
        if g[-3]:
            h = a[-3]/g[-3]
            require(radius <= support(a, g, h), "Better cancellation")
            require(h*d == a[-3]*Q(t["test"]["next107"]["point"])/2, "Coefficient mismatch")
            record.update(cancel=str(point-h*d), cancel_radius=str(support(a, g, h)),
                          reverse=str(point+h*d), same=h == w)
        out[k] = record
    return out


def audit():
    _, cells = prepare()
    rows = []
    # No reference errors enter either rule.
    bank = check("four.json")["rows"]
    extra = check("fifth.json")["rows"]
    answers = [correct(b, t, c) for b, t, c in zip(bank, extra, cells, strict=True)]
    data = check("checked.json")
    high = {t["index"]: t for t in check("high.json")["rows"]}
    fresh = {t["index"]: t for t in check("next.json")["rows"]}
    base = {t["index"]: t for t in check("base.json")["rows"]}
    old = check("extension.json")["rows"]
    for item, prev, answer in zip(data["rows"], old, answers, strict=True):
        i = item["index"]
        scores = {}
        for k, q in answer.items():
            ref = dict(first=dict(high[i]["first"]["primes"], **fresh[i]["projections"]["first"]),
                       second=dict(high[i]["second"]["primes"], **fresh[i]["solve"]["primes"]),
                       project=dict(high[i]["project"], **fresh[i]["projections"]["second"]))
            scores["old_"+k] = item["scores"]["late_"+k]
            scores["opt_"+k] = assess(q["opt"], k, ref, q["radius"])
            if "cancel" in q:
                scores["cancel_"+k] = assess(q["cancel"], k, ref, q["cancel_radius"])
                scores["reverse_"+k] = assess(q["reverse"], k, ref)
        earlier = {p: max(abs(Q(prev["fits"]["3"]["values"][p])-Q(base[i][s]["primes"][p]))
                          for s in ("first", "second")) for p in ("59", "61")}
        rows.append(dict(index=i, scores=scores, answers=answer,
                         earlier={p: str(x) for p, x in earlier.items()}))
    return rows, data["faults"]


def report(rows):
    n = len(rows)
    out = {}
    for k in map(str, TARGETS):
        def metric(tag):
            return summary(rows, tag+"_"+k)
        values = {tag: metric(tag) for tag in ("old", "opt", "cancel", "reverse")}
        ratios = {tag: compare(rows, tag+"_"+k, "old_"+k) for tag in ("opt", "cancel", "reverse")}
        samples = [r["answers"][k] for r in rows if k in r["answers"]]
        better = all(values[tag]["passed"]["standard"] == n and
                     all(v is not None and v < 1 for v in ratios[tag]["ratio"].values())
                     for tag in ("opt", "cancel"))
        worse = all(v is not None and v > 1 for v in ratios["reverse"]["ratio"].values())
        out[k] = dict(metrics=values, comparison=ratios, same=sum(v["same"] for v in samples),
                      median_ratio=median(v["ratio"] for v in samples) if samples else None,
                      both=better, worse=worse)
    earlier = {p: dict(maximum=float(max(Q(t["earlier"][p]) for t in rows)),
                       failed=sorted(t["index"] for t in rows if Q(t["earlier"][p]) > Q(1, 1000)))
               for p in ("59", "61")}
    return out, earlier


def run(write):
    src = pins(*SOURCES)
    rows, faults = audit()
    grouped, earlier = report(rows)
    for k, v in grouped.items():
        print("Target", k, "same", v["same"], "radii", v["median_ratio"])
        for t in ("opt", "cancel", "reverse"):
            u = v["metrics"][t]
            print(t, u["maxima"], u["passed"],
                  v["comparison"][t]["ratio"]["second"], len(u.get("raw_outside", [])))
    print("Retrospective", earlier)
    finish("feedback.json", src, write, rows=rows, groups=grouped, earlier=earlier, faults=faults,
           tests=dict(reference=not faults, improved=grouped["103"]["both"], reversed=grouped["103"]["worse"]),
           scope="Post-panel diagnostic on shared error coordinates. The original forecasts stand.")


if __name__ == "__main__":
    run(options(__doc__).write)
