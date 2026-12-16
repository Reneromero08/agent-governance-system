"""Test frozen three-site measurements against numerical series and full waves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from array import array
from fractions import Fraction as F
from itertools import product
from flint import arb, acb, arb_mat, ctx
from arcs271 import SPATIAL, enclosure, basis, angle, times, ball
from grade254 import load
from sample242 import seeds
from peel227 import need, mode, save, encoded

U = 10**12
P = 12*U//1000
BOTH = ("10", "13", "both")


def classify(d, desired, error):
    # One shared reference error u. Robust iff every possible signed
    # difference is positive. Call it forced wrong only if even weak
    # nonnegative margins on both signs are impossible at every u.
    lower, upper, margin = -error, error, None
    for (lo, hi), sign in zip(d, desired, strict=True):
        need(lo <= hi and sign in (-1, 1), "Signed interval")
        if sign > 0:
            lower = max(lower, -hi-error)
            r = lo
        else:
            upper = min(upper, -lo+error)
            r = -hi
        margin = r if margin is None else min(r, margin)
    return ("correct" if margin > 2*error else
            "wrong" if lower > upper else "open")


def summarize(rows, orientation):
    data = []
    for record in rows:
        truth = record["coefficients"]
        need(all(a*b > 0 for a, b in truth), "Unresolved true sign")
        wanted = [s if a > 0 else -s for s, (a, _) in zip(orientation, truth, strict=True)]
        data.append((record["id"], record["d"], wanted))

    def count(error):
        out = {}
        for key, sl in zip(BOTH, (slice(0, 1), slice(1, 2), slice(None)), strict=True):
            hits = {s: [] for s in ("correct", "wrong", "open")}
            for i, d, wanted in data:
                hits[classify(d[sl], wanted[sl], error)].append(i)
            out[key] = {s: len(v) for s, v in hits.items()}
            if key == "both":
                out["wrong_ids"], out["open_ids"] = hits["wrong"], hits["open"]
        return out
    return {"nominal": count(0), "paid": count(P)}


def tape(logs, d, orientation):
    # Signed 64-bit differences on measured log words. Quantization here
    # is a separate round-trip check, never used to bound the true logs.
    checks = 0
    for gain in (-7*U, 11*U):
        for err in product((-P, P), repeat=3):
            words = array("q", [x+gain+v for x, v in zip(logs, err, strict=True)])
            original = words.tobytes()
            for j in (1, 2):
                words[j] -= words[0]
            answers = [-s*words[j] for j, s in enumerate(orientation, 1)]
            for j in (2, 1):
                words[j] += words[0]
            need(original == words.tobytes(), "Tape restoration")
            for j, (lo, hi) in enumerate(d):
                z = answers[j]*orientation[j] - err[0]+err[j+1]
                need(lo-2 <= z <= hi+2, "Tape extraction")
            checks += 1
    return checks


def panel():
    first, rest = load("first272.json"), load("trials271.json")
    need(first["radius"] == rest["radius"] == 23, "Spatial cut")
    rows, coefficients, fits_class = [], [], []
    for i, (r, seed) in enumerate(zip(first["rows"] + rest["rows"], seeds(), strict=True)):
        need(i == r["id"] and seed == r["seed"], "Seed binding")
        values = [F(c) for c in r["coefficients"]]
        need(values[0] == 1 and len(values) == len(SPATIAL), "Normalization")
        c = [ball(x) for x in values]
        inside = all(5*x*x <= a*a+b*b for (a, b), x in zip(SPATIAL, values, strict=True))
        if inside:
            fits_class.append(i)
        rows.append(dict(id=i, coefficients=[enclosure(x, U) for x in c[1:3]]))
        coefficients.append(c)
    need(len(rows) == 76, "Missing levels")
    return rows, arb_mat(coefficients), fits_class


def measure(rows, matrix, k, sigma, turns, trace=False):
    z = times()
    locations = (z[0], turns[0]*z[2], turns[1]*z[3])
    terms = [basis(SPATIAL, k, sigma, t) for t in locations]
    weights = arb_mat([w for v in terms for w in ([x.real for x in v], [x.imag for x in v])])
    readings = matrix*weights.transpose()
    orientation = [1 if w.real > 0 else -1 for w in terms[0][1:3]]
    out, checks = [], 0
    for i, r in enumerate(rows):
        logs = [abs(acb(readings[i, j], readings[i, j+1])).log() for j in (0, 2, 4)]
        need(all(x.is_finite() for x in logs), "Nonfinite magnitude")
        d = [enclosure(logs[0]-v, U) for v in logs[1:]]
        if trace:
            checks += tape([enclosure(x, U)[0] for x in logs], d, orientation)
        out.append(dict(**r, d=d))
    return out, orientation, checks


def run():
    ctx.prec, ctx.threads = 192, 1
    spec = load("design272.json")["winner"]
    k, sigma = spec["order"], spec["sigma"]
    pair = tuple(x["n"] for x in spec["sites"])
    control = load("returns271.json")
    old = tuple(x["n"] for x in control["choices"])
    rows, matrix, inside = panel()
    design = {
        "primary": (k, sigma, pair), "prior": (8, 7, old),
        "first": (k, sigma, (1, 1)), "old_settings": (8, 7, pair),
        "old_order": (8, sigma, pair), "old_sigma": (k, 7, pair),
        "old_times": (k, sigma, old)}
    arms = {}
    for label, (angular, real, turns) in design.items():
        data, orient, trials = measure(rows, matrix, angular, real, turns, label == "primary")
        if label == "primary":
            frozen, direction, restores = data, orient, trials
            need(direction == [s["sign"] for s in spec["sites"]], "Decoder drift")
        if label == "prior":
            for v, ref in zip(data[4:], control["rows"], strict=True):
                need(v["id"] == ref["id"] and all(lo*10 <= a <= b <= hi*10
                     for (lo, hi), (a, b) in zip(v["d"], ref["d"], strict=True)), "Control drift")
        full, held = summarize(data, orient), summarize(data[4:], orient)
        arms[label] = dict(order=angular, sigma=real, turns=list(turns), signs=orient,
                           all=full, transfer=held)
        print(label, full["nominal"]["both"], full["paid"]["both"],
              held["nominal"]["both"], held["paid"]["both"], flush=True)

    audit = load("audit272.json")
    need(audit["unit"] == U, "Arithmetic ticks")
    eligible = [r["id"] for r in rows if r["id"] in inside and all(
        min(abs(a), abs(b)) > bound["sufficient"][1]
        for (a, b), bound in zip(r["coefficients"], audit["sites"], strict=True))]
    paid = arms["primary"]["all"]["paid"]
    need(set(eligible).isdisjoint(paid["open_ids"] + paid["wrong_ids"]), "Certificate failed")
    windows = load("windows272.json")
    need(windows["unit"] == U, "Window scale")
    infinite = summarize(windows["rows"], direction)
    print("Full waves", infinite, "in design class", len(inside), "eligible", len(eligible))
    return dict(unit=U, error=P, arms=arms, windows=infinite, rows=frozen,
                finite_in_class=inside, conditional=eligible, tape_checks=restores)


if __name__ == "__main__":
    save("score272.json", encoded(run()), mode())
