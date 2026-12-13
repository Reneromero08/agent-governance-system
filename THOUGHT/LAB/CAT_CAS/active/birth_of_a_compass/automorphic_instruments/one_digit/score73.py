"""Grade the registered extra reflection pairs, their forecasts and their error bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json
from statistics import median
from unittest.mock import patch

from band206 import check, finish, options, pins, require
import grade206 as old
from grid73 import SOLVES, PROJECT, SOURCES
from pairbox206 import CUT, FLOORS
from predict73 import NAMES, SCHEDULE, choose
from score198 import align

SRC = ("score73.py", *SOURCES, *old.SOURCES, "lower.json", "geometry.json")
LABELS = [str(len(s))+"-"+str(n) for s in SCHEDULE for n in (11, 12) if len(s) >= 3 or n == 11]


def measure(fit, ref):
    out = {}
    for p, model in fit["errors"].items():
        # Treat all reference floats as the exact saved values for comparison.
        err = {k: Q(fit["values"][p])-Q(row[p]) for k, row in ref.items()}
        largest = max(abs(x) for x in err.values())
        smallest = min(abs(x) for x in err.values())
        radius = {k: Q(v) for k, v in model["radius"].items()}
        for k, f in FLOORS.items():
            require(radius[k] == Q(model["rounding"])+Q(model["tail"])+f*Q(model["floor"]),
                    "Radius components")
        out[p] = dict(signed={k: float(v) for k, v in err.items()}, maximum=float(largest),
                      tenth=largest <= Q(1, 10), tight=largest <= CUT,
                      radius={k: float(r) for k, r in radius.items()},
                      exceeded={k: largest > r for k, r in radius.items()},
                      all_out={k: smallest > r for k, r in radius.items()},
                      overshoot={k: float(largest-r) for k, r in radius.items()})
    return out


def summarize(items):
    ids = [i for i, r in items]
    require(len(set(ids)) == len(ids), "Repeated state")
    def bad(key):
        return sorted(i for i, r in items if not r[key])
    q = {}
    for k in FLOORS:
        q[k] = dict(outside=sorted(i for i, r in items if r["exceeded"][k]),
                    outside_all=sorted(i for i, r in items if r["all_out"][k]),
                    max_excess=max(r["overshoot"][k] for i, r in items),
                    max_radius=max(r["radius"][k] for i, r in items))
    return dict(tenth=len(ids)-len(bad("tenth")), failed=bad("tenth"),
                tight=len(ids)-len(bad("tight")), missed=bad("tight"), checks=q,
                maximum=max(r["maximum"] for i, r in items),
                median=median(r["maximum"] for i, r in items),
                mse={k: sum(r["signed"][k]**2 for i, r in items)/len(items) for k in old.SIDES3})


def run(write):
    src = pins(*SRC)
    bank, grid = check("extension.json"), check("lower.json")
    conv = lambda x: json.loads(json.dumps(x))
    require(grid["solves"] == conv(SOLVES) and grid["projection"] == conv(PROJECT)
            and bank["offsets"] == conv(SCHEDULE), "Settings")
    ordered = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    n = len(ordered)
    geometry = check("geometry.json")
    refs = []
    for group in (check("grids.json"), grid):
        tables = {q["index"]: q for q in group["rows"]}
        require(len(tables) == len(group["rows"]) == n, "References")
        refs.append(tables)
    rows = []
    for form, past, fits, decision in zip(ordered, geometry["rows"], bank["rows"],
                                          bank["decisions"], strict=True):
        idx = form["index"]
        first, second = (r[idx] for r in refs)
        require(idx == past["index"] and old.health(form, first) == past["reference"],
                "Earlier references")
        with patch.multiple(old, SOLVES=SOLVES, PRIMES=tuple(PROJECT), PROJECT=PROJECT):
            audit = old.health(form, second)
        entry = {s: dict(first[s]["primes"], **second[s]["primes"]) for s in old.SIDES}
        entry["project"] = dict(first["project"], **second["project"])
        require(set(fits) == set(LABELS) and choose(fits) == decision, "Missing or shifted fit")
        for k, fit in fits.items():
            count, params = map(int, k.split("-"))
            require(fit["pairs"] == 35+count and set(fit["errors"]) == set(NAMES[8:params]), "Budget")
        results = {k: measure(fits[k], entry) for k in LABELS}
        rows.append(dict(index=idx, audit=audit, estimates=results, decision=decision))
    faults = sorted(set(geometry["faults"]) | {r["index"] for r in rows if r["audit"]["faults"]})
    gaps = {p: max(r["audit"]["gaps"][p] for r in rows) for p in PROJECT}
    summary = {}
    for k in LABELS:
        by_prime = {p: summarize([(r["index"], r["estimates"][k][p]) for r in rows])
                    for p in rows[0]["estimates"][k]}
        summary[k] = by_prime
        print(k, {p: (v["tenth"], v["tight"], v["maximum"], len(v["checks"]["primary"]["outside"]))
                  for p, v in by_prime.items()})
    def better(p, one, two):
        return all(summary[one][p]["mse"][s] < summary[two][p]["mse"][s] for s in old.SIDES3)
    def full(k, labels, test):
        return all(summary[k][p][test] == n for p in labels)
    absent = sorted(t["index"] for t in rows if t["decision"] is None)
    failed = sorted(t["index"] for t in rows if t["decision"] is not None and
                    any(not t["estimates"][str(t["decision"])+"-11"][p]["tight"] for p in ("71", "73")))
    covered = all(not v["checks"]["primary"]["outside"] for row in summary.values() for v in row.values())
    tests = dict(reference=not faults, two=full("2-11", ("71", "73"), "tenth"),
                 three=full("3-11", ("71", "73"), "tight"),
                 improves73=better("73", "3-11", "2-11") and better("73", "2-11", "1-11"),
                 at79=full("3-12", ("79",), "tenth") and full("6-12", ("79",), "tight"),
                 improves79=better("79", "6-12", "3-12"), all=full("6-12", NAMES[8:], "tight"),
                 bounds=covered, decisions=not (absent or failed))
    print("Tests", tests, "faults", faults, "gaps", gaps)
    finish("extended_score.json", src, write, rows=rows, n=n, fits=n*len(LABELS), summary=summary,
           choices=Counter(map(str, bank["decisions"])), abstentions=absent, failed=failed,
           tests=tests, faults=faults, gaps=gaps,
           scope="Three numerical references required for every weight. Reference faults block "
           "interpretation. No claim of independence across previously admitted states.")


if __name__ == "__main__":
    run(options(__doc__).write)
