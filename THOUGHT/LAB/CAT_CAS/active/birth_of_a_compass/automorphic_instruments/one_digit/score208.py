"""Audit all matches, fourth zeros, restored gas ratios and corrected weights together.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from statistics import median
from unittest.mock import patch

from band208 import LOW, CEILING, RULES, check, finish, options, pins, require
from gas196 import errors
from direct208 import JOURNAL, entry
from predict208 import extended
from score198 import numbers
import score206 as prior

SRC = ("score208.py", "direct208.py", "t208_integrals.jsonl", "reference208.py", "judge208.py", "gauge208.py", "grade208.py", "reader208.py",
       "predict208.py", "missing208.py", "grid208.py", "judge.json", "extension.json", *prior.SRC)


def products(rows, judged):
    packets = check("eleven.json")["packets"]
    predictions = check("predictions.json")
    extra = check("extension.json")
    direct = check("direct.json")
    require(predictions["points"] == extra["points"] == direct["points"], "Inconsistent sites")
    refs = {r["index"]: r["ratios"] for r in direct["forms"]}
    forms = {v["index"]: v for v in check("catalogue.json")["forms"]}
    records = {v["index"]: v for v in direct["forms"]}
    lines = JOURNAL.read_bytes().splitlines(keepends=True)
    run = json.loads(lines[0])["run"]
    require(len(lines) == len(records) and set(lines) == {
        entry(run, forms[i], result) for i, result in records.items()}, "Journal disagrees with direct integrations")
    results = []
    for case, p, det, ext, j in zip(rows, packets, predictions["details"], extra["rows"],
                                     judged["rows"], strict=True):
        i = case["index"]
        require(i == j["index"] and len(refs[i]) == 2, "Lost mesh or packet")
        row = dict(index=i, eleven=case["control"], wave=case["gas"], extended=None)
        if ext and ext["product"]:
            prod = ext["product"]
            require(prod == extended(p, det["estimates"], ext["fits"], ext["repair"])
                    and prod["weights"][:11] == [v/1e6 for v in p], "Product drift")
            row["errors"] = [errors(prod["ratios"], numbers(t)) for t in refs[i]]
            row["extended"] = [max(r) for r in row["errors"]]
        results.append(row)
    report = {}
    for key in ("eleven", "extended", "wave"):
        data = {r["index"]: max(r[key]) for r in results if r[key] is not None}
        fail = sorted(r["index"] for r in results if data.get(r["index"], 1) >= 1e-5)
        report[key] = dict(available=len(data), maximum=max(data.values(), default=None),
                           median=median(data.values()) if data else None, failed=fail,
                           passed=len(rows)-len(fail))
    for a, b in (("extended", "eleven"), ("wave", "extended")):
        common = [r for r in results if r[a] and r[b]]
        wins = [[r["index"] for r in common if r[a][k] < r[b][k]] for k in range(2)]
        both = sorted(set(wins[0]) & set(wins[1]))
        report[a+"_wins"] = dict(common=len(common), both=both, counts=list(map(len, wins)),
                                 worst=sum(max(r[a]) < max(r[b]) for r in common))
    return dict(rows=results, summary=report)


def cumulative(legacy, geom, judge):
    n = legacy["n"]
    bad = set(legacy["joint"]["wave_gas"]["failed"]) | set(judge["faults"])
    running = {}

    def emit(name, failures):
        bad.update(failures)
        running[name] = dict(passed=n-len(bad), failed=sorted(bad))

    emit("wave_gas", [])
    emit("through61", legacy["joint"]["through61"]["failed"])
    higher = geom["summary"].values()
    for v in higher:
        t = v["at67"]["corrected"]
        bad.update(t["missing"]+t["over_thousandth"])
    emit("corrected67", [])
    for name in ("3_67", "3_71", "3_73", "6_67", "6_71", "6_73", "6_79", "8_83", "repair_89", "repair_97"):
        for cut in (("loose", "standard", "tight") if name == "repair_97" else ("tight",)):
            emit(name+"_"+cut, (v["index"] for v in judge["rows"]
                                if cut not in v["scores"].get(name, {}).get("within", [])))
    return running


def capture(name, src, write, **legacy):
    require(name == "results.json", "Unexpected legacy record")
    geom = check("geometry.json")
    judged = check("judge.json")
    n = legacy["n"]
    require(len(judged["rows"]) == n, "Coverage")
    joint = cumulative(legacy, geom, judged)
    amounts = products(legacy["arms"]["fixed"]["rows"], judged)
    g = amounts["summary"]
    tests = dict(judged["tests"])
    tests.update(catalogue=legacy["tests"]["catalogue"],
                 reference=not (legacy["checks"]["faults"] or judged["faults"]),
                 wave_gas=joint["wave_gas"]["passed"] == g["wave"]["passed"] == n,
                 early=all(not (v["six_failed"] or v["pair_failed"]) for v in geom["earlier"].values()),
                 corrected67=all(v["tests"]["all_corrected"] for v in geom["summary"].values()),
                 initial_coverage=all(v["tests"]["coverage"] for v in geom["summary"].values()),
                 longer_product=5*len(g["extended_wins"]["both"]) >= 4*n,
                 better_wave=10*len(g["wave_wins"]["both"]) >= 9*n)
    print("Registered", tests, "Cumulative", joint, flush=True)
    for k, v in g.items():
        print(k, {a: b for a, b in v.items() if a not in ("failed", "both")})
    finish(name, src, write, n=n, tests=tests, joint=joint, gas=amounts, legacy=legacy,
           scope="Require both meshes for zero and gas tests. Products compared by worst of seven ratios "
           "separately on both meshes. Joint scores include reference faults and abstentions. Legacy "
           "criteria outside TRANSFER208 are descriptive. Thresholds at 97 are nested.")


def run(write):
    with patch.multiple(prior, LOW=LOW, CEILING=CEILING, RULES=RULES, check=check, pins=pins,
                        finish=capture, SRC=SRC):
        prior.run(write)


if __name__ == "__main__":
    run(options(__doc__).write)
