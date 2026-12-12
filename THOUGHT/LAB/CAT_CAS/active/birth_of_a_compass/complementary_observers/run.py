"""Replay the paired experiment. Only --write replaces the stored report.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json

from world import A, B, HERE, acquire, require, route, tape_check
from atlas import enumerate_all, hist_text, tails
from census import census
from compare import counterexample, describe, evaluate
from learn import predict, words
from tesseract import check as check_tesseract

RESULT = HERE / "results.json"


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    files = ("PROTOCOL.md", "world.py", "learn.py", "run.py", "compare.py", "census.py",
             "../geometry_of_knowability/geometry.py", "../geometry_of_knowability/atlas.py",
             "../geometry_of_knowability/scoring.py", "../geometry_of_knowability/learner.py",
             "../discovery_law/panels.py", "../discovery_law/observer.py",
             "../discovery_law/independent.py", "../../birth_of_a_distinction/world.py",
             "../../../../_lib/formula.py", "Complement.lean", "tesseract.py")
    return {file: digest(HERE / file) for file in files}


def replay(write=False):
    inputs = sources()
    models, labels, training = acquire()
    forecasts = {k: predict(ops, labels, words(ops)) for k, ops in models.items()}
    forecasts["pool"] = {**forecasts["only_A"], **forecasts["only_B"]}
    local_routes = set(map(route, forecasts["pool"]))
    report = {k: describe(v) for k, v in forecasts.items()}
    print("Predictions frozen", {k: v["scope"] for k, v in report.items()}, flush=True)
    discovery = report["team"]["shortest_certain"]
    full = forecasts["team"]
    require(discovery and "A" in discovery and "B" in discovery, "No mixed discovery")
    print("First certain", discovery, route(discovery), flush=True)
    atlas = enumerate_all()
    for key, guesses in forecasts.items():
        require(len(set(map(route, guesses))) == len(guesses), "Noncanonical words")
        require(all(atlas[route(w)].hist == pred for w, pred in guesses.items()), key)
    require(set(map(route, full)) == set(atlas), "Missing generated routes")
    require(full == forecasts["central"] == forecasts["reverse"] == forecasts["recoded"],
            "Code dependence")
    test = tape_check(full, discovery, labels, full[discovery])
    counts = census(atlas)
    print("Pair census", counts, flush=True)
    scores = evaluate(models, labels, forecasts, atlas, local_routes, discovery)
    print("Tests", scores["sizes"], "correct", scores["scores"]["team"]["matches"], flush=True)
    print("Menus", {k: round(100*float(Fraction(v)), 5) for k, v in
                    scores["scores"]["team"]["menus"].items() if k != "by_threshold"},
          "shuffled", round(100*float(Fraction(scores["shuffle_mean"]["coverage"])), 5), flush=True)
    print("Shuffled matches", scores["shuffle_mean"]["matches"], flush=True)
    print("Valid recouplings", len(scores["recouplings"]),
          "changing discovery", sum(r["hist"] != hist_text(full[discovery])
                                     for r in scores["recouplings"]), flush=True)
    data = dict(sha256=inputs, training=training, test_tape=test, forecasts=report,
                buttons=dict(A=A, B=B), discovery=dict(word=discovery, route=route(discovery),
                hist=hist_text(full[discovery])), census=counts, evaluation=scores,
                counterexample=counterexample(discovery), tesseract=check_tesseract(atlas),
                canonical=[dict(word=w, route=route(w), tails=list(map(str, tails(h))))
                           for w, h in full.items()])
    require(inputs == sources(), "Sources changed")
    blob = encode(data)
    if write:
        RESULT.write_bytes(blob)
    require(RESULT.read_bytes() == blob, "Report failed exact reproduction")
    print("Reproduced", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    replay(parser.parse_args().write)
