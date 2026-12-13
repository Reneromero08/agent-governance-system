"""Issue once or replay two linked evidence records for the two-prime design.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from fractions import Fraction as Q
import json
from os.path import relpath
import subprocess

from bridge import HERE, FILES, bridge, inputs, SCALE, METHODS
from band204 import check, require
from digitbase import pins
from shape204 import CHOICES
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence, find_lean_binary
from formalgen.paired import verify_pair
from theory194 import proof as prove

NAMES = ("gram", "inverse")
SRC = ("Profile.lean", "theory194.py", "verify188.py", "band204.py",
       "shape204.py", "forecast204.py", "TRANSFER204.md", "t204_plans.json",
       "t204_predictions.json", "../profile204/bridge.py", "../profile204/certify.py",
       *("../profile204/"+p.name for p in FILES))


def local_sources():
    # digitbase.pins resolves paths from one_digit. The evidence lives beside this driver.
    return {relpath(HERE.parent/"one_digit"/p, HERE): v for p, v in pins(*SRC).items()}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean version")
    names = ("gram", "inverse", "variance", "optimal", "singular", "penalty", "comparison", "bound")
    return dict(version=version, laws=prove("Profile", names))


def replay():
    plans = check("plans.json")
    count = 0
    for plan in plans["rows"]:
        scores = {}
        for pair, raw in zip(CHOICES, plan["table"], strict=True):
            a, c, b = map(Q, raw[:3])
            require(min(a, b, a*b-c*c) > 0, "Degenerate Gram")
            scores[pair] = (1/min(a-c*c/b, b-c*c/a), 1/(a*b))
            count += 1
        for j, k in enumerate(METHODS):
            best = min(scores, key=lambda p: (scores[p][j], p))
            require(list(best) == plan["selected"][k], "Wrong design")
    return count, list(inputs())


def grade(rows):
    fits = check("predictions.json")["details"]
    ratios, discrepancies = [], []
    for lo, hi in zip(rows[::2], rows[1::2], strict=True):
        require(lo["packet"] == hi["packet"] and (lo["rule"], hi["rule"]) == METHODS, "Pair order")
        unit_risks = []
        for row in (lo, hi):
            fit = fits[row["packet"]]["eight"][row["rule"]]
            require(fit["pair"] == row["offsets"], "Replayed site differs from forecast")
            v = [Q(row["output"][k])/SCALE for k in ("var59", "var61")]
            unit_risks.append(max(v))
            discrepancies.extend(abs(float(t)/(z*z)-1) for t, z in zip(v, fit["scale"][-2:], strict=True))
        ratios.append(unit_risks[1]/unit_risks[0])
    return dict(improved=sum(z > 1 for z in ratios), minimum_ratio=float(min(ratios)),
                maximum_ratio=float(max(ratios)), maximum_relative_drift=max(discrepancies))


def seal(data, mechanisms, direct, connection):
    def issue(i, metrics, targets, parent=None, **payload):
        require(metrics.keys() == targets.keys(), "Missing numerical test")
        specs = tuple(NumericalTestSpec(k, "Replay of "+k, lambda key=k: metrics[key], v, rel_tol=0)
                      for k, v in targets.items())
        result = certify_mechanism_with_evidence(
            FILES[i], dict(metrics=metrics, **payload), numerical_tests=specs, upstream_receipt_hash=parent)
        cert = result["formalgen_certification"]
        require(cert["record_sha256"] == mechanisms[i].sha256()
                and len(cert["numerical_results"]) == len(specs)
                and all(v["passed"] and v["actual"] == v["predicted"] and v["rel_tol"] == 0
                        for v in cert["numerical_results"]), "Evidence test failure")
        return result

    rows = connection["rows"]
    count, data = data
    for (i, rule, pair, src), r in zip(data, rows, strict=True):
        require((i, rule, pair) == (r["packet"], r["rule"], r["offsets"]) and
                src == {k: Q(v) for k, v in r["inputs"].items()}, "Input mismatch")
    counts = dict(cases=len(rows), positive_designs=count)
    one = issue(0, counts, dict(cases=60, positive_designs=7590), direct=direct, sources=local_sources(),
                scope="Replay counts and general rational laws. The numerical QR and SVD remain external.")
    stats = grade(rows)
    metrics = dict(improved=stats["improved"], scale_agreement=int(stats["maximum_relative_drift"] < 1e-7))
    two = issue(1, metrics, dict(improved=30, scale_agreement=1),
                one["receipt"]["receipt_hash"], connection=connection, outcomes=stats,
                scope="Post-run consistency of the nominal variances. No test of actual forecast quality.")
    return one, two


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--create", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frozen = pins(*SRC)

    def checked_seal(*v):
        records = seal(*v)
        require(frozen == pins(*SRC), "Source drift")
        return records

    audit = verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge, replay=replay,
                        seal=checked_seal, encode=encode, create=args.create)
    require(audit["evidence_custody"]["resolved_upstream"] == 1, "Receipt link")
    print("Strict audit passed with 60 equation witnesses and two linked receipts.")


if __name__ == "__main__":
    main()
