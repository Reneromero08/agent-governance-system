"""Issue once or replay two linked evidence records for the two readings of 67.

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

from bridge import HERE, FILES, bridge, inputs
from band206 import check, require
from digitbase import pins
from pairbox206 import classify, intervals
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence, find_lean_binary
from formalgen.paired import verify_pair
from theory194 import proof as prove

NAMES = ("cut", "center")
SRC = ("Shared.lean", "theory194.py", "verify188.py", "band206.py", "pairbox206.py",
       "forecast206.py", "TRANSFER206.md", "t206_search.json", "t206_predictions.json",
       "../shared206/bridge.py", "../shared206/certify.py", *("../shared206/"+p.name for p in FILES))


def local_sources():
    # digitbase.pins resolves paths from one_digit. The evidence lives beside this driver.
    return {relpath(HERE.parent/"one_digit"/p, HERE): v for p, v in pins(*SRC).items()}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean version")
    names = ("one", "supportBound", "cut", "interval", "tight", "pass", "miss", "midpoint", "cancellation")
    return dict(version=version, laws=prove("Shared", names))


def replay():
    details = check("predictions.json")["details"]
    for d in details:
        if d["estimates"] is not None:
            v = d["estimates"]["second"]
            require(intervals(v) == v["intervals"], "Interval solver drift")
    return len(details), list(inputs())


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

    n, observed = data
    decisions = []
    records = check("predictions.json")["details"]
    for (i, src), r in zip(observed, connection["rows"], strict=True):
        require(i == r["packet"] and src == {k: Q(v) for k, v in r["inputs"].items()}, "Input drift")
        c, w = (Q(r["output"][name]) for name in ("center", "radius"))
        v = records[i]["estimates"]["second"]["intervals"]["primary"]
        lo, hi = (Q(v[k]["error"]) for k in ("lower", "upper"))
        decision = classify(src["obsA"]-c-w, src["obsA"]-c+w)
        require(w >= 0 and (src["obsA"]-c-w, src["obsA"]-c+w) == (lo, hi)
                and decision == v["decision"] and Q(v["midpoint"]) == c, "Chain output drift")
        decisions.append(decision)

    # These are post-forecast replay targets. No reference values enter this driver.
    one = issue(0, dict(admitted=n, endpoints=2*len(observed)), dict(admitted=33, endpoints=66),
                direct=direct, sources=local_sources(),
                scope="Two attained cuts per packet under an assumed 51-coordinate shared error model.")
    m = dict(accept=decisions.count("pass"), reject=decisions.count("miss"), undecided=decisions.count("open"))
    two = issue(1, m, dict(accept=7, reject=3, undecided=23),
                one["receipt"]["receipt_hash"], connection=connection,
                scope="Forecast decision replay. These are counts of predictions with no numerical truth inputs.")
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
    print("Strict audit passed with 33 equation witnesses and two linked receipts.")


if __name__ == "__main__":
    main()
