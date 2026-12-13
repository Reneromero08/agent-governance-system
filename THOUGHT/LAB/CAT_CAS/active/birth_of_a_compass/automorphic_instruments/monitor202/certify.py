"""Issue once or replay two linked evidence records for the blind monitor.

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
from band202 import check, require
from digitbase import pins
from exact202 import run as verify_projection
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence, find_lean_binary
from formalgen.paired import verify_pair
from geometry202 import run as verify_geometry
from theory194 import proof as prove

NAMES = ("errors", "losses")
SRC = ("Monitor.lean", "theory194.py", "verify188.py", "score198.py", "band202.py",
       "monitor202.py", "forecast202.py", "exact202.py", "geometry202.py", "TRANSFER202.md",
       "t202_catalogue.json", "t202_eleven.json", "t202_predictions.json", "t202_exact.json",
       "t202_geometry.json", "../monitor202/bridge.py", "../monitor202/certify.py",
       *("../monitor202/"+p.name for p in FILES))


def local_sources():
    # digitbase.pins resolves paths from one_digit. The evidence lives beside this driver.
    return {relpath(HERE.parent/"one_digit"/p, HERE): v for p, v in pins(*SRC).items()}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean version")
    names = ("cancel", "scale", "projection", "threshold", "errors", "squares")
    return dict(version=version, laws=prove("Monitor", names))


def replay():
    verify_projection(False)
    verify_geometry(False)
    return list(inputs())


def grade(side, rows):
    def triple(r):
        return tuple(Q(r["output"][name]) for name in ("basems", "minusms", "plusms"))

    sample = [r for r in rows if r["grid"] == side]
    refs = check("geometry.json")["results"][side]
    losses = [triple(r) for r in sample]
    a, b, c = [sum(v) for v in zip(*losses, strict=True)]
    wins = sorted(r["index"] for r in sample if Q(r["output"]["minusms"]) < Q(r["output"]["basems"]))
    rev = sorted(r["index"] for r in sample if Q(r["output"]["plusms"]) < Q(r["output"]["basems"]))
    require(wins == sorted(refs["monitor_wins"]) and rev == sorted(refs["reverse_wins"]),
            "Float rounding changed ordering")
    leave = [1-(b-y)/(a-x) for x, y, _ in losses]
    return dict(quarter=4*b <= 3*a, reverse_worse=c > a, n=len(sample), wins=wins, reverse_wins=rev,
                gain=str(1-b/a), reverse_factor=str(c/a), minimum_leave_one_out=float(min(leave)),
                maximum_leave_one_out=float(max(leave)))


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
    for (i, idx, side, src), r in zip(data, rows, strict=True):
        require((i, idx, side) == (r["packet"], r["index"], r["grid"]) and
                src == {k: Q(v) for k, v in r["inputs"].items()}, "Input mismatch")
    counts = dict(cases=len(rows), projections=len(check("exact.json")["rows"]))
    one = issue(0, counts, dict(cases=62, projections=31), direct=direct, sources=local_sources(),
                scope="Post-run count checks and general rational laws. Numerical SVD is outside Lean.")
    stats = {k: grade(k, rows) for k in ("second", "first")}
    metrics = dict(quarter=sum(t["quarter"] for t in stats.values()),
                   reverse_worse=sum(t["reverse_worse"] for t in stats.values()),
                   improved=len(stats["second"]["wins"]), opposite=len(stats["second"]["reverse_wins"]))
    two = issue(1, metrics, dict(quarter=2, reverse_worse=2, improved=22, opposite=3),
                one["receipt"]["receipt_hash"], connection=connection, outcomes=stats,
                scope="First two checks are frozen. Win counts and leave-one-out ranges are descriptive.")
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
    print("Strict audit passed with 62 equation witnesses and two linked receipts.")


if __name__ == "__main__":
    main()
