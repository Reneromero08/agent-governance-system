"""Issue or verify two linked FormalGen receipts for the 200 to 202 prime forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from fractions import Fraction as Q
import json
import subprocess

from band200 import check, require
from contrast200 import FILES, bridge, panel
from digitbase import HERE, pins
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence, find_lean_binary
from formalgen.paired import verify_pair
from score198 import align
from theory194 import proof as prove
from verify200 import run as verify_blends

NAMES = ("difference", "inversion")
SRC = ("certify200.py", "contrast200.py", "Contrast.lean", "Blend.lean", "verify200.py",
       "verify188.py", "theory194.py", "score198.py", "mixture200.py", "band200.py",
       "t200_choices.json", "t200_predictions.json", "t200_verification.json",
       "t200_eleven.json", "t200_catalogue.json", "t200_geometry.json", "t200_results.json",
       *(p.name for p in FILES))


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Use the Lab's pinned Lean")
    verify_blends(False)
    direct = prove("Contrast", ("difference", "single", "solve", "shift"))
    return dict(version=version, contrast=direct, blend=check("verification.json")["proof"])


def replay():
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    return list(zip(panel(), forms, check("geometry.json")["rows"], strict=True))


def grade(data, rows):
    primary = one = both = tried = single_sign = 0
    for ((i, retry, src, frozen), form, g), row in zip(data, rows, strict=True):
        require(i == row["packet"] == g["packet"] and form["index"] == g["index"]
                and retry == row["retry"] == (g["common"] is None), "Row identity")
        forecasts = row["original"]["output"]
        values = [float(Q(forecasts[k])) for k in ("single41", "joint41", "joint43")]
        require(values == frozen and all(g["guard_extra"][k]["estimate"] == v
                for k, v in zip(("single", "paired41", "paired43"), values, strict=True)),
                "Reconstructed values differ")
        u, v = form["second"][40], form["second"][42]
        success = abs(values[0]-u) <= .05
        one += success
        single_sign += (values[0] >= 0) == (u >= 0)
        primary += success and not retry
        tried += retry
        both += abs(values[1]-u) <= .1 and abs(values[2]-v) <= .1
    return dict(packets=len(rows), retries=tried, primary41=primary, guard41=one,
                signs41=single_sign, guard_joint=both)


def seal(data, mechanisms, direct, connection):
    def issue(i, metrics, targets, parent=None, **payload):
        require(metrics.keys() == targets.keys(), "Missing numerical test")
        specs = tuple(NumericalTestSpec(k, "Exact replay count for "+k,
                      lambda key=k: metrics[key], v, rel_tol=0) for k, v in targets.items())
        result = certify_mechanism_with_evidence(
            FILES[i], dict(metrics=metrics, **payload), numerical_tests=specs, upstream_receipt_hash=parent)
        actual = result["formalgen_certification"]
        require(actual["record_sha256"] == mechanisms[i].sha256()
                and len(actual["numerical_results"]) == len(specs)
                and all(v["passed"] and v["actual"] == v["predicted"] and v["rel_tol"] == 0
                        for v in actual["numerical_results"]), "Registration or count mismatch")
        return result

    rows = connection["rows"]
    metrics = grade(data, rows)
    counts = dict(contrasts=len(rows), original=sum(not r["retry"] for r in rows),
                  changed43=sum(Q(r["abs_change43"]) > Q(1, 10) for r in rows),
                  unchanged41=sum(r["original"]["output"]["single41"] == r["shifted"]["output"]["single41"]
                                  for r in rows))
    one = issue(0, counts, dict(contrasts=31, original=30, changed43=31, unchanged41=31),
                direct=direct, sources=pins(*SRC),
                scope="Proof dependencies and replay counts. The shift is a diagnostic after grading.")
    results = check("results.json")
    two = issue(1, metrics, dict(packets=31, retries=1, primary41=29, guard41=30, signs41=30, guard_joint=1),
                parent=one["receipt"]["receipt_hash"], connection=connection,
                diagnostics=dict(mesh_failures=results["checks"]["faults"], joint=results["joint"]),
                scope="Exact replay of recorded predictions. Neither accuracy nor physical assumptions follow.")
    return one, two


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--create", action="store_true", help="Issue missing receipts once. Never replace.")
    group.add_argument("--check", action="store_true", help="Replay and compare both receipts (default).")
    args = parser.parse_args()
    snapshot = pins(*SRC)

    def checked_seal(*items):
        evidence = seal(*items)
        require(snapshot == pins(*SRC), "Inputs changed during replay")
        return evidence

    audit = verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge, replay=replay,
                        seal=checked_seal, encode=encode, create=args.create)
    require(audit["evidence_custody"]["resolved_upstream"] == 1, "Missing receipt link")
    print("Strict audit passed. Two seals, one link, 62 verified equation witnesses.")


if __name__ == "__main__":
    main()
