"""Issue once or replay two linked evidence records for the paired estimate of 89 and 97.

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
from band208 import check, require
from digitbase import pins
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence, find_lean_binary
from formalgen.paired import verify_pair
from theory194 import proof as prove

NAMES = ("contrast", "solve")
SRC = ("Tail.lean", "theory194.py", "verify188.py", "band208.py", "pairbox206.py",
       "missing208.py", "predict208.py", "TRANSFER208.md", "t208_eleven.json", "t208_predictions.json",
       "t208_extension.json", "../tail208/bridge.py", "../tail208/certify.py",
       *("../tail208/"+p.name for p in FILES))


def local_sources():
    # digitbase.pins resolves paths from one_digit. The evidence lives beside this driver.
    return {relpath(HERE.parent/"one_digit"/p, HERE): v for p, v in pins(*SRC).items()}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean version")
    names = ("unit", "bound", "attained", "reject", "contrast", "cancel", "solve", "singular",
             "inverseError", "coordinateBounds", "feasible", "jointBound", "jointSharp", "thirdContrast")
    return dict(version=version, laws=prove("Tail", names))


def replay():
    return check("extension.json")["rows"], list(inputs())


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

    records, observed = data
    for (i, src), r in zip(observed, connection["rows"], strict=True):
        require(i == r["packet"] and src == {k: Q(v) for k, v in r["inputs"].items()}, "Input drift")
        u, v = (Q(r["output"][k]) for k in ("weight89", "weight97"))
        require(src["readA"] == u+src["gainA"]*v and src["readB"] == u+src["gainB"]*v,
                "Output does not close both equations")
    # Replay counts from the sealed predictions. No withheld truth enters the evidence.
    active = [v["repair"] for v in records if v]
    m = dict(admitted=len(records), shared_rejects=sum(r["reject_shared"] for r in active),
             separate_rejects=sum(r["reject_separate"] for r in active))
    one = issue(0, m, dict(admitted=33, shared_rejects=33, separate_rejects=33),
                direct=direct, sources=local_sources(),
                scope="Rejections of the original 96-term linear model at the registered noise floor.")
    n = dict(separated=len(observed), support_checks=2*len(observed))
    two = issue(1, n, dict(separated=33, support_checks=66),
                one["receipt"]["receipt_hash"], connection=connection,
                scope="Exact rational replay and attained radii. Numerical truth and physical validity excluded.")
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
