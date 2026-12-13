"""Bind the choice theorem and measured score tables to two linked FormalGen receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from os.path import relpath

from binding import DATA, FILES, HERE, LAB, NAMES, bridge
from band210 import check, committed, require
import prove210
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence
from formalgen.paired import verify_pair

SRC = (HERE/"binding.py", HERE/"certify.py", *FILES,
       *(DATA/name for name in ("ProbeGame.lean", "prove210.py", "verify188.py", "theory194.py",
                                 "t210_proof.json", "t210_gas_gap.json", "t210_decisions.json",
                                 "t210_witnesses.json", "t210_choices.json")))


def frozen():
    return {relpath(f, HERE): sha256(f.read_bytes()).hexdigest() for f in SRC}


def engine():
    root = LAB/"FORMALGEN"
    return {relpath(f, root): sha256(f.read_bytes()).hexdigest()
            for f in (root/"cli.py", *sorted((root/"formalgen").glob("*.py")))}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def proof():
    committed("choices", "gas_gap", "decisions", "witnesses", "proof")
    prove210.run(False)
    p = check("proof.json")
    return {k: p[k] for k in ("version", "laws", "arithmetic")}


def replay():
    return check("proof.json")["rows"]


def seal(rows, mechanisms, direct, connection):
    def issue(i, counts, targets, parent=None, **extra):
        require(counts.keys() == targets.keys(), "Missing integrity count")
        specs = tuple(NumericalTestSpec(k, "Exact "+k, lambda key=k: counts[key], n, rel_tol=0)
                      for k, n in targets.items())
        result = certify_mechanism_with_evidence(
            FILES[i], dict(metrics=counts, **extra), numerical_tests=specs, upstream_receipt_hash=parent)
        c = result["formalgen_certification"]
        require(c["record_sha256"] == mechanisms[i].sha256() and len(c["numerical_results"]) == len(specs)
                and all(v["passed"] and v["actual"] == v["predicted"] and v["rel_tol"] == 0
                        for v in c["numerical_results"]), "Missing exact evidence")
        return result

    closures = set()
    for v, linked in zip(rows, connection["rows"], strict=True):
        h = v["lower"]
        a, b = Q(h["a"]), Q(h["b"])
        require(v["index"] == linked["index"] and v["packet"] == linked["packet"]
                and linked["inputs"] == dict(blind=str(a), informed=str(b)), "Wrong observation")
        r, t = (Q(linked["output"][key]) for key in ("radius", "pivotValue"))
        require(r >= 0 and t-r == a and t+r == b, "Reconstruction failed")
        closures.add(v["index"])
    rejected = [v["index"] for v in rows if not v["reference_ok"]]
    require(rejected == [17], "Reference quarantine lost")
    first = issue(0, dict(tables=len(rows), inequalities=sum(v["statements"] for v in rows)),
                  dict(tables=32, inequalities=4096), sources=frozen(), kernel=direct, excluded_from_credit=rejected,
                  scope="Includes state 17 for arithmetic only. Lower and upper score tables. Exact inequalities start from supplied rational data.")
    second = issue(1, dict(reconstructions=len(closures), linked=len(connection["rows"])),
                   dict(reconstructions=32, linked=32), first["receipt"]["receipt_hash"], connection=connection, excluded_from_credit=rejected,
                   scope="Exact distance to a rational table with a saddle. Physical inference excluded.")
    return first, second


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--create", action="store_true")
    args = parser.parse_args()
    old = frozen(), engine()

    def bound(*a):
        records = seal(*a)
        require(old == (frozen(), engine()), "Input or engine changed during sealing")
        return records

    audit = verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge, replay=replay,
                        seal=bound, encode=encode, create=args.create)
    require(old == (frozen(), engine()) and audit["evidence_custody"]["resolved_upstream"] == 1,
            "Engine or linked receipt drift")
    print("Verified two receipts, one link and 32 score tables across 4096 integer comparisons.")


if __name__ == "__main__":
    main()
