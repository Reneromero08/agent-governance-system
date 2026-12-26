"""Check the sweep lemmas on top of the full, hash-checked prior proof.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_sweep.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import argparse
from hashlib import sha256
import json
import re

import verify

HERE = verify.HERE
EXPECTED = {"Sweep."+s for s in (
    "agreesZero", "stop", "pairCoverage", "inputDivides",
    "gateLCM", "gateExact", "recoveredBasis", "early")}


def certify():
    prefix = verify.verify()
    if prefix != json.loads((HERE/"verification.json").read_bytes()):
        raise ValueError("Prior development drift")
    measurement = (HERE.parent/"new_measurements"/"Measurement.lean").read_text(encoding="utf8")
    blind = (HERE/"Blind.lean").read_text(encoding="utf8").replace("import Measurement", measurement)
    source = (HERE/"Sweep.lean").read_text(encoding="utf8")
    if source.count("import Blind") != 1:
        raise ValueError("Expected one prior import")
    cert = verify.certify_lean_source(source.replace("import Blind", blind), timeout_seconds=120)
    if not cert.passed or cert.status != "lean_kernel_verified":
        raise ValueError((cert.audit_errors, cert.compiler_output[:1200]))
    prior = prefix["dependencies"]
    reports = {}
    for line in cert.compiler_output.splitlines():
        match = re.fullmatch(r"'((?:Blind|Measurement|Sweep)\.\w+)' depends on axioms: \[(.*)\]", line)
        if match:
            name, axioms = match[1], match[2].split(", ")
        elif line == "'Blind.flipped' does not depend on any axioms":
            name, axioms = "Blind.flipped", []
        else:
            raise ValueError(line)
        if name in reports or not set(axioms) <= {"propext", "Quot.sound", "Classical.choice"}:
            raise ValueError(line)
        reports[name] = axioms
    if set(reports) != EXPECTED | set(prior) or any(reports[k] != v for k, v in prior.items()):
        raise ValueError("Unexpected declarations or axioms")
    sources = ("verification.json", "Sweep.lean", "verify_sweep.py")
    return dict(lean=prefix["lean"], status=cert.status, dependencies=reports,
                code=cert.certificate_sha256, lock=cert.lock_sha256,
                sources={s: sha256((HERE/s).read_bytes()).hexdigest() for s in sources})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = certify()
    target = HERE/"sweep_verification.json"
    raw = (json.dumps(data, sort_keys=True, indent=2)+"\n").encode("ascii")
    if args.write:
        target.write_bytes(raw)
    if raw != target.read_bytes():
        raise ValueError("Sweep verification drift")
    print(data["status"], sorted(EXPECTED))
