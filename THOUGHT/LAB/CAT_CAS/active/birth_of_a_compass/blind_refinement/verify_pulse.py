"""Extend the sweep proof with a test for a usable command.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_pulse.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import argparse
from hashlib import sha256
import json

import verify_sweep
import verify

HERE = verify.HERE
NEW = {"Pulse.fullCycle": ["propext"], "Pulse.anchor": ["propext", "Quot.sound"],
       "Pulse.transfer": ["propext", "Quot.sound"], "Pulse.available": ["propext"]}


def certify():
    old = verify_sweep.certify()
    if old != json.loads((HERE/"sweep_verification.json").read_bytes()):
        raise ValueError("Sweep verification drift")
    code = (HERE/"Pulse.lean").read_text(encoding="utf8")
    for name, path in (("Sweep", "Sweep.lean"), ("Blind", "Blind.lean"),
                       ("Measurement", "../new_measurements/Measurement.lean")):
        instruction = "import "+name
        if code.count(instruction) != 1:
            raise ValueError(instruction)
        code = code.replace(instruction, (HERE/path).read_text(encoding="utf8"))
    cert = verify.certify_lean_source(code, timeout_seconds=120)
    if not cert.passed or cert.status != "lean_kernel_verified":
        raise ValueError((cert.audit_errors, cert.compiler_output[-1200:]))
    reports = old["dependencies"] | NEW
    expected = [f"'{key}' depends on axioms: [{', '.join(values)}]" if values
                else f"'{key}' does not depend on any axioms" for key, values in reports.items()]
    if sorted(cert.compiler_output.splitlines()) != sorted(expected):
        raise ValueError("Unexpected declarations or axioms")
    paths = ("sweep_verification.json", "Pulse.lean", "verify_pulse.py")
    return dict(lean=old["lean"], status=cert.status, dependencies=reports,
                code=cert.certificate_sha256, lock=cert.lock_sha256,
                sources={s: sha256((HERE/s).read_bytes()).hexdigest() for s in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = certify()
    target = HERE/"pulse_verification.json"
    raw = (json.dumps(data, sort_keys=True, indent=2)+"\n").encode("ascii")
    if args.write:
        target.write_bytes(raw)
    if raw != target.read_bytes():
        raise ValueError("Pulse verification drift")
    print(data["status"], len(data["dependencies"]), sorted(NEW))
