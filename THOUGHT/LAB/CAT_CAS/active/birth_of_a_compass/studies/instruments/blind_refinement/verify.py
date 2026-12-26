"""Certify general arithmetic lemmas independently of the numerical panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/"FORMALGEN"))
from formalgen import certify_lean_source, find_lean_binary

EXPECTED = {"pipeline", "compareRoot", "invisible", "dark", "allMatch", "periodPositive",
            "liveAlternative", "stopAtZero", "necessaryTest", "strictProgress",
            "firstPower", "oneLevel", "leastNew"}
EXPECTED = {"Measurement."+s for s in EXPECTED} | {"Blind."+s for s in (
    "powersSuffice", "witnessPair", "witnessSplit", "fixedBasis",
    "mixedGate", "fourCells", "flipped", "censoredPair", "auditWitness")}


def verify():
    base = HERE.parent/"new_measurements"/"Measurement.lean"
    prefix = base.read_text(encoding="utf8")
    text = (HERE/"Blind.lean").read_text(encoding="utf8")
    if text.count("import Measurement") != 1:
        raise ValueError("Expected one prior development")
    code = text.replace("import Measurement", prefix)
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    if "version 4.35.0," not in version:
        raise ValueError(version)
    cert = certify_lean_source(code, timeout_seconds=120)
    if not cert.passed or cert.status != "lean_kernel_verified":
        raise ValueError((cert.audit_errors, cert.compiler_output[:1200]))
    deps = {}
    for line in cert.compiler_output.splitlines():
        if line == "'Blind.flipped' does not depend on any axioms" and "Blind.flipped" not in deps:
            deps["Blind.flipped"] = []
            continue
        match = re.fullmatch(r"'((?:Blind|Measurement)\.\w+)' depends on axioms: \[(.*)\]", line)
        if not match or match[1] in deps:
            raise ValueError(line)
        axioms = match[2].split(", ")
        if not set(axioms) <= {"propext", "Quot.sound", "Classical.choice"}:
            raise ValueError(axioms)
        deps[match[1]] = axioms
    if set(deps) != EXPECTED:
        raise ValueError("Incomplete kernel report")
    return dict(lean=version, status=cert.status, dependencies=deps, code=cert.certificate_sha256,
                lock=cert.lock_sha256, sources={p: sha256((HERE/p).read_bytes()).hexdigest()
                    for p in ("../new_measurements/Measurement.lean", "Blind.lean", "verify.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify()
    path = HERE/"verification.json"
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("ascii")
    if args.write:
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError("Verification receipt drift")
    print(result["status"], sorted(result["dependencies"]))
