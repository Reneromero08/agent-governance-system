"""Check symmetry, peer transfer and contact lower bounds in FormalGen and Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
import re
import subprocess
import sys

import shifted_lab as lab

sys.path.insert(0, str(lab.HERE.parents[3]/"FORMALGEN"))
from formalgen import certify_lean_source, find_lean_binary

EXPECTED = {
    "cancel", "add", "sameHit", "virtual", "doubled", "peer", "transported",
    "invisible", "oddOrigin", "hiddenHalf", "multiple", "required", "contacts",
    "minimum", "fiveNeeded", "halfStep", "oddStep", "evenStep", "preserve",
    "recover", "sufficient", "fiveSuffice", "physical", "radiusSixteen",
    "filterLevel", "realize", "transfer",
}


def verify():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    lab.require("version 4.35.0," in version, version)
    source = (lab.HERE/"Composition.lean").read_text(encoding="utf8")
    declared = re.findall(r"^theorem (\w+)", source, re.M)
    lab.require(len(declared) == len(EXPECTED) and set(declared) == EXPECTED, declared)
    cert = certify_lean_source(source, timeout_seconds=120)
    lab.require(cert.passed and cert.status == "lean_kernel_verified",
                (cert.audit_errors, cert.compiler_output[-1400:]))
    deps = {}
    for line in cert.compiler_output.splitlines():
        match = re.fullmatch(r"'Composition\.(\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        lab.require(match and match[1] not in deps, line)
        names = match[2].split(", ") if match[2] else []
        lab.require(set(names) <= {"propext", "Quot.sound", "Classical.choice"}, names)
        deps[match[1]] = names
    lab.require(set(deps) == EXPECTED, "Unexpected or missing theorem")
    files = ("Composition.lean", "verify.py", "drift.json")
    return dict(status=cert.status, lean=version, code=cert.certificate_sha256,
                lock=cert.lock_sha256, dependencies=deps, sources=lab.sources(files))


if __name__ == "__main__":
    args = lab.bench.options()
    data = verify()
    lab.save(data, "verification.json", args.write)
    print(data["status"], len(data["dependencies"]), data["lean"])
