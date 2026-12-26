"""Audit the minimum number of installed copies in FormalGen and Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: full recovery in a finite calibration study
"""
import re
import subprocess

from purchases import HERE, require
from verify import certify_lean_source, find_lean_binary


def certify():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, version)
    upper = (HERE/"Upper.lean").read_text(encoding="utf8")
    extra = (HERE/"Copies.lean").read_text(encoding="utf8")
    source = extra.replace("import Upper", upper)
    expected = re.findall(r"^theorem (\w+)", source, re.M)
    require(len(set(expected)) == len(expected) == 18 and
            {"pairDemand", "neighbors", "minimum", "optimal"} <= set(expected), expected)
    result = certify_lean_source(source, timeout_seconds=120)
    require(result.passed and result.status == "lean_kernel_verified",
            (result.audit_errors, result.compiler_output[-1500:]))
    deps = {}
    for line in result.compiler_output.splitlines():
        match = re.fullmatch(r"'(FaultDepth|Resolution)\.(\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        require(match and match[2] not in deps, line)
        names = match[3].split(", ") if match[3] else []
        require(set(names) <= {"propext", "Quot.sound", "Classical.choice"}, names)
        deps[match[2]] = names
    require(set(deps) == set(expected), "Theorem audit mismatch")
    return dict(status=result.status, lean=version, code=result.certificate_sha256,
                lock=result.lock_sha256, dependencies=deps)
