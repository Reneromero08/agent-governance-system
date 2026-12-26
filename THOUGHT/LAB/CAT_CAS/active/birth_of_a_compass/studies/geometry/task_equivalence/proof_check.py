"""Run FormalGen on the adaptive lower bound, construction and partial-information interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
import json
import re
import subprocess

from apparatus_tasks import HERE, require
from verify import certify_lean_source, find_lean_binary


def certify():
    old = HERE.parent/"fault_depth"
    prior = json.loads((old/"resolution.json").read_bytes())["lean"]
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require(prior["lean"] == version, version)
    upper = (old/"Upper.lean").read_text(encoding="utf8")
    counts = (old/"Copies.lean").read_text(encoding="utf8").replace("import Upper", upper)
    fresh = (HERE/"CommonAction.lean").read_text(encoding="utf8")
    source = fresh.replace("import Copies", counts)
    expected = re.findall(r"^theorem (\w+)", fresh, re.M)
    require(len(set(expected)) == len(expected) == 22 and
            {"extraNeeded", "interval", "minimumStock"} <= set(expected), expected)
    result = certify_lean_source(source, timeout_seconds=150)
    require(result.passed and result.status == "lean_kernel_verified",
            (result.audit_errors, result.compiler_output[-1500:]))
    deps, inherited = {}, {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'(CommonAction|FaultDepth|Resolution)\.(\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        require(m, line)
        dest = deps if m[1] == "CommonAction" else inherited
        require(m[2] not in dest, line)
        names = m[3].split(", ") if m[3] else []
        require(set(names) <= {"propext", "Quot.sound", "Classical.choice"}, names)
        dest[m[2]] = names
    require(set(deps) == set(expected) and inherited == prior["dependencies"],
            "Theorem audit mismatch")
    return dict(status=result.status, lean=version, code=result.certificate_sha256,
                lock=result.lock_sha256, dependencies=deps, inherited=len(inherited))
