"""Check all renewal declarations with FormalGen and the Lean kernel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from pathlib import Path
import re
import subprocess
import sys

import bench

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/"FORMALGEN"))
from formalgen import certify_lean_source, find_lean_binary

PREVIOUS = ("pipeline", "compareRoot", "invisible", "dark", "allMatch", "periodPositive",
            "liveAlternative", "stopAtZero", "necessaryTest", "strictProgress",
            "firstPower", "oneLevel", "leastNew")
NEW = ("reference", "backward", "oneFault", "certificate", "exactQuota", "withinBudget",
       "noneOverdue", "nextFits", "stream", "capacityIff", "tallies", "uncovered",
       "fullPanel", "earliest", "age", "renewStep", "renewalSchedule")


def verify():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    if "version 4.35.0," not in version:
        raise ValueError(version)
    paths = ("../new_measurements/Measurement.lean", "Renewal.lean", "verify.py")
    prior, new = ((HERE/name).read_text(encoding="utf8") for name in paths[:2])
    if new.count("import Measurement") != 1:
        raise ValueError("Wrong prior proof")
    cert = certify_lean_source(new.replace("import Measurement", prior), timeout_seconds=120)
    if not cert.passed or cert.status != "lean_kernel_verified":
        raise ValueError((cert.audit_errors, cert.compiler_output[-1400:]))
    dependencies = {}
    for line in cert.compiler_output.splitlines():
        match = re.fullmatch(r"'((?:Measurement|Renewal)\.\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        if not match or match[1] in dependencies:
            raise ValueError(line)
        axioms = match[2].split(", ") if match[2] else []
        if not set(axioms) <= {"propext", "Quot.sound", "Classical.choice"}:
            raise ValueError(axioms)
        dependencies[match[1]] = axioms
    if set(dependencies) != {"Measurement."+n for n in PREVIOUS} | {"Renewal."+n for n in NEW}:
        raise ValueError("Missing or unexpected declaration")
    return dict(lean=version, status=cert.status, dependencies=dependencies,
                code=cert.certificate_sha256, lock=cert.lock_sha256, sources=bench.sources(paths))


if __name__ == "__main__":
    args = bench.options()
    result = verify()
    bench.write_or_check(result, "verification.json", args.write)
    print(result["status"], len(NEW), "new and", len(PREVIOUS), "prior declarations")
