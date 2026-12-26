"""Check the unrestricted-height installation theorem in Lean and audit every declaration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from hashlib import sha256
import re
import subprocess

from panels import HERE, bench
from rejections import demand
from verify import certify_lean_source, find_lean_binary


def certify():
    names = ("proof.py", "Hierarchy.lean", "census.json")
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    text = (HERE/"Hierarchy.lean").read_text(encoding="utf-8")
    declarations = re.findall(r"^theorem (\w+)", text, re.M)
    demand(len(declarations) == len(set(declarations)) == 26 and
           {"demand", "nearby", "lower", "base", "margin", "implement", "minimumStock"}
           <= set(declarations), "Unexpected theorem inventory")
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    audit = certify_lean_source(text, timeout_seconds=120)
    demand(audit.passed and audit.status == "lean_kernel_verified",
           (audit.audit_errors, audit.compiler_output[-1800:]))
    dependencies = {}
    for line in audit.compiler_output.splitlines():
        match = re.fullmatch(r"'Hierarchy\.(\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        demand(match and match[1] not in dependencies, line)
        deps = match[2].split(", ") if match[2] else []
        demand(set(deps) <= {"propext", "Classical.choice", "Quot.sound"}, line)
        dependencies[match[1]] = deps
    demand(list(dependencies) == declarations, "Incomplete proof audit")
    demand(audit.certificate_sha256 == sources["Hierarchy.lean"], "Different code")
    return dict(sources=sources, status=audit.status, lean=version, dependencies=dependencies,
                lock=audit.lock_sha256, code=audit.certificate_sha256)


if __name__ == "__main__":
    options = bench.options()
    result = certify()
    bench.write_or_check(result, str(HERE/"proof.json"), options.write)
    print(result["status"], len(result["dependencies"]), result["lean"])
