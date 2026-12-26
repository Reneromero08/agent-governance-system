"""Kernel-check the trace argument and the changing-wiring obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
import re
import subprocess

from wire import HERE, PREV, bench, insist
from verify import certify_lean_source, find_lean_binary


def certify():
    names = ("proof.py", "Switching.lean", "results.json", "../blind_deployment/Action.lean",
             "../blind_refinement/verify.py")
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    prior = (PREV/"Action.lean").read_text(encoding="utf-8")
    added = (HERE/"Switching.lean").read_text(encoding="utf-8")
    text = prior+"\n"+added
    expected = ["Action."+x for x in re.findall(r"^theorem (\w+)", prior, re.M)]
    insist(len(expected) == 18 and "Action.conflict" in expected, "Prior declarations")
    expected.extend("Wiring."+x for x in (
        "lockstep", "stable", "realizable", "embed", "outside", "distance", "recover"))
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    audit = certify_lean_source(text, timeout_seconds=120)
    insist(audit.passed and audit.status == "lean_kernel_verified",
           (audit.audit_errors, audit.compiler_output[-1800:]))
    deps = {}
    for line in audit.compiler_output.splitlines():
        m = re.fullmatch(r"'((?:Action|Wiring)\.\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        insist(m and m[1] not in deps, line)
        deps[m[1]] = m[2].split(", ") if m[2] else []
        insist(set(deps[m[1]]) <= {"propext", "Classical.choice", "Quot.sound"}, line)
    insist(list(deps) == expected and audit.certificate_sha256 == sha256(text.encode()).hexdigest(),
           "Unexpected compiler record")
    certifier = HERE/"../../../../FORMALGEN/formalgen/lean_certifier.py"
    return dict(sources=sources, lean=version, dependencies=deps, status=audit.status,
                formalgen=sha256(certifier.read_bytes()).hexdigest(),
                code=audit.certificate_sha256, lock=audit.lock_sha256)


if __name__ == "__main__":
    options = bench.options()
    result = certify()
    bench.write_or_check(result, str(HERE/"proof.json"), options.write)
    print(result["status"], len(result["dependencies"]), result["lean"])
