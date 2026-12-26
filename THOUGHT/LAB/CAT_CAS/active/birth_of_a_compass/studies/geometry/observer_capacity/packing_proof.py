"""Verify the packing lower bound and the screening arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing_proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
import re
import subprocess

from shells import HERE, bench
from capacity import check as insist
from verify import certify_lean_source, find_lean_binary


def certify():
    inputs = (("../blind_deployment/Action.lean", "Action", 18),
              ("../wiring_invariance/Switching.lean", "Wiring", 7),
              ("../calibration_stock/Inventory.lean", "Inventory", 18),
              ("Capacity.lean", "Capacity", 18),
              ("Packing.lean", "Packing", 8))
    names = ("packing_proof.py", "packing.json", "../blind_refinement/verify.py")+tuple(
        file for file, _, _ in inputs)
    sources = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    parts, expected = [], []
    for file, namespace, n in inputs:
        part = (HERE/file).read_text(encoding="utf-8")
        declarations = re.findall(r"^theorem (\w+)", part, re.M)
        insist(len(set(declarations)) == len(declarations) == n, "Declaration mismatch")
        expected.extend(namespace+"."+word for word in declarations)
        parts.append(part)
    insist({"Inventory.accounting", "Capacity.reserve", "Capacity.classLimit",
            "Capacity.lower", "Capacity.tie", "Packing.agree", "Packing.reserve",
            "Packing.packing", "Packing.lower", "Packing.positive", "Packing.majority"} <= set(expected), "Missing proof")
    text = "\n".join(parts)
    toolchain = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    audit = certify_lean_source(text, timeout_seconds=180)
    insist(audit.passed and audit.status == "lean_kernel_verified",
           (audit.audit_errors, audit.compiler_output[-1800:]))
    deps = {}
    for line in audit.compiler_output.splitlines():
        m = re.fullmatch(r"'(\w+\.\w+)' (?:does not depend on any axioms"
                         r"|depends on axioms: \[(.*)\])", line)
        insist(m and m[1] not in deps, line)
        deps[m[1]] = m[2].split(", ") if m[2] else []
        insist(set(deps[m[1]]) <= {"propext", "Classical.choice", "Quot.sound"}, line)
    insist(list(deps) == expected and audit.certificate_sha256 == sha256(text.encode()).hexdigest(),
           "Unexpected certificate")
    certifier = HERE/"../../../../FORMALGEN/formalgen/lean_certifier.py"
    return dict(sources=sources, lean=toolchain, dependencies=deps, status=audit.status,
                formalgen=sha256(certifier.read_bytes()).hexdigest(),
                code=audit.certificate_sha256, lock=audit.lock_sha256)


if __name__ == "__main__":
    options = bench.options()
    result = certify()
    bench.write_or_check(result, str(HERE/"packing_proof.json"), options.write)
    print(result["status"], len(result["dependencies"]), result["lean"])
