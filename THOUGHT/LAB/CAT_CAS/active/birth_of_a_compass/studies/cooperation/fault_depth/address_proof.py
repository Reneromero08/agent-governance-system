"""Certify the minimum reply depth and the concrete full-address tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py --check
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


def emit(node):
    if isinstance(node, int):
        return f"(.stop {node})"
    p, code, left, right = node
    return f"(.ask {p+15} {code} {emit(left)} {emit(right)})"


def witness(tree):
    return f"""
namespace Address
set_option maxHeartbeats 5000000
set_option maxRecDepth 4096

def policy : Plan := {emit(tree)}

theorem tenSuffice (x : Nat) (hx : x \u2208 domain) (e : Nat -> Bool)
    (he : FaultDepth.allowed e true) :
    fits policy [] 10 = true /\\ read x policy e = x := by
  apply valid _ _ x hx e he
  decide +kernel

#print axioms tenSuffice
end Address
"""


def certify(tree):
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, version)
    lower = (HERE/"Lower.lean").read_text(encoding="utf8")
    upper = (HERE/"Upper.lean").read_text(encoding="utf8")
    reduction = (HERE/"Reduction.lean").read_text(encoding="utf8")
    prior = reduction.replace("import Lower\nimport Upper",
                              lower+"\n"+upper.replace("import Std", ""))
    extra = (HERE/"Address.lean").read_text(encoding="utf8")
    source = extra.replace("import Reduction", prior) + witness(tree)
    expected = re.findall(r"^theorem (\w+)", source, re.M)
    require(len(set(expected)) == len(expected) == 34 and
            {"tenNecessary", "tenSuffice"} <= set(expected), expected)
    result = certify_lean_source(source, timeout_seconds=120)
    require(result.passed and result.status == "lean_kernel_verified",
            (result.audit_errors, result.compiler_output[-1500:]))
    deps = {}
    for line in result.compiler_output.splitlines():
        match = re.fullmatch(r"'(FaultDepth|Address)\.(\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        require(match and match[2] not in deps, line)
        names = match[3].split(", ") if match[3] else []
        require(set(names) <= {"propext", "Quot.sound", "Classical.choice"}, names)
        deps[match[2]] = names
    require(set(deps) == set(expected), "Theorem audit mismatch")
    return dict(status=result.status, lean=version, code=result.certificate_sha256,
                lock=result.lock_sha256, dependencies=deps)
