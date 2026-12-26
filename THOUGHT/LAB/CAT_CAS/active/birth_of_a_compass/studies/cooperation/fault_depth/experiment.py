"""Run the tree, the FormalGen proofs and the independent purchase checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from hashlib import sha256
import json
import re
import subprocess

from synthesis import construct
from inspection import opening, prefixes, require, stress
from purchases import HERE, PREVIOUS, bank, bench, combine, hard_instances, pulse_trials
from verify import certify_lean_source, find_lean_binary


def emit(node):
    if isinstance(node, int):
        return "(.stop true)" if node else "(.stop false)"
    p, code, left, right = node
    return f"(.ask {p+15} {code} {emit(left)} {emit(right)})"


def witness(tree):
    return f"""
namespace FaultDepth

set_option maxHeartbeats 4000000
set_option maxRecDepth 4096

def policy : Tree := {emit(tree)}

theorem nineSuffice (i : Nat) (bound : i < 31) (errors : Nat -> Bool)
    (one : allowed errors true) :
    resources policy [] 9 = true /\\ run i policy errors = false /\\
    run (i+32) policy errors = true := by
  apply covers _ i bound errors one
  decide +kernel

#print axioms nineSuffice
end FaultDepth
"""


def certificate(tree):
    prior = json.loads((PREVIOUS/"correction.json").read_bytes())
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require(version == prior["lean"], "Changed Lean version")
    lower = (HERE/"Lower.lean").read_text(encoding="utf8")
    upper = (HERE/"Upper.lean").read_text(encoding="utf8")
    reduction = (HERE/"Reduction.lean").read_text(encoding="utf8")
    # Inline exactly these modules. FormalGen checks a single source.
    code = reduction.replace("import Lower\nimport Upper",
                             lower+"\n"+upper.replace("import Std", "")) + witness(tree)
    expected = re.findall(r"^theorem (\w+)", code, re.M)
    require(len(set(expected)) == len(expected) == 27 and
            {"nineNecessary", "nineSuffice"} <= set(expected), "Missing theorem")
    result = certify_lean_source(code, timeout_seconds=120)
    require(result.passed and result.status == "lean_kernel_verified",
            (result.audit_errors, result.compiler_output[-1400:]))
    deps = {}
    for line in result.compiler_output.splitlines():
        match = re.fullmatch(r"'FaultDepth\.(\w+)' (?:does not depend on any axioms"
                             r"|depends on axioms: \[(.*)\])", line)
        require(match and match[1] not in deps, line)
        names = match[2].split(", ") if match[2] else []
        require(set(names) <= {"propext", "Quot.sound", "Classical.choice"}, names)
        deps[match[1]] = names
    require(set(deps) == set(expected), "Theorem audit mismatch")
    return dict(status=result.status, lean=version, code=result.certificate_sha256,
                lock=result.lock_sha256, dependencies=deps)


def sources():
    names = ("PROTOCOL.md", "experiment.py", "synthesis.py", "predicate.py",
             "inspection.py", "purchases.py", "Lower.lean", "Upper.lean", "Reduction.lean",
             "../composition_audit/correction.json")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}


def evaluate():
    initial = sources()
    tree, search = construct()
    checked = certificate(tree)
    print(checked["status"], len(checked["dependencies"]), "theorems", flush=True)
    first = opening()
    coverage = prefixes(tree)
    paths, tested = stress(tree)
    digest = sha256()
    rows, members, setup = bank(digest)
    orbit = hard_instances(rows, members)
    logs, physical = pulse_trials(tree, paths, rows, members, digest)
    print("binary tests", tested["cases"], "pulse trials", physical["totals"], flush=True)
    primary = combine(tree, logs)
    require(initial == sources(), "Changed sources during replay")
    return dict(primary=True, replies=9, policy=tree, search=search, lean=checked,
                opening=first, prefixes=coverage, stress=tested, physical=physical,
                bank=setup, tape=setup["tape"], hard_instances=orbit,
                pulse_sha256=digest.hexdigest(), joint=primary, sources=initial)


if __name__ == "__main__":
    options = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"depth.json"), options.write)
    print("joint", result["joint"]["counts"], "worst replies", result["replies"])
