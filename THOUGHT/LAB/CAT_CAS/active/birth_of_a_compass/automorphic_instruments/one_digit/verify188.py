"""Run the Lean proofs with FormalGen and audit both rankings as rational numbers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import re
import subprocess
import sys

from digitbase import HERE, P, check, finish, options, pins, require

sys.path.insert(0, str(HERE.parents[4]/"FORMALGEN"))
from formalgen import certify_lean_source, find_lean_binary

KERNEL = "lean_kernel_verified"


def kernel(code):
    result = certify_lean_source(code, timeout_seconds=180)
    require(result.status == KERNEL and result.passed,
            (result.audit_errors, result.compiler_output[:1500]))
    return result


def proof():
    lean = find_lean_binary()
    require(lean, "A live Lean kernel is required")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Use the Lab pin, Lean 4.35.0")
    result = kernel((HERE / "OneDigit.lean").read_text(encoding="utf-8"))
    printed = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'([^']+)' depends on axioms: \[(.*)\]", line)
        plain = re.fullmatch(r"'([^']+)' does not depend on any axioms", line)
        if plain:
            printed[plain[1]] = []
            continue
        require(m, f"Unexpected compiler message: {line}")
        deps = m[2].split(", ")
        require(set(deps) <= {"propext", "Quot.sound", "Classical.choice"}, deps)
        printed[m[1]] = deps
    require(set(printed) == {"OneDigit."+s for s in
                            ("collision", "lower", "upper", "choice", "cancellation")},
            "Dependency check missing")
    print(version, "verified", len(printed), "theorem dependencies", flush=True)
    return dict(version=version, dependencies=printed, status=result.status,
                sha256=result.certificate_sha256, lock_sha256=result.lock_sha256)


def optimal(spans, chosen):
    # Exact arithmetic on the saved decimal response coefficients. These
    # are approximate derivatives of the actual estimator.
    a = [abs(Q(str(v)))/2 for v in spans]
    require(len(a) == len(P), "Missing coordinate")
    radii = [sum(a)-9*u/10 for u in a]
    uniform = [(sum(x*x for x in a)-99*u*u/100)/3 for u in a]
    require(P[radii.index(min(radii))] == chosen == P[uniform.index(min(uniform))],
            "Not an optimal linear choice")
    if sum(a):
        require(any(v > 0 for v in a), "Magnitude")
    return dict(original=float(sum(a)), after=float(min(radii)), at_two=float(radii[0]),
                uniform_loss=float(min(uniform)), uniform_at_two=float(uniform[0]))


def run(write):
    src = pins("verify188.py", "OneDigit.lean", "choices.json", "choose188.py")
    result = proof()
    rows = check("choices.json")["rows"]
    witnesses = [{k: optimal(t["spans"][k], t["request"][k]) for k in ("refit", "fixed")}
                 for t in rows]
    print("Rational comparisons", 2*len(rows)*len(P))
    finish("proof.json", src, write, kernel=result, witnesses=witnesses,
           scope="Single-coordinate deterministic messages for an additive rational interval. "
                 "The numerical fits and their statistical model are separate.")


if __name__ == "__main__":
    run(options(__doc__).write)
