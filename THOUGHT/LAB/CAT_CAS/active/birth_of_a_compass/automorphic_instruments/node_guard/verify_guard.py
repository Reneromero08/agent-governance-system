"""Check the rational lemmas and bind their scope to both independent audits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import re
import subprocess
import sys

from guardbase import HERE, check, finish, options, pins, require
from enclose import T, safe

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
    result = kernel((HERE / "NodeGuard.lean").read_text(encoding="utf-8"))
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
    require(set(printed) == {"NodeGuard."+s for s in
                            ("exclusion", "threshold", "interpolation", "safeTransfer", "missTransfer")},
            "Dependency check missing")
    print(version, "verified", len(printed), "theorem dependencies", flush=True)
    return dict(version=version, dependencies=printed, status=result.status,
                sha256=result.certificate_sha256, lock_sha256=result.lock_sha256)


def sharp():
    # Same positive endpoints. The two functions below differ only between them.
    # At the threshold the quadratic touches zero at u, below the threshold
    # for endpoint size the dip crosses twice. The positive chord never crosses.
    u = Q(1, 3)
    a, b, k = u*u, (1-u)**2, Q(1)
    chord = (1-u)*a+u*b
    dip = chord-k*u*(1-u)
    require(dip == 0 and chord > 0, "Tangency")
    require(not safe(1, 4, 18, T) and safe(1, 4, 17, T), "Strict threshold")
    require(not safe(1, 4, 19, T) and 18*chord < 19*u*(1-u), "Two crossings")
    return dict(point=str(u), chord=str(chord), dip=str(dip),
                same_endpoints=[str(a), str(b)], normalized_threshold=str(k))


def run(write):
    frozen = pins("verify_guard.py", "NodeGuard.lean", "enclose.py", "check_guard.py",
                  "audit.json", "fits.json", "triples.json", "forecasts.json",
                  "grade186.py", "t186_results.json", "t186_fits.json", "t186_forecasts.json")
    first = check("audit.json")["summary"]
    second = check("t186_results.json")
    summary = {arm: {k: v[k] for k in ("cells", "zeros")} for arm, v in second["nodes"].items()}
    checked = proof()
    finish("verification.json", frozen, write, kernel=checked, sharp=sharp(),
           scope="Rational implications only. Real calculus and packet audits are separate.",
           first=first, transfer=summary)


if __name__ == "__main__":
    run(options(__doc__).write)
