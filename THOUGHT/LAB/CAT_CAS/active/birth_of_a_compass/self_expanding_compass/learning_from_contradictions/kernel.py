"""Recover Boolean polynomials from solved tables for a direct Lean theorem.

FRAME: calibration
CONSTRUCTION INPUTS: generated columns, independently solved tables
VERIFICATION INPUTS: exact Lean terms and the FormalGen locked certificate
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from pathlib import Path
import sys
from cycles import require

ROOT = Path(__file__).resolve().parent


def verify(mode, cols, tables):
    sys.path.insert(0, str(ROOT.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (
        certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock)
    law = (ROOT/"Pairing.lean").read_text()
    header = law[:law.index("namespace Pairing")]
    source = (header + "set_option maxHeartbeats 4000000\nnamespace Ten\n\n" +
              render(cols, tables) + "\nend Ten\n\n#print axioms Ten.ten\n")
    path = ROOT/"Ten.lean"
    if mode == "record" and not path.exists():
        with path.open("x") as out:
            out.write(source)
    require(source == path.read_text(), "different readout polynomial")
    result = {}
    for name, body, n in (("Pairing", law, 4), ("Ten", source, 1)):
        guard, pin = extract_locked_skeleton(body)
        require(guard.count("<PROOF_SLOT:") == n and
                not verify_repair_preserves_lock(guard, body.replace(
                    "theorem ", "theorem mutated_", 1))[0], "statement lock")
        checked = certify_lean_source(body, original_locked_source=guard, timeout_seconds=120)
        require(checked.passed and checked.status == "lean_kernel_verified"
                and checked.lock_sha256 == pin,
                (checked.audit_errors, checked.compiler_output))
        require(checked.compiler_output.count("'" + name + ".") == n, "missing theorem")
        result[name] = dict(status=checked.status, lock=pin, sha256=checked.certificate_sha256,
                            axioms=checked.compiler_output.splitlines())
        print(name, checked.status, flush=True)
    return result


def anf(row):
    coef = list(row)
    for bit in range(10):
        for i in range(len(row)):
            if i & (1 << bit):
                coef[i] ^= coef[i ^ (1 << bit)]
    return [i for i, value in enumerate(coef) if value]


def render(cols, tables):
    xs = ["x"+str(j) for j in range(4)]
    rs = ["r"+str(j) for j in range(10)]
    names = " ".join(rs)
    parts = []
    calls = []
    for i, row in enumerate(tables):
        expr = []
        for term in anf(row):
            factors = [r for j, r in enumerate(rs) if term & (1 << j)]
            expr.append("(" + (" && ".join(factors) or "true") + ")")
        parts.append(f"def f{i} ({names} : Bool) : Bool :=\n    " +
                     " ^^\n    ".join(expr))
        args = []
        for j, r in enumerate(rs):
            summands = [x for x, col in zip(xs, ([0]*4 + cols)[4*i:4*i+4])
                        if col & (1 << j)]
            args.append("(" + " ^^ ".join([r] + summands) + ")" if summands else r)
        calls.append(f"f{i} " + " ".join(args))
    return ("\n\n".join(parts) + "\n\n" +
            "theorem ten : \u2200 " + names + " " + " ".join(xs) + " : Bool,\n    (" +
            " ^^\n     ".join(calls) + ") =\n    (x0 && x1 && x2 && x3) := by\n" +
            "-- BEGIN_PROOF:ten\n  decide +kernel\n-- END_PROOF:ten\n")
