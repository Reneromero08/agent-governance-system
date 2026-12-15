"""Check the locked reply, offset and decoder statements.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "17e5ff04f38350d381061032a1fb061acfa28d5363c23718ab7c72ade44adfcf"


def verify():
    src = (HERE/"Reflection.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=5:
        raise ValueError("wrong statement")
    for a,b in (("= -reply h q r","= reply h q r"),("-p + -u","-p + u"),("eq4 y (reply h q r)","eq4 y (reply h r q)"),
                ("\u00ac eq4 (-u) 0","\u00ac eq4 (-u) 1"),("g (solve (f x))","g (solve x)")):
        mutant = src.replace(a,b)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",a))
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:900])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Reflection68.")==5 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
