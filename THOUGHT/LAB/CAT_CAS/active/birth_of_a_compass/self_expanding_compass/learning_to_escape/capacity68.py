"""Check the locked erasure, survival and necessary capacity statements.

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

LOCK = "2f7aee510f266b89a7b575eaba809247b7fde86341ae5d644933f4ec8cbfd7d5"


def verify():
    src = (HERE/"Capacity.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=5:
        raise ValueError("wrong statement")
    for a,b in (("q + -q","q + q"),("x \u2264 1","x \u2264 0"),
                ("0 \u2209 xs","0 \u2208 xs"),("singles xs \u2264 4","singles xs \u2264 6"),
                ("d \u2264 9","d \u2264 10")):
        mutant = src.replace(a,b)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",a))
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:900])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Capacity68.")==5 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
