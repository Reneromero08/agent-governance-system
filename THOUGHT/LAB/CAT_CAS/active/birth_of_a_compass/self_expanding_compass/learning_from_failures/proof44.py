"""Verify the rule selected by the development run. Coverage is an empirical premise.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock)

LOCK = "498aadbd81d6a20bc058c821814efbb110402997c0d773627c89545aea78ecf4"


def proof():
    src = (HERE/"Erasure.lean").read_text()
    skeleton, pin = extract_locked_skeleton(src)
    mutant = src.replace("if bill = 37", "if bill = 38")
    if pin != LOCK or skeleton.count("<PROOF_SLOT:") != 4 or \
            verify_repair_preserves_lock(skeleton, mutant)[0]:
        raise ValueError("incorrect equation lock")
    result = certify_lean_source(src, original_locked_source=skeleton)
    if not (result.passed and result.status == "lean_kernel_verified" and
            result.compiler_output.count("'Erasure.") == 4 and "sorry" not in result.compiler_output):
        raise ValueError((result.audit_errors, result.compiler_output[:1200]))
    return dict(status=result.status, certificate=result.certificate_sha256, lock=pin,
                axioms=result.compiler_output.splitlines(), mutation_rejected=True)


if __name__ == "__main__":
    print(proof())
