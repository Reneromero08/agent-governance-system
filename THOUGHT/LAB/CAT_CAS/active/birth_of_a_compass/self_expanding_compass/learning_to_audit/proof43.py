"""Check the exact conditional repair equations, keeping the empirical premise separate.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source)

LOCK = "20dc579dfff5c048b491ce75218297f01946d8de599f8ed5ad2a4f1f5bf5ca5f"


def proof():
    text = (HERE/"Clock.lean").read_text()
    skeleton,pin = extract_locked_skeleton(text)
    fake = text.replace("p * fill p a b = next","p * fill p a b = -next")
    if pin!=LOCK or skeleton.count("<PROOF_SLOT:")!=4 or fake==text or \
            verify_repair_preserves_lock(skeleton,fake)[0]:
        raise ValueError("proposition lock")
    result = certify_lean_source(text,original_locked_source=skeleton)
    if not (result.passed and result.status=="lean_kernel_verified"
            and result.compiler_output.count("'Clock.")==4 and "sorry" not in result.compiler_output):
        raise ValueError((result.audit_errors,result.compiler_output[:1024]))
    return dict(lock=pin,mutation_rejected=True,status=result.status,
                certificate=result.certificate_sha256,axioms=result.compiler_output.splitlines())


if __name__=="__main__":
    print(proof())
