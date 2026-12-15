"""Check the arithmetic and reject modified statements before accepting a proof.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "98fe58c067a5dad9c632659944dc699a3c036ca87235314617526fe4327c80ea"


def verify():
    src = (HERE/"Pressure.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=6:
        raise ValueError("wrong statement")
    for left,right in (("a + x*(3*r)","a + x*(2*r)"),("a*(1+3*(r+1))","a*(1+3*r)"),
                       ("(a+3)/4","(a+2)/4"),("768*","384*"),
                       ("4*sites","3*sites"),("3*9","3*10")):
        mutant = src.replace(left,right)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError("undetected change")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1200])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Pressure65.")==6 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
