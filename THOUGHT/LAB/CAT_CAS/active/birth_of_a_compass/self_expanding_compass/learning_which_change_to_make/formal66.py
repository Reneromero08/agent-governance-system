"""Certify the fixed and adaptive overlap statements and test the statement lock.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "725bc2b680160159916d8195eda97568d411b828a0652adb19f0aa394280aafc"


def verify():
    src = (HERE/"Separation.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=7:
        raise ValueError("wrong statement")
    for left,right in (("cost y z := by","cost y z + 1 := by"),("a+b := by","a+b+1 := by"),
                       ("5-(x+y)","4-(x+y)"),("u+v+w < 3","u+v+w < 4"),
                       ("(x+4-p)%4","(x+4-p)%3"),("3-d","2-d"),
                       ("scarce p (a+b)","scarce p (a+b+1)")):
        mutant = src.replace(left,right)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",left))
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1250])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Separation66.")==7 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
