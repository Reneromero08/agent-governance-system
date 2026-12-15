"""Lock the four branch statements and reject mutations before certification.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "fab92503409752ce80541124df56da5e3f8d67f7fd61acc5ee802e9e5371f6b3"


def verify():
    src = (HERE/"Branches.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=4:
        raise ValueError("wrong statement")
    for a,b in (("sub 0 d = sub 0 y","sub 0 d = sub 1 y"),("= sub p y :=","= sub p d :="),
                ("(sub (shifted p y d) y","(sub (shifted p y d) d"),("2 * x","3 * x")):
        mutant = src.replace(a,b)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",a))
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:900])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Branches67.")==4 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
