"""Check the exact obstruction and the limit of indistinguishable responses.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "bb0c8d568c37382692fc5ea083c9199513c76b74b3315b19d66805e6ed41338e"


def verify():
    src = (HERE/"Channel.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=6:
        raise ValueError("wrong statement")
    for a,b in (("4 * k","3 * k"),("b - a","a - b"),("near r v b j","near r v a j"),
                ("v t + c","v t + c + 1"),("evidence f = evidence g","evidence f = evidence f"),
                ("b t % 4","b t % 3")):
        mutant = src.replace(a,b)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",a))
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:900])
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Channel69.")==6 and "sorry" not in r.compiler_output):
        raise ValueError(r.audit_errors)


if __name__=="__main__":
    verify()
