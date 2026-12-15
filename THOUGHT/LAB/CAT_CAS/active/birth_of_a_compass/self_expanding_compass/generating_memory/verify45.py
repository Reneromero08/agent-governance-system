"""Use the live FormalGen certifier and reject a changed question.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "8aca4670dfbe8a38a7d0f0cac66344b7a621d3211ffea5f170fe9b509e6e5d57"


def verify():
    src = (HERE/"Fork.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    mutant = src.replace("phase * put m j (-1) j","phase * put m j 1 j")
    if sha!=LOCK or skeleton.count("<PROOF_SLOT:")!=4 or verify_repair_preserves_lock(skeleton,mutant)[0]:
        raise ValueError("statement lock failed")
    r = certify_lean_source(src,original_locked_source=skeleton)
    if not (r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Fork.")==4 and "sorry" not in r.compiler_output):
        raise ValueError((r.audit_errors,r.compiler_output[:1024]))
    return dict(status=r.status,source=r.certificate_sha256,mutant_rejected=True,
                lock=sha, reports=r.compiler_output.splitlines())


if __name__=="__main__":
    print(verify())
