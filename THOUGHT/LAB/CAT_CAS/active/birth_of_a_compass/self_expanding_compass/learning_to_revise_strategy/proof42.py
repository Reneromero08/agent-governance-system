"""Certify the one-step identity and reject a changed claim.

FRAME: calibration
CONSTRUCTION INPUTS: cost assignments conditional on one paid prefix, fair disagreement coin
VERIFICATION INPUTS: FormalGen lock, Lean 4 and a target mutation
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (certify_lean_source,
    extract_locked_skeleton, verify_repair_preserves_lock)

LOCK = "0cb6a98b3fc2159c2d8421616bfd5514f3e481e10517d23d00ba52cfc9039540"


def proof():
    text = (ROOT/"Race.lean").read_text()
    skeleton,pin = extract_locked_skeleton(text)
    if pin!=LOCK or skeleton.count("<PROOF_SLOT:")!=3:
        raise ValueError("wrong statement")
    fake = text.replace("2 * (a - b)","2 * (b - a)")
    if fake==text or verify_repair_preserves_lock(skeleton,fake)[0]:
        raise ValueError("mutation")
    r = certify_lean_source(text,original_locked_source=skeleton)
    if not (r.passed and r.status=="lean_kernel_verified"
            and r.compiler_output.count("'Race.")==3 and "sorry" not in r.compiler_output):
        raise ValueError((r.audit_errors,r.compiler_output[:1024]))
    return dict(status=r.status,axioms=r.compiler_output.splitlines(),
                certificate=r.certificate_sha256,lock=pin,mutation_rejected=True)


if __name__=="__main__":
    print(proof())
