"""Check the algebra with a changed statement per locked slot.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B forced76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

KEY = "0d4fe4c055fb05e3242e842c0395ede6e1b33d10a8ef182044fc4e85a26831e9"


def verify():
    code = (HERE/"Forced.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("PrimeClock 7", "PrimeClock 8"),
             ("s.Nodup \u2227", "s.Nodup \u2228"),
             ("D x \u2260 miss", "D x = miss"),
             ("D (y,y) = (0,0)", "D (y,y) \u2260 (0,0)"),
             ("z = 1 := by", "z = 2 := by"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:1200])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Forced76.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
