"""Check the algebra with a changed statement per locked slot.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B proof76.py check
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

KEY = "06c76032a8c5081f1c64b7be4d4d0996a02f12980f1a99887c79c145648912fc"


def verify():
    code = (HERE/"Instrument.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("m d (inv b) :=", "m d (inv a) :="),
             ("observe y y \u2260 constant","observe y y = constant"),
             ("moves : G x \u2260 G z","moves : G x = G z"),
             ("a - b = 1","a - b = 2"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:1200])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Instrument76.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
