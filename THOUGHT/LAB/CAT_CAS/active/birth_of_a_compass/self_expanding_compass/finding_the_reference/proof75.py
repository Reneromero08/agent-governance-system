"""Check the algebra with a changed statement per locked slot.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

KEY = "3fabad481bdc640821357fc15cecd08093eb4749aea6851705030ef286fee420"


def verify():
    code = (HERE/"Reference.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("a m = b m","a m = t m"),("div x a","div a x"),
             ("a j \u2260 b j","a j = b j"),("3 \u2264 raw","4 \u2264 raw"),
             ("2*n \u2264 3*k","2*n \u2264 4*k"),("4 \u2264 k","5 \u2264 k"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:1200])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Reference75.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
