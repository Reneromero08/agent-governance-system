"""Check the algebra with a changed statement per locked slot.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B proof77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

KEY = "09b2a02ba133f72a343b10010346991b9c6247de1aa997d1b410979fcdad0db7"


def verify():
    code = (HERE/"Question.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("q x = q z := by","q x = q x := by"),
             ("decode R t = token R w","token R w = decode R t"),
             ("token R z \u2194 Link R x z","token R x \u2194 Link R x z"),
             ("Link L x z \u2227 Link R x z","Link L x z \u2228 Link R x z"),
             ("Link left 0 1","Link left 0 2"),
             ("a + b = d","a + a = d"),
             ("need f d - k","need f d + k"),
             ("need f a = need f b","need f a = need f a"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:1200])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Question77.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
