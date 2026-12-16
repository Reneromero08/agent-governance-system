"""FormalGen kernel check with a changed statement refusal for each proof.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

KEY = "135756e6843ba0ba247ecb55759d20744265cdccbdcab1cdfd15f5d6b8e21688"


def verify():
    code = (HERE/"Phase.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("(g-h)*r","(g+h)*r"),("m=1","m=2"),("k=0","k=1"),
             ("(r%a.lcm b)%a=s","(r%a.lcm b)%a=t"),
             ("w.countP atRep < quota","w.countP atRep > quota"),
             ("valid i \u2192 allowed i","allowed i \u2192 valid i"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:950])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Phase74.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
