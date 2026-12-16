"""Check six locked lemmas and reject one statement change per slot.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

KEY = "1466e1c16ebe37c49006ef7718250c73714030a369b6b94bad10550b651b20bd"


def verify():
    code = (HERE/"Lines.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    edits = (("Nat.gcd a b","Nat.gcd a a"),("Int.gcd a b","Int.gcd b b"),
             ("(g-h) q","(g+h) q"),("same : b \u2223 g-h","same : b \u2223 g+h"),
             ("=(z-w)%b","=(z+w)%b"),("g*(x+1)+delta","g*(x+1)-delta"))
    assert key==KEY and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b,1)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:950])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Lines72.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
