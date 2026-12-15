"""FormalGen checks locked claims. No claim about the executable from Lean.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = "57283aacdd9841025d5082ad8fb317025199ed48bfa05cdacccd7f2f655f99f6"


GAIN = "ebdcfe56d3bdd3bf5dc1889cbdc3811187349199a1c894082f51e76cb6ee5961"


def verify(name,lock,edits):
    src = (HERE/(name+".lean")).read_text()
    skeleton,sha = extract_locked_skeleton(src)
    if sha!=lock or skeleton.count("<PROOF_SLOT:")!=len(edits):
        raise ValueError("wrong statement")
    for a,b in edits:
        mutant = src.replace(a,b)
        if mutant==src or verify_repair_preserves_lock(skeleton,mutant)[0]:
            raise ValueError(("undetected change",a))
    result = certify_lean_source(src,original_locked_source=skeleton)
    print(result.status,result.certificate_sha256,result.compiler_output[:950])
    if not (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'"+name+"70.")==len(edits) and
            "sorry" not in result.compiler_output):
        raise ValueError(result.audit_errors)


if __name__=="__main__":
    verify("Phase",LOCK,(("a+2*p","a+3*p"),("keep : align x y u v","keep : align x y r s"),
                         ("f ((b+s)%4)","f ((b+s)%3)"),("c \u2260 a","c = a"),
                         ("rows.length%2","rows.length%3"),("dep : rows.foldr add z = z","dep : z = z")))
    verify("Gain",GAIN,(("visible 2 t s","visible 1 t s"),("s%2=1","s%2=0"),("k%2=0","k%2=1")))
