"""Independent locked statement checks on the symmetry arguments.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock)

LOCK = "b05e5278c863af46358317bdf25a1a619a08534a19129bf8d2364b8defba7810"


INVENTORY = "0f1674993311b59eb0b883c8c683ce012df2d2cef919ad3247f94d987fa6a136"


def verify(name,lock,edits):
    code = (HERE/(name+".lean")).read_text()
    outline,key = extract_locked_skeleton(code)
    assert key==lock and outline.count("<PROOF_SLOT:")==len(edits)
    for a,b in edits:
        changed = code.replace(a,b)
        assert changed!=code and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:900])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'"+name+"71.")==len(edits) and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify("Shift",LOCK,(("x+d","x-d"),("(1-a)","(1+a)"),("(k-1)","(k+1)"),
                         ("input : x=y","input : x=x"),("step=2","step=3"),
                         ("(2*t)%4","(3*t)%4"),("Int)%6=0","Int)%5=0")))
    verify("Inventory",INVENTORY,(("xs.sum=ys.sum","xs.sum=xs.sum"),("f x-b*x","f x+b*x"),
                                   ("(b-c)%2=1","(b-c)%2=0")))
