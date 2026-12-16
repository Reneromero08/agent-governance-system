"""Pin Reader 72's import and lock both proof skeletons in a single Lean job.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from pathlib import Path
from hashlib import sha256
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

PARENT = "bd7dcc1fb25172ae8bb68151f9b5a7661ed3283a88ecb7f054eb9b1436028a50"
KEY = "8410449cc51c15c0dc29b918626378b6d926bd2652507acbf257e20ab7844080"


def verify():
    prev = (HERE.parent/"choosing_which_symmetry_to_keep"/"Lines.lean").read_bytes()
    assert sha256(prev).hexdigest()==PARENT
    part = (HERE/"Transfer.lean").read_text()
    assert part.count("import Lines")==1
    code = part.replace("import Lines",prev.decode())
    outline,key = extract_locked_skeleton(code)
    assert key==KEY and outline.count("<PROOF_SLOT:")==11
    edits = (("k*m+i+1","k*m+i+2"),("x)) = k :=","x)) = k+1 :="),
             ("d*x)","d+x)"),("agreements q a b = Int.gcd (a-b)",
                                  "agreements q a b = Int.gcd (a+b)"),
             ("(g (s i)) (g (s j))) :", "(g (s i)) (g (s i))) :"))
    for a,b in edits:
        changed = part.replace(a,b,1)
        assert changed!=part and not verify_repair_preserves_lock(
            outline,changed.replace("import Lines",prev.decode()))[0],a
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:1300])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Transfer73.")==5 and
            result.compiler_output.count("'Lines72.")==6 and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
