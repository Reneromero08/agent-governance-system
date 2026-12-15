"""Inline the exact binary module for a single FormalGen kernel check.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from source59 import HERE,require
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "9d3b0cd1ee55473b172e423cf290d38466b7a6b963ae985fde371dda3f4b51bb"


def check():
    core = (HERE/"Questions.lean").read_text()
    part = (HERE/"Colours.lean").read_text()
    require(part.count("import Questions")==1,"wrong module")
    src = part.replace("import Questions",core)
    skeleton,ref = extract_locked_skeleton(src)
    require(ref==LOCK and skeleton.count("<PROOF_SLOT:")==8,"statement drift")
    for a,b in (("\u2200 c, play","\u2203 c, play"),("ne : a \u2260 b","ne : a = b"),
                ("anchors a b p n","anchors a a p n")):
        bad = src.replace(a,b)
        require(bad!=src and not verify_repair_preserves_lock(skeleton,bad)[0],"mutant")
    result = certify_lean_source(src,original_locked_source=skeleton)
    print(result.status,result.certificate_sha256,result.compiler_output[-2250:],flush=True)
    require(result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Colours59.")==3 and
            result.compiler_output.count("'Questions59.")==5 and "sorry" not in result.compiler_output,
            str(result.audit_errors))


if __name__=="__main__":
    check()
