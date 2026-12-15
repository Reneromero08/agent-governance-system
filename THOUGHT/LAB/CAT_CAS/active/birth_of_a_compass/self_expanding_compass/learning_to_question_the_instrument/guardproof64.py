"""Check why disagreement with each surviving rival suffices.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from source64 import HERE,require
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "5acb6ccb1a0fb00495e57ef54e1980ada85818580553fb46adb6c76fabeb6576"


def verify():
    src = (HERE/"Guard.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==6,"statement")
    for left,right in (("1, true => 2","1, true => 1"),("run 2 xs","run 1 xs"),
                       ("errors xs \u2264 1","errors xs \u2264 2"),
                       ("errors (prefixes x) = 0","errors (prefixes x) = 1"),
                       ("0 < errors (suffixes x)","0 \u2264 errors (suffixes x)"),
                       ("768 *","384 *")):
        mutant = src.replace(left,right)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1300])
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Check64.")==6 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


if __name__=="__main__":
    verify()
