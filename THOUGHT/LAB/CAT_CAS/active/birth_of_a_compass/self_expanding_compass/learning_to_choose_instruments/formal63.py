"""Bind six discrete symmetry statements to kernel checks and reject statement changes.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from source63 import HERE,require
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "b102b499eb7967c5625ec5c9e48bdd2442249b6f3b5708b3997031cb30791f65"


def verify():
    src = (HERE/"Reference.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==6,"statement")
    for a,b in (("hb : b % 2 = 1","hb : b % 2 = 0"),("x \u2260 y","x = y"),
                ("(3-a)","(2-a)"),("gap x + 2","gap x + 4"),("4*d + 15","4*d + 16"),
                ("4*(4-c)","4*(5-c)"),("k % 4 = l % 4","k % 2 = l % 2")):
        mutant = src.replace(a,b)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    result = certify_lean_source(src,original_locked_source=skeleton)
    print(result.status,result.certificate_sha256,result.compiler_output[:1100])
    require(result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Reference63.")==6 and "sorry" not in result.compiler_output,
            str(result.audit_errors))


if __name__=="__main__":
    verify()
