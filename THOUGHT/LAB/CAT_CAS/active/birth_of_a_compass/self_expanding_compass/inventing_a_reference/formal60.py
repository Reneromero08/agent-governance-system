"""FormalGen verification of probe order, uncertainty and visibility.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from source60 import HERE,require
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "bcc79b4b0a0a76f4332d776daa2859cd9f95ef3dd41a8727e40d53b9037a4533"


def verify():
    src = (HERE/"Reference.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==6,"changed skeleton")
    for a,b in (("read (pulled x)","read x"),("some m","none"),
                ("slot u = slot t","slot t = slot t"),("u < 3840","u < 3839")):
        mutant = src.replace(a,b)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1600],flush=True)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Reference60.")==6 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


if __name__=="__main__":
    verify()
