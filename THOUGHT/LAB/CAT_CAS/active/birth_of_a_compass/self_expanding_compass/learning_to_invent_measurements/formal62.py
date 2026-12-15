"""Check phase lifting with a fixed statement and rejected mutations.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from source62 import HERE,require
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "5cf7b415b9b879c59cff31c18a4397ffe123a87a5a10c7a81473d81ade574e13"


def verify():
    src = (HERE/"Phase.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==4,"statement")
    for a,b in (("x i % 2","x i % 3"),("x i / 2","x i / 4"),
                ("a % n = b % n","a % n = a % n"),("x i < 2^d","x i < 2^d + 1"),
                ("\u2192 low x = low y","\u2192 x = y")):
        mutant = src.replace(a,b)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1100])
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Phase62.")==4 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


if __name__=="__main__":
    verify()
