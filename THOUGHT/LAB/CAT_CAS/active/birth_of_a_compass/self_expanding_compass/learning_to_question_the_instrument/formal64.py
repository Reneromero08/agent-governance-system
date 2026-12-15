"""Bind the capacity interpretation and arithmetic statements to the Lean kernel.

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

LOCK = "a6e4b65e1ea87921db8d5137b056d949485e81893674c8885a573cc4a5b6fbb9"


def verify():
    src = (HERE/"Instrument.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==8,"statement")
    for left,right in (("o \u2264 4^k","o \u2264 5^k"),("i+j+o","i+j+2*o"),
                       ("cap b k := by","cap b (k+1) := by"),("4^n + 2^n","4^n + 3^n"),
                       ("2 * cap 0 n","3 * cap 0 n"),("8 * cap b n","7 * cap b n"),
                       ("cap 0 8 < 46080","cap 0 9 < 46080"),
                       ("4-d%4","3-d%4"),("d % 2 = 0","d % 2 = 1")):
        mutant = src.replace(left,right)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1300])
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Instrument64.")==8 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


if __name__=="__main__":
    verify()
