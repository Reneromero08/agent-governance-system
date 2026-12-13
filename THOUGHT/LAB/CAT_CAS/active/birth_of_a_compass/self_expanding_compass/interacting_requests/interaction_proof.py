"""Check conditional probe inference and finite partner arithmetic with a locked Lean skeleton.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B test_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
"""
import sys
from infer_rule import ROOT,check,save,sha256
from pilot_effects import previous
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "8f3ca37edb82619bdd8a84257993254950dc22ab4a6c672f73268a1944886765"


def verify():
    source = (ROOT/"Interaction.lean").read_text()
    frozen,key = extract_locked_skeleton(source)
    check(sha256(source.encode()).hexdigest()==PROOF and frozen.count("PROOF_SLOT:")==3
          and verify_repair_preserves_lock(frozen,source)[0],"Statement drift")
    vote = certify_lean_source(source,original_locked_source=frozen)
    reports = ["'Interaction.reciprocal' depends on axioms: [propext, Quot.sound]",
               "'Interaction.sameForm' depends on axioms: [propext, Quot.sound]",
               "'Interaction.probe' depends on axioms: [propext]"]
    check(vote.status=="lean_kernel_verified" and vote.passed and vote.lock_sha256==key
          and vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          vote.status+" "+vote.compiler_output[:360])
    return dict(lock=key,certificate=PROOF,status=vote.status,output=reports)


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Use check or record")
    save("proof.json",verify(),sys.argv[1]=="record")
