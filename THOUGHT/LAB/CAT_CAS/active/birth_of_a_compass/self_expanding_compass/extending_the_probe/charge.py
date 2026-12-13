"""Check the effects of the extra literal and bound any gain before buying calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
import json

from edit_memory import (ROOT,certify_lean_source,check,cli,digest,extract_locked_skeleton,
                         save,verify_repair_preserves_lock)

PROOF = "f127b9b83eb21fcd432b9a4306c022bf3896e32b71e222e86215abf56d70ec44"


def certify():
    source = (ROOT/"Economy.lean").read_text()
    skeleton,key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4
          and verify_repair_preserves_lock(skeleton,source)[0],"Changed statements")
    vote = certify_lean_source(source,original_locked_source=skeleton)
    reports = ["'Economy.suppress' depends on axioms: [propext]",
               "'Economy.readLower' does not depend on any axioms",
               "'Economy.billDigits' depends on axioms: [propext, Classical.choice, Quot.sound]",
               "'Economy.priceBarrier' depends on axioms: [propext, Quot.sound]"]
    check(vote.status=="lean_kernel_verified" and vote.passed and
          vote.certificate_sha256==PROOF and vote.lock_sha256==key and
          vote.compiler_output.splitlines()==reports,"Proof failure "+vote.compiler_output[:240])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def evaluate(write,pin):
    raw = (ROOT/"scores.json").read_bytes()
    check(digest(raw)==pin,"Unpinned scores")
    rows = []
    for study in json.loads(raw)["results"]:
        n = study["n"]
        base = study["calibration"]["base"]
        width = 4*study["bound"]["pairs"]
        high = study["upper"]
        arms = study["arms"]
        check(study["full"]==base+width and high["worst_excess"]<=width,"Unsupported width")
        horizon = 12
        check(high["blind_excess"]<=n*horizon*width and horizon*width<base,"No barrier")
        def cost(name):
            return (arms[name]["paid"]+study["calibration"]["paid"])/n
        rows.append(dict(rank=study["rank"],base=base,width=width,upper=horizon*width,
                         minimum_jobs=(base+width-1)//width,
                         four_bill_minimum=(4*base+width-1)//width,
                         avg_saving=high["blind_excess"]/n,active=cost("active"),
                         old=cost("parent_full")))
    print("Calibration barrier",rows,flush=True)
    save("economy.json",dict(scores=pin,source=digest((ROOT/"charge.py").read_bytes()),
                              costs=rows,certificate=certify()),write)


if __name__=="__main__":
    evaluate(*cli(1))
