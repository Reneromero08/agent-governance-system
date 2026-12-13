"""Verify that total bills of certified jobs cannot refine the surviving family under a shared minimum.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service
"""
import sys

from service_stream import PARENT,ROOT,check,ident,reopen,stream
from audit_extension import TreeMeter
from edit_memory import (certify_lean_source,digest,extract_locked_skeleton,open_record,pack,
                         verify_repair_preserves_lock)

FAMILIES = "8fd3a626bde04a9a0371ac3b870006aa6e0127cfc40f08e436990742ca593d01"
PROOF = "8aa01a0bf96480b9cf903aa98eafbd53511d6d09815684be7b4d04bf5fb83203"


def certify():
    source = (ROOT/"Certainty.lean").read_text()
    skeleton,key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4
          and verify_repair_preserves_lock(skeleton,source)[0],"Changed statements")
    vote = certify_lean_source(source,original_locked_source=skeleton)
    reports = [f"'Certainty.{k}' does not depend on any axioms" for k in ("sameBill","noStrictGain")]
    reports += [f"'Certainty.{k}' depends on axioms: [propext, Quot.sound]"
                for k in ("noPriceZero","splitTime")]
    check(vote.status=="lean_kernel_verified" and vote.passed and
          vote.certificate_sha256==PROOF and vote.lock_sha256==key and
          vote.compiler_output.splitlines()==reports,"Proof failure "+vote.compiler_output[:240])
    return dict(proof=PROOF,lock=key,status=vote.status,reports=reports)


def audit(meter,record,affine):
    jobs = stream(record["seed"],meter.r,affine)
    check(ident(jobs)==record["tasks"],"Changed service")
    allowed = []
    informative = unsafe = prior_zero = 0
    for i,(kind,task) in enumerate(jobs):
        prices = meter.read(task)
        floor = min(prices)
        # Check the unconstrained optimum and all shifts starting
        # from full uncertainty. Refusal buys no observation.
        uniform = len(set(prices))==1
        for s in range(meter.n):
            check(min(prices[s^k] for k in range(meter.n))==floor,"Different minima")
        check(any(all(prices[s^k]==floor for s in range(meter.n))
                  for k in range(meter.n))==uniform,"Incorrect refusal")
        if uniform:
            allowed.append(i)
        for mode,arm in record["arms"].items():
            for live,k,cert,replies in arm["history"][i]:
                if cert:
                    check({prices[s^k] for s in live}=={floor},"Variable certified price")
                if mode!="ties":
                    continue
                if not cert:
                    unsafe += len(live)
                # Distinguish a flat current price from a flat
                # *difference* against an earlier uncertified job.
                if len({prices[s^k] for s in live})>1:
                    informative += len(live)
                if cert and len(replies)>1:
                    prior_zero += len(live)
    return dict(seed=record["seed"],universal=allowed,uncertified=unsafe,
                informative=informative,flat_after_earlier_job=prior_zero)


def run(write):
    reopen(PARENT)
    data = open_record((ROOT/"families.holo").read_bytes(),FAMILIES,"compass.passive_placement.v1")
    check(data["parent"]==PARENT,"Broken lineage")
    meter = TreeMeter(3)
    rows = [audit(meter,x,False) for x in data["runs"]]
    flat = audit(meter,data["control"],True)
    result = dict(allowed=sum(len(x["universal"]) for x in rows),
                  total=len(rows)*12,negative=len(flat["universal"]),
                  price_contrast=sum(x["informative"] for x in rows),
                  late_reference=sum(x["flat_after_earlier_job"] for x in rows))
    print(result,flush=True)
    out = pack(dict(families=FAMILIES,proof=certify(),runs=rows,control=flat,summary=result,
                    code=digest((ROOT/"certainty_check.py").read_bytes())))+b"\n"
    path = ROOT/"certainty.json"
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(out)
    check(out==path.read_bytes(),"Evidence changed")
    print(path.name,digest(out),flush=True)


if __name__=="__main__":
    check(sys.argv[1:] in (["record"],["check"]),"Use record or check")
    run(sys.argv[1]=="record")
