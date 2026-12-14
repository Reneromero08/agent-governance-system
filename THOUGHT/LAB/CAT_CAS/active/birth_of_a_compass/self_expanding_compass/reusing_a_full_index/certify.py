"""Bind the full scan price to a conditional minimum and the measured results of the sealed cohorts.

FRAME: readout
OFF-FRAME: scalar verification of frozen search and storage certificates
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from copy import deepcopy
import json
from math import comb
import sys

from assess import HERE,INPUTS,POLICY,check,digest,encode,load_cohort,score
from adversarial import small,train,corrupt
from ground_truth import bills

sys.path.insert(0,str(HERE.parents[4]))
from CAT_CAS._lib.compass_pairs import checks,verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence
from FORMALGEN.formalgen.paired import check_pair


NAMES = ("batches","minimum")
FILES = [HERE/"index_batches.mechanism.json",HERE/"certify_batches.mechanism.json"]
IDS = ("index_batches:Batches.charge","certify_batches:Batches.minimal")
THEOREMS = ["Batches."+key for key in ("charge","cover","exclude","minimal")]
STUDY = "32f9972bf5beb60166ab90763a3856fc3ede513b22c4477bdd11671a8914fcb2"


def evaluate():
    check(digest(HERE/"scores.json")==STUDY,"Results drift")
    data = load_cohort(0)
    retained = data["retention"]
    check(retained==load_cohort(1)["retention"],"Different cold recovery")
    case = retained["forced"]
    # Derive the forced solution independently from physical coverage.
    words = [1<<j for j in range(50)]+[1<<(8+j%42) for j in range(48)]
    words += [3<<(2*j) for j in range(4)]
    check(len(words)==102 and all(v.bit_count()<=1 for v in words[:-4]) and
          sum(words[-4:])==255 and case["expected"]==15<<98 and case["initial"]==255,
          "Different late control")
    parent = dict(path="prefix",write=1,scan=2,reach=3,build=102,price=5355)
    bills(102,50,dict(budget=65536,slots=4096,previous=parent,arms=case["results"]),8,4,words,255)
    x = comb(len(words),2)
    final = case["results"]["learned"]
    op = final["plan"]["operations"][3]
    check(op==[x+((x+4095)//4096)*x,2,2] and final["mask"]==case["expected"]
          and case["results"]["parent"]["mask"] is None,"Failed late control")
    return (dict(rows=x,bill=op[0],batches=final["log"][-1][1],used=final["log"][-1][0],
                total=final["visits"],peak=final["peak"],cost=final["mask"].bit_count(),
                forced=retained["tests"]["forced_wrap"],cuts=retained["tests"]["cuts"],
                train=train(),small=small(),rejected=corrupt(data)),score())


def attacks(mechanisms,records):
    check_pair(FILES,mechanisms,records)
    for k,v in (("upstream_receipt_hash","0"*64),("mechanism_file",FILES[0].name),
                ("accepted",False),("lean_status","audited_skeleton_only")):
        broken = deepcopy(records)
        broken[1]["formalgen_certification"][k] = v
        try:
            check_pair(FILES,mechanisms,broken)
        except ValueError:
            continue
        raise ValueError("Accepted invalid receipt "+k)


def seal(results,mechanisms,direct,connection):
    facts,summary = results
    start,mid,end = (dict(rows=facts["rows"]),dict(bill=facts["bill"]),dict(cost=facts["cost"]))
    for mech,a,b in zip(mechanisms,(start,mid),(mid,end),strict=True):
        check(dict(mech.object_map()[mech.entry_object].witness)==a and
              dict(mech.object_map()[mech.exit_object].witness)==b,"Mismatched proof interface")
    base = certify_mechanism_with_evidence(FILES[0],
        dict(metrics=facts,direct=direct,policy_sha256=POLICY,transfers=list(INPUTS)),
        numerical_tests=checks(facts,dict(rows=5151,bill=15453,batches=2,used=15448,
            total=21007,peak=4096,cost=4,forced=240,cuts=17868,train=4,small=23211,rejected=9)))
    pop = summary["curves"]["4096"]
    metrics = dict(**end,n=pop["n"],parent=pop["parent"]["done"],learned=pop["learned"]["done"],
                   fixed=pop["fixed"]["done"],once=pop["once"]["done"],direct=pop["direct"]["done"],
                   losses=summary["all"]["vs_parent"]["losses"],won=pop["vs_parent"]["wins"],
                   repeated=pop["vs_parent"]["wins_with_repeats"],total=summary["all"]["learned"]["done"],
                   extra=sum(summary["missing"].values()),recovered=summary["expanded"]["learned"])
    files = ("certify.py","assess.py","adversarial.py","ground_truth.py","measure.py")
    evidence = dict(metrics=metrics,bridge=connection,proof_sha256=direct["sha256"],
                    scores_sha256=STUDY,verifier_sha256=digest(HERE/"certify.py"),
                    source={f:digest(HERE/f) for f in files})
    final = certify_mechanism_with_evidence(FILES[1],evidence,
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics,dict(cost=4,n=144,parent=105,learned=119,fixed=119,once=105,
            direct=62,losses=0,won=14,repeated=4,total=181,extra=25,recovered=1)))
    attacks(mechanisms,[base,final])
    return base,final


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--write"]),"Unexpected command")
    audit = verify_pair(source=HERE/"Batches.lean",theorems=THEOREMS,files=FILES,
                        proof_ids=IDS,names=NAMES,replay=evaluate,seal=seal,encode=encode,
                        write=sys.argv[1:]==["--write"])
    print("Verified",audit["certified_chain_count"],"chain, four Lean results and four rejection tests.")
