"""Bind live Lean checks to an exact switch witness and the two arms of the paid decision.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from copy import deepcopy
import json
import sys

from run import TRAINED,READER,TRIALS
from records import ROOT,check,read,sources,digest,WEIGHTS,ANCESTOR
from read_transfer import main as verify_results
from expiry import witness
from CAT_CAS._lib.compass_pairs import verify_pair,checks
from FORMALGEN.formalgen import certify_mechanism_with_evidence
from FORMALGEN.formalgen.paired import check_pair

FILES = [ROOT/(f+".mechanism.json") for f in ("shadow_score","expire_evidence")]
IDS = ("shadow_score:Revision.difference","expire_evidence:Revision.forget")
THEOREMS = ["Revision."+s for s in ("account","past","forget","difference")]
STUDY = "d1dd94d63751c74ca2ec89252abaa1eac51194c6d855c14291ffdea0ff4f8db1"


def replay():
    result = verify_results("check",*TRIALS)
    check(digest((ROOT/"scores.json").read_bytes())==STUDY,"Scores changed")
    checkpoint = read("revision.holo",READER,WEIGHTS)
    check(checkpoint["ancestor"]==ANCESTOR and checkpoint["experience"]==TRAINED and
          result["model"]==READER,"Stale lineage")
    return result,witness(TRAINED),checkpoint["proof"]["kernel"]


def seal(results,mechanisms,direct,connection):
    result,example,earlier = results
    check(earlier==direct,"Changed proof or dependencies")
    a,b,c = ({k:example[k]} for k in ("temporal","delta","updated"))
    for mech,x,y in zip(mechanisms,(a,b),(b,c),strict=True):
        check(dict(mech.object_map()[mech.entry_object].witness)==x and
              dict(mech.object_map()[mech.exit_object].witness)==y,"Wrong proof boundary")
    selection = result["study"]["selection"]
    facts = dict(**a,**b,width=example["width"],outcome=example["outcome"],
        time=example["time"],constant=example["constant"],training=result["study"]["purchases"],
        predictions=result["training_checks"]["forecasts"],gain=selection["gain"],
        shorter=selection["old_duration"]-selection["new_duration"])
    base = certify_mechanism_with_evidence(FILES[0],
        dict(metrics=facts,direct=direct,example=example,learning_sha256=TRAINED,reader_sha256=READER),
        numerical_tests=checks(facts,dict(temporal=238,delta=7632,width=256,outcome=1,time=11625,
            constant=166,training=2785760,predictions=211424,gain=24689,shorter=5022)))
    primary = result["groups"]["primary"]
    arms = primary["arms"]
    facts = dict(**c,**result["checks"],n=primary["n"],visits=primary["visits"],
                 rejection=-sum(result["study"]["decision"]["validation"]),
                 **{k:item["hits"] for k,item in arms.items()})
    files = ("verify_revision.py","run.py","read_transfer.py","trust_audit.py","receipt_audit.py","expiry.py")
    final = certify_mechanism_with_evidence(FILES[1],
        dict(metrics=facts,bridge=connection,proof_sha256=direct["sha256"],inputs=TRIALS,
             scores_sha256=STUDY,verifier_sha256=digest((ROOT/"verify_revision.py").read_bytes()),
             source=sources(*files)),upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(facts,dict(updated=31638,forecasts=2325664,decisions=13200,attacks=16,
            n=72,visits=9369782640,rejection=361,duration=786744,fixed=612147,immediate=775183,
            online=754861,parent=711064,proposed=786557,short=778632,stay=706701,trust=711192)))
    for field,value in (("mechanism_file",FILES[0].name),("accepted",False),
                        ("upstream_receipt_hash","0"*64),("lean_status","audited_skeleton_only")):
        altered = deepcopy([base,final])
        altered[1]["formalgen_certification"][field] = value
        try:
            check_pair(FILES,mechanisms,altered)
        except ValueError:
            continue
        raise ValueError("Accepted altered receipt "+field)
    return base,final


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--write"]),"Unexpected command")
    report = verify_pair(source=ROOT/"Revision.lean",theorems=THEOREMS,files=FILES,proof_ids=IDS,
        names=("difference","expiry"),replay=replay,seal=seal,
        encode=lambda v:(json.dumps(v,sort_keys=True,indent=2)+"\n").encode(),write=sys.argv[1:]==["--write"])
    print("Verified",report["certified_chain_count"],"chain, four Lean statements and four receipt rejections.")
