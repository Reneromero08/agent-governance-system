"""Check the finite observation law and replay the empirical results including the failed comparisons.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from copy import deepcopy
import json
import sys

from apparatus import HERE,digest,check
from observe_results import POLICY,LEARNING
from read_scores import main as compare
from challenge_traces import test
from exact_step import witness

sys.path.insert(0,str(HERE.parents[4]))
from CAT_CAS._lib.compass_pairs import verify_pair,checks
from FORMALGEN.formalgen import certify_mechanism_with_evidence
from FORMALGEN.formalgen.paired import check_pair

PINS = ("02ca7b298d39969521850ed3b9344b7cdb15bb06885b82d60519b6a522b5dfcf",
        "3da17d4af6b1a69c1a4bc955986d415a7fb9dd73dd7419ae3a834e47173316f9")
STUDY = "5273eb83bfa791be6a1843cc36168c971fa3d018f4727261543f12e19ccc9f86"
FILES = [HERE/(f+".mechanism.json") for f in ("condition_source","choose_continuation")]
IDS = ("condition_source:Inference.conserved","choose_continuation:Inference.policy")
THEOREMS = ["Inference."+s for s in ("unique","conserved","policy","redraw")]


def replay():
    compare("check",*PINS)
    check(digest((HERE/"scores.json").read_bytes())==STUDY,"Changed results")
    return witness(),test(*PINS),json.loads((HERE/"scores.json").read_bytes())["summary"]


def seal(results,mechanisms,direct,connection):
    exact,tests,summary = results
    chosen = exact["selected"]
    start = dict(states=len(chosen["hit"]["joint"]))
    middle = dict(mass=exact["mass"])
    end = dict(value=chosen["value"])
    for mech,a,b in zip(mechanisms,(start,middle),(middle,end),strict=True):
        check(dict(mech.object_map()[mech.entry_object].witness)==a and
              dict(mech.object_map()[mech.exit_object].witness)==b,"Incorrect witnesses")
    facts = dict(**start,**middle,action=chosen["action"],denominator=exact["total"])
    base = certify_mechanism_with_evidence(FILES[0],
        dict(metrics=facts,direct=direct,witness=exact,learning_sha256=LEARNING,learner_sha256=POLICY),
        numerical_tests=checks(facts,dict(states=3,mass=36868608,action=1,denominator=2322722304)))
    r = summary["stable"]
    metrics = dict(**end,**tests,n=r["n"],hits=r["learner"]["hits"],whole=r["learner"]["total"],
                   fixed=r["static"]["hits"],online=r["online"]["total"],greedy=r["greedy"]["hits"],
                   unrestricted=r["open"]["hits"],redraw=summary["redraw"]["uses_history"],
                   shock=summary["shock"]["learner"]["hits"])
    files = ("certify.py","raw_check.py","observe_results.py","read_scores.py","challenge_traces.py","exact_step.py")
    final = certify_mechanism_with_evidence(FILES[1],
        dict(metrics=metrics,bridge=connection,proof_sha256=direct["sha256"],inputs=list(PINS),
             scores_sha256=STUDY,verifier_sha256=digest((HERE/"certify.py").read_bytes()),
             source={f:digest((HERE/f).read_bytes()) for f in files}),
        upstream_receipt_hash=base["receipt"]["receipt_hash"],
        numerical_tests=checks(metrics,dict(value=3122359569,blind=8,rejections=16,actions=4480,
            forecasts=655360,strictly_informative_choices=12355,n=48,hits=309156,whole=475973,
            fixed=254760,online=514835,greedy=303962,unrestricted=309421,redraw=3,shock=46441)))
    for k,v in (("upstream_receipt_hash","0"*64),("mechanism_file",FILES[0].name),
                ("accepted",False),("lean_status","audited_skeleton_only")):
        broken = deepcopy([base,final])
        broken[1]["formalgen_certification"][k] = v
        try:
            check_pair(FILES,mechanisms,broken)
        except ValueError:
            continue
        raise ValueError("Accepted invalid receipt "+k)
    return base,final


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--write"]),"Unexpected command")
    audit = verify_pair(source=HERE/"Inference.lean",theorems=THEOREMS,files=FILES,
        proof_ids=IDS,names=("source","continuation"),replay=replay,seal=seal,
        encode=lambda v:(json.dumps(v,sort_keys=True,indent=2)+"\n").encode(),
        write=sys.argv[1:]==["--write"])
    print("Verified",audit["certified_chain_count"],"chain, four Lean results and four receipt rejections.")
