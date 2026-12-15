"""Check controller costs, grouped inversion and the directed residual certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
import subprocess
from atlas256 import classes,algebra,side
from phase256 import run as phase
from bridge256 import run as bridge
from menu256 import teach
from regrade256 import refine

from bound235 import pins
from grade256 import load,check,summary
from peel227 import HERE,need,encoded,mode,lock
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits256"
NAMES = ("movement256","charge256")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("interior pivot unique residual midpoint balanced factor outer decode mixing moment necessary obstruction radix".split())


SOURCE = tuple("""
PLAN256.md MENU256.md atlas256.py atlas256.json bridge256.py bridge256.json
collect256.py cool256.py cool256.json cosine256.py cosine256_0.json cosine256_1.json
delegate256.json grade256.py grades256.json long256.txt lower256.py lower256.json
menu256.py menu256.json observer256.py phase256.py phase256.json prices256.json
regrade256.py regrade256.json render256.py render256.json sealed256.json
sector256.py sector256.json spill256.py spill256.json short256.txt thin256.py thin256.json
TwoSlices.lean verify256.py frontier255.py grade255.py spacing255.py cosine255_0.json
cosine255_1.json cube254.py design254.py grade254.py coverage253.py emit253.py
grade252.py transfer252.py precision252.py curiosity251.py quiet251.py rerender251.py
waves251.py dense251.txt cosine252.py refine252.py even230.py peel227.py grade230.py
sample242.py levels240.py picard230.py theory194.py verify188.py bound235.py
""".split())

def theorem():
    v = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in v,"Lean version")
    return proof("TwoSlices",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for t in (F(1,2),F(1,272),F(25,305),F(5,4624)):
        a,b = t**4,t**5
        delta = a-b
        for shift in (F(3,50),F(2,25)):
            src = dict(delta=str(delta),shift=str(shift))
            mid = dict(response=str(delta*shift))
            cap = delta*shift/4
            end = dict(cap=str(cap))
            x = -(a+b)*shift/2
            need(x+a*shift==2*cap and x+b*shift==-2*cap and cap>0,"Common transcript")
            result = pipe.certify_chain(IDS,initial_state=src)
            need(result["certified"] and result["equation_witness_verified"] and
                 result["scope"]=="equation_witness" and not result["opaque_laws"] and
                 not result["unresolved_conditions"] and not result["receipt_errors"],
                 result.get("reason","Witness"))
            need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Rational arithmetic")
            rows.append(dict(t=str(t),inputs=src,mid=mid,output=end,displacement=str(x),
                             point=result["point"]["certificate_sha256"],
                             lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    for name in SOURCE:
        if name.endswith(".json"):
            record = load(name)
            if "inputs" in record:
                check(record["inputs"])
    initial,final,menu = (load(k+"256.json") for k in ("grades","regrade","menu"))
    need(refine()==[w["ref"] for w in final["rows"][:76]],"Reference drift")
    for g in (initial,final):
        need(json.loads(encoded(summary(g["rows"])))==g["totals"],"Score")
    plan = teach()
    need(json.loads(encoded(plan))==menu["rule"],"Price boundaries")
    need(all("tree" in v for v in plan["plans"].values()),"Unmet lower bound")
    for row in menu["records"]:
        for k,a in row["entries"].items():
            s,d = a
            t = row["results"][f"{s}.{d}"]
            need(t["status"]=="pass" and t["error"]<=30000000000,"Cost plan")
            if k!="0":
                need(menu["rule"]["plans"][k]["assigned"][row["id"]]==a,"Different policy")
    raw = load("atlas256.json")
    tab,totals = classes()
    need(json.loads(encoded(tab))==raw["rows"] and totals==raw["counts"],"Target class")
    need(algebra()==raw["log"] and json.loads(encoded(side(totals["difference"])))==raw["side"],
         "Support and code")
    for test,k in ((phase,"phase"),(bridge,"bridge")):
        record = load(k+"256.json")
        record.pop("inputs")
        need(json.loads(encoded(test()))==record,"Inversion at "+k)
    return initial,final,plan,raw


def seal(replayed,mechanisms,direct,connection):
    initial,final,plan,raw = replayed
    def issue(i,values,previous=None,**extra):
        tests = tuple(fg.NumericalTestSpec(k,"Replay "+k,lambda x=x:x,y,rel_tol=0)
                      for k,(x,y) in values.items())
        record = fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                                    upstream_receipt_hash=previous)
        cert = record["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Unverified test")
        return record
    blind = final["totals"]["thin"]
    first = issue(0,dict(quotes=(len(load("prices256.json")["rows"]),1520),
                         open_before=(initial["totals"]["thin"]["gap"]["safety"]["open"],4),
                         primary=(blind["switch"]["safety"]["pass"],73),
                         alternative=(blind["gap"]["safety"]["pass"],75),
                         after=(plan["coarse_safe"],76),
                         exact=(plan["plans"][4]["minimum"],128940)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Blind failure, subsequent calibrated menu and exact finite sensor model. No form existence claim.")
    demo = load("bridge256.json")
    second = issue(1,dict(transfers=(len(connection),8),
                          pairs=(demo["pairs"],73),differences=(demo["differences"],233),
                          pivots=(demo["grouped_operations"]["double"],19),
                          side=(raw["side"]["bits"],1414)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Local residual equations, exact grouped example and finite code. The full time-domain reconstruction is analytical.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("14 Lean theorems, eight transfers, blind result, calibrated costs and exact grouped example verified.")


if __name__=="__main__":
    run(mode())
