"""Check the sealed grades, opposing worlds, certificates and paired FormalGen equations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
import json
import subprocess
from bound235 import pins
from grade254 import load,check
from grade257 import summary
from regrade257 import invariant,intersect
from settle257 import final_boxes
from menu257 import teach
from hold257 import run as danger
from audit257 import run as independent
from joint257 import schedule
from instrument257 import repetitions
from limits257 import BASE,EPS
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits257"
NAMES = ("contrast257","debit257")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("disk center scale sumline splitError price combine fit midpoint obstruction centered contract tail constants walls radix".split())

SOURCE = tuple("""
PLAN257.md bank257.py bank257.json observer257.py collect257.py pilot257.json prices257.json
sealed257.json cosine257.py cosine257_0.json cosine257_1.json cosine257_2.json
narrow257.py narrow257_0.json narrow257_1.json narrow257_2.json
grade257.py grades257.json regrade257.py regrade257.json delegate257.json referee257.json
frame257.py frame257.json limits257.py limits257.json residual257.py residual257.json
instrument257.py instrument257.json outer257.py outer257.json joint257.py joint257.json
resolve257.py resolve257_0.json resolve257_1.json resolve257_2.json settle257.py settle257.json
menu257.py menu257.json menu256.py hold257.py hold257.json audit257.py audit257.json CompassSlice.lean verify257.py
atlas256.py bridge256.py thin256.py lower256.py cosine256.py cosine256_0.json cosine256_1.json
frontier255.py spacing255.py cube254.py grade254.py emit253.py transfer252.py grade252.py
refine252.py precision252.py curiosity251.py rerender251.py dense251.txt waves251.py
levels240.py sample242.py picard230.py even230.py grade230.py peel227.py theory194.py
verify188.py bound235.py
""".split())

def theorem():
    v = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in v,"Lean version")
    return proof("CompassSlice",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    prices = load("outer257.json")["rows"]
    for p in (3701,3853,4597,4621):
        for depth in (31,33):
            gain = ceil(F(prices[str(p)]["multiplier"]))
            noise = BASE/2**depth
            src = dict(delta=str(gain),shift=str(noise))
            mid = dict(response=str(gain*noise))
            end = dict(cap=str(gain*noise/2))
            k = prices[str(p)]["sizes"][str(depth)]
            need(2/F(k)+gain*noise/2<=EPS,"Rounded budget")
            result = pipe.certify_chain(IDS,initial_state=src)
            need(result["certified"] and result["equation_witness_verified"] and
                 result["scope"]=="equation_witness" and not result["opaque_laws"] and
                 not result["unresolved_conditions"] and not result["receipt_errors"],
                 result.get("reason","Witness"))
            need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Rational arithmetic")
            rows.append(dict(p=p,depth=depth,symbols=k,inputs=src,mid=mid,output=end,
                             point=result["point"]["certificate_sha256"],
                             lock=result["bound_certificate_sha256"]))
    return rows

def replay():
    def canonical(a):
        return json.loads(encoded(a))
    for name in SOURCE:
        if name.endswith(".json"):
            record = load(name)
            if "inputs" in record:
                check(record["inputs"])
    initial = load("grades257.json")
    refined = load("regrade257.json")
    for g in (initial,refined):
        need(canonical(summary(g["rows"]))==g["summary"],"Score")
    ref,chosen = intersect()
    need(chosen==refined["selected"] and all(r["truth"]==canonical(ref[r["id"]])
        for r in refined["rows"]),"Reference selection")
    need(invariant(initial["rows"],refined["rows"])==refined["audit"],"Changed grade")
    audit = load("audit257.json")
    audit.pop("inputs")
    need(audit==canonical(independent()),"Worlds")
    joint = load("joint257.json")
    outer = load("outer257.json")
    for b,turns in ((27,104),(31,113),(33,117)):
        need(repetitions(b)==turns,"Stopping rule")
    for depth,v in joint["trials"].items():
        _,expected = schedule(outer,int(depth))
        need(all(v[q]==a for q,a in expected.items()),"Code")
        need(len(v["observations"])==4 and all(r["pairs"]==307 and
             max(F(r["difference"]),F(r["worst"]))<=EPS for r in v["observations"]),"Demo")
    cal = load("settle257.json")
    end,subset = final_boxes()
    need(subset==cal["refined"] and all(r["truth"]==canonical(end[r["id"]]) for r in cal["rows"]),
         "Targeted boxes")
    need(invariant(refined["rows"],cal["rows"])==cal["audit"] and
         canonical(summary(cal["rows"]))==cal["summary"],"Retrospective boundary")
    sched = load("menu257.json")
    plan = teach(cal["rows"],load("pilot257.json")["tapes"])
    need(canonical(plan)==sched["schedule"] and len(sched["records"])==380,"Schedule")
    need(all(row["status"]=="safe" for row in plan["guard"]),"Unsafe guard")
    for v in plan["plans"].values():
        need(v["upper"]==v["lower"],"Price bracket open")
    need(plan["plans"]["0.3"]["upper"]==653910 and
         plan["plans"]["0.2"]["upper"]==721450,"Menu prices")
    need(all(t["frontier"]["exact"]==76 for t in cal["summary"].values()),"Depth")
    held = load("hold257.json")
    held.pop("inputs")
    need(canonical(danger())==held and [len(held["witnesses"][k]) for k in ("0.2","0.3")]==[2,9],
         "Held attacks")
    return initial,refined,joint,audit,cal,plan


def seal(replayed,mechanisms,direct,connection):
    initial,final,joint,audit,cal,plan = replayed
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
    blind = final["summary"]["0"]
    first = issue(0,dict(open_before=(initial["summary"]["0"]["adjust"]["safety"]["open"],3),
                         same_bids=(blind["adjust"]["score"]["pass"],380),
                         safe=(blind["adjust"]["safety"]["pass"],76),
                         cheaper=(blind["span"]["trial"]["random"]["bits"],721450),
                         errors=(blind["constant5"]["safety"]["miss"],2),
                         guarded=(plan["conservative"],732195),
                         recovered=(cal["summary"]["0"]["adjust"]["safety"]["pass"],76)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Frozen 76-level pilot test, conditional boxes, subsequent pricing and failures of transfer.")
    second = issue(1,dict(transfers=(len(connection),8),
                          pairs=(audit["counts"]["pairs"],219),
                          outer=(audit["counts"]["contrast"],233),
                          necessity=(load("limits257.json")["lower"],27),
                          sufficiency=(load("residual257.json")["worst"],27),
                          contrast=(load("outer257.json")["upper"],31),
                          bits=(joint["trials"]["33"]["bits"],1414)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Exact propagated radii and linked mean debits. Analytic stability and numerical implementations checked separately.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("16 Lean lemmas and eight exact price transfers, locked grades and all opposing worlds checked.")


if __name__=="__main__":
    run(mode())
