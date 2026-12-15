"""Seal precision transfers and check the analytical and archive certificates separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
import subprocess

from bound235 import pins
from grade255 import load,check,summary,references
from gradecool255 import summary as repair_summary
from judgefold255 import summary as alias_summary
from optimum255 import teach
from cover255 import replay as channel_check
from frontier255 import angles,E,TOL
from peaks255 import certify
from transfer252 import angle
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits255"
NAMES = ("scale255","distance255")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("sound channels odd notch tensor gain peak scaled pair cancel contrast spread blind average".split())
SOURCE = tuple("""
COOL_PLAN255.md FOLD_PLAN255.md PLAN255.md collect255.py cool255.json
cool255.py cosine255.py cosine255_0.json cosine255_1.json cover255.json
cover255.py delegate255.json design255.json edge255.txt fold255.json
fold255.py frontier255.json frontier255.py grade255.py gradecool255.json
gradecool255.py grades255.json judgefold255.json judgefold255.py observer255.py
optimum255.json optimum255.py peaks255.json peaks255.py prices255.json
render255.json render255.py route255.py sealed255.json selected255.txt
selector255.py spacing255.json spacing255.py tail255.json tail255.py
tickets255.json PeakGrid.lean verify255.py design254.py minimax254.py
cube254.py grade254.py guard254.py cosine254.py cosine254_0.json
cosine254_1.json transfer252.py precision252.py coverage253.py predict253.py
emit253.py repair253.py grade252.py grade251.py quiet251.py
curiosity251.py rerender251.py waves251.py dense251.txt cosine252.py
refine252.py even230.py peel227.py grade230.py sample242.py
levels240.py picard230.py theory194.py verify188.py
""".split())


def theorem():
    v = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in v,"Lean version")
    return proof("PeakGrid",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        c = r.lean_certification
        need(r.accepted and c["scope"]=="equation_witness" and
             c["point_status"]==c["status"]=="lean_kernel_verified","Scope")
    rows = []
    base = angles()
    for p,n in ((53,64),(61,64),(317,52),(733,4),(733,64)):
        row = base[p]
        b = row["depths"][n]
        c = 1/(2*abs(angle(row["z"],n)[0]))
        for d in sorted({b,max(0,b-1)}):
            a = E*p*p/2**d
            need((a*c<=TOL)==(b==d),"Depth boundary")
            src = dict(coefficient=str(a),conversion=str(c))
            mid = dict(radius=str(a*c))
            dst = dict(separation=str(2*a*c))
            out = pipe.certify_chain(IDS,initial_state=src)
            need(out["certified"] and out["equation_witness_verified"] and
                 out["scope"]=="equation_witness" and not out["opaque_laws"] and
                 not out["unresolved_conditions"] and not out["receipt_errors"],
                 out.get("reason","Witness"))
            need(out["chain_proof"]["exact_states"]==[src,mid,mid,dst],"Transfer")
            rows.append(dict(p=p,n=n,depth=d,inputs=src,mid=mid,output=dst,
                             point=out["point"]["certificate_sha256"],
                             lock=out["bound_certificate_sha256"]))
    return rows


def replay():
    for name in SOURCE:
        if name.endswith(".json"):
            record = load(name)
            if "inputs" in record:
                check(record["inputs"])
    base,repair,fold,optimal = (load(k+"255.json") for k in
                               ("grades","gradecool","judgefold","optimum"))
    need([r["ref"] for r in base["rows"][:76]]==references(),"Reference change")
    for e,f in ((base,summary),(repair,repair_summary),(fold,alias_summary)):
        need(json.loads(encoded(f(e["rows"])))==e["summary"],"Repeated score")
    plan = teach()
    need(json.loads(encoded(plan))==optimal["rule"],"Learned action drift")
    for r in optimal["records"]:
        s,d = plan["actions"][r["quote"]]
        need([s,d]==r["action"] and d==plan["minima"][r["level"]] and
             r["error"]<=30000000000,"Schedule contradiction")
    tab = channel_check()
    need(json.loads(encoded(tab))["table"]==load("cover255.json")["table"],"Channel derivation")
    for p,row in load("peaks255.json")["rows"].items():
        need(certify(int(p),row["sites"])==row,"Peak certificate")
    return base,repair,plan,tab


def seal(replayed,mechanisms,direct,connection):
    base,repair,plan,tab = replayed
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
    initial = base["summary"]["selected"]
    reroute = repair["summary"]
    first = issue(0,dict(prices=(len(load("prices255.json")["rows"]),1140),
                         guaranteed=(initial["safety"]["margin"]["pass"],74),
                         failures=(initial["clean"]["miss"],2),
                         revised=(reroute["3"]["all_pilots"]["pass"],76),
                         underpaid=(reroute["1"]["all_pilots"]["miss"],3),
                         exact=(plan["bits"],128940)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Blind grid choice at norm 53, failures and subsequent bounded two-action replay.")
    menu = load("frontier255.json")
    second = issue(1,dict(transfers=(len(connection),8),
                          targets=(len(menu["rows"]),73),obstruction=(len(tab["required"]),7),
                          four_max=(menu["portfolio"]["counts"][3]["covered"],72),
                          five_hits=(len(menu["portfolio"]["winners"]),17)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Rational price crossings, exact cover and two numerical quadratures. The general Fourier construction is analytical.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("14 Lean theorems, eight transfers, original prices and repaired control verified.")


if __name__=="__main__":
    run(mode())
