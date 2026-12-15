"""Replay the pure-line algebra, sealed grades and two exact FormalGen transfers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from fractions import Fraction as Q
import json

from bound235 import pins
from contrast251 import compare
from curiosity251 import cosine,learn,local
from grade251 import BOXES,grade
from peel227 import HERE,digest,encoded,mode,need
from theory194 import proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"odd_moments251"
NAMES = ("moments251","pair251")
IDS = tuple("picard_odd_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("numerator first second connected discriminant gain swap obstruction bit".split())
SOURCE = ("verify251.py","OddMoments.lean","PLAN251.md","QUIET_PLAN251.md","curiosity251.py",
          "quiet251.py","rerender251.py","waves251.py","grade251.py","contrast251.py",
          "observe251.py","waves251.json","observe251.json","grade251.json",
          "rerender251.json","contrast251.json","theory194.py","verify188.py")+BOXES


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        c = r.lean_certification
        need(r.accepted and c["scope"]=="equation_witness" and
             c["point_status"]==c["status"]=="lean_kernel_verified","Mechanism scope")
    rows = {}
    for n in (24,64):
        # A synthetic pair outside the interpolation grid, with nonzero
        # product. Use the actual angles, rather than assuming the fit.
        a,b = Q(3,2),Q(-1,2)
        c = cosine(n)
        f,g,_ = local(a,b,c)
        src = dict(linear=str(f),quadratic=str(g),cosine=str(c))
        out = pipe.certify_chain(IDS,initial_state=src)
        need(out["certified"] and out["equation_witness_verified"] and
             out["scope"]=="equation_witness" and not out["opaque_laws"] and
             not out["unresolved_conditions"] and not out["receipt_errors"],
             out.get("reason","Witness scope"))
        mid = dict(first_moment="1",second_moment="5/2")
        dst = dict(pair_product="-3/4",gap_squared="4")
        need(out["chain_proof"]["exact_states"]==[src,mid,mid,dst],"Exact transfer")
        rows[str(n)] = dict(inputs=src,mid=mid,output=dst,point=out["point"]["certificate_sha256"],
                            lock=out["bound_certificate_sha256"])
    return rows


def load(name):
    return json.loads((HERE/name).read_bytes())


def replay():
    # Test both orientations on extra rational data without interpolation.
    count = 0
    for n in range(4,129,4):
        c = cosine(n)
        fit = learn(n)
        for a,b in ((Q(3,2),Q(-1,2)),(Q(4,7),Q(5,11)),(Q(-2,3),Q(-1,9))):
            h = local(a,b,c)
            need(h==local(b,a,c),"Branch dependence")
            for i in (1,2):
                k,t,d = fit[i]
                need(k==i and h[k-1]==t*(a**i+b**i)+d,"Interpolation failed")
            need(h[0]==2*c*(a+b) and h[1]==(2*c*c-1)*(a*a+b*b-4)-1,"Moment law")
            count += 1
    w,p,g,r,t = [load(k+"251.json") for k in ("waves","observe","grade","rerender","contrast")]
    need(w["inputs"]==pins(*w["inputs"]) and g["inputs"]==pins(*g["inputs"])
         and r["inputs"]==pins(*r["inputs"]),"Changed source")
    sha = pins("waves251.json","observe251.json","grade251.json","rerender251.json")
    need(p["input"]==sha["waves251.json"] and g["forecast"]==sha["observe251.json"]
         and t["grade"]==sha["grade251.json"] and t["forecasts"]==sha["rerender251.json"],
         "Broken chain")
    refs = [ref for file in BOXES for ref in load(file)["rows"]]
    need(len(refs)==76,"Reference counts")
    old = [grade(i,row,p["rows"][i],p["rows"][(i+1)%76],w["rows"][i]["sign"])
           for i,row in enumerate(refs)]
    need(old==g["rows"] and compare(r["rows"],old)==t["table"],"Grade mismatch")
    return count,old,t["table"]


def seal(replayed,mechanisms,direct,connection):
    count,old,table = replayed
    def issue(i,expected,actual,previous=None,**extra):
        tests = tuple(fg.NumericalTestSpec(k,"Exact replay of "+k,lambda k=k:actual[k],v,rel_tol=0)
                      for k,v in expected.items())
        record = fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                                   upstream_receipt_hash=previous)
        cert = record["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Recorded count")
        return record
    first = issue(0,dict(exact_pairs=96,initial_pass=70,initial_wrong=2,initial_open=4),
                  dict(exact_pairs=count,**{"initial_"+name:sum(
                      x["scores"]["clean"]["all"]==label for x in old)
                      for name,label in (("pass","pass"),("wrong","miss"),("open","abstain"))}),
                  proof=direct,sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  scope="Formal local identities. The initial reserve was falsified.")
    q = table["64.4.0"]
    second = issue(1,dict(angles=2,signs=152,panels=8,rows=76),
                   dict(angles=len(connection),signs=sum(sum(x["sign"]) for x in old),
                        panels=len(table),rows=len(q["clean"]["rows"])),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   decisions={k:v["summary"] for k,v in q.items()},
                   scope="Exact transfers on rational inputs and finite scores only. No infinite error bound.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    result = verify_pair(ROOT,NAMES,FILES,proof=lambda:proof("OddMoments",LAWS),bridge=chain,
                         replay=replay,seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and result["evidence_custody"]["resolved_upstream"]==1,"Snapshot")
    print("Nine laws, two equation witnesses, 96 synthetic pairs and two linked receipts verified.")


if __name__=="__main__":
    run(mode())
