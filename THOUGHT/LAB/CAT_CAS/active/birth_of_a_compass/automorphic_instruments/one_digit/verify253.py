"""Bind the blind falsification, algebraic transport, and the subsequent replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify253.py --check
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
from grade253 import load,check,summarize,references
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
from coverage253 import replay as check_coverage
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"pilot_precision253"
NAMES = ("local253","offset253")
IDS = tuple("picard_pilot_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("pilot transport secant scale row base budget reserve sharp nested".split())
SOURCE = ("PLAN253.md","predict253.py","emit253.py","budgets253.json","forecasts253.json",
          "cosine253.py","cosine253_0.json","cosine253_1.json","grade253.py","cube253.py",
          "grades253.json","envelope253.py","envelope253.json","repair253.py","repair253.json",
          "coverage253.py","coverage253.json","PilotBounds.lean","verify253.py","delegate253.json",
          "earlier_cosine252.json","later_cosine252.json","grade252.py","dense251.txt","transfer252.py",
          "precision252.py","quiet251.py","curiosity251.py","cosine252.py","refine252.py","even230.py",
          "peel227.py","grade230.py","sample242.py","theory194.py","verify188.py")


def theorem():
    v = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in v,"Lean version")
    return proof("PilotBounds",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        c = r.lean_certification
        need(r.accepted and c["scope"]=="equation_witness" and
             c["point_status"]==c["status"]=="lean_kernel_verified","Scope")
    rows = []
    for s,a,u,v in ((F(1,2),F(1,4),F(1,8),F(-1,4)),
                    (F(-4,7),F(-1,9),F(-2,13),F(1,11)),
                    (F(3,2),F(1,7),F(-2,9),F(-3,8))):
        src = dict(pilot_sum=str(s),center_offset=str(a),delta_sum=str(u),delta_square=str(v))
        mid = dict(local_change=str(2*v-2*s*u-u*u),cross_term=str(2*a*u))
        dst = dict(fresh_change=str(2*v-(s+a+u)**2+(s+a)**2))
        out = pipe.certify_chain(IDS,initial_state=src)
        need(out["certified"] and out["equation_witness_verified"] and
             out["scope"]=="equation_witness" and not out["opaque_laws"] and
             not out["unresolved_conditions"] and not out["receipt_errors"],
             out.get("reason","Witness"))
        need(out["chain_proof"]["exact_states"]==[src,mid,mid,dst],"Transfer")
        rows.append(dict(inputs=src,mid=mid,output=dst,point=out["point"]["certificate_sha256"],
                         lock=out["bound_certificate_sha256"]))
    return rows


def replay():
    for n in ("forecasts","grades","envelope","repair","coverage"):
        check(load(n+"253.json")["inputs"])
    base,fix = (load(k+"253.json") for k in ("grades","repair"))
    refs = references()
    for v in (base,fix):
        need([r["reference"] for r in v["rows"]]==refs,"Reference switch")
        # JSON object keys in fixed-depth tables are strings.
        need(json.loads(encoded(summarize(v["rows"])))==v["summary"],"Summary replay")
    for a,b in zip(base["rows"],fix["rows"],strict=True):
        for j in a["pilots"]:
            for k in ("primary","raw","transport"):
                first,last = a["pilots"][j][k],b["pilots"][j][k]
                need(all(first[key]==last[key] for key in ("depth","readings","bits")),"Changing budget")
    coverage = check_coverage()
    need(coverage==load("coverage253.json")["rows"],"All-pilot bounds")
    for r in fix["rows"]:
        c = r["cost"]
        need(c["lower"]==c["upper"] and c["tiers"][-1]["state"]=="pass" and
             (not c["lower"] or c["tiers"][-2]["witness"]["lower"]>30000000000),
             "Incomplete minimum")
    return base,fix,coverage


def seal(replayed,mechanisms,direct,connection):
    base,fix,coverage = replayed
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
    t,z = base["summary"],fix["summary"]
    def covered(arm):
        return sum(r["status"][arm]["repaired"]=="pass" for r in coverage)
    first = issue(0,dict(pilots=(len(load("budgets253.json")["rows"]),380),
                         original_clean=(t["clean"]["pass"],51),
                         original_robust=(t["trials"]["random"]["primary"]["robust"]["pass"],31),
                         reserve_failures=(len(t["reserve_breaks"]),60)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Negative result for the frozen pilot, numerical Picard model.")
    second = issue(1,dict(transfers=(len(connection),3),minimum=(z["minimum"],11),
                          repaired_primary=(covered("primary"),75),
                          repaired_transport=(covered("transport"),76)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Retrospective sum filter, original purchases. Lean checks conditional identities only.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("10 conditional lemmas, 3 transfers, both outcomes and all-pilot check verified.")


if __name__=="__main__":
    run(mode())
