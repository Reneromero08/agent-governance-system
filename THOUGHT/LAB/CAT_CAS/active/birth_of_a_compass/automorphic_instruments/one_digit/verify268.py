"""Check interval results, transfer conditional integer bounds and audit custody.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE,need,encoded,mode
from theory194 import proof,find_lean_binary
import formalgen as fg
from formalgen.paired import verify_pair

ROOT=HERE.parent/"precision_limits268"
NAMES=("charge268","floor268")
IDS=tuple("primon_"+s for s in NAMES)
FILES=tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS=("charge","floor","excludes","forced","empty")
SOURCE=tuple("""
PLAN268.md RECHECK268.md CompassBoundary268.lean verify268.py delegate268.json
invert268.py invert268.json archive268.py archive268.json integral268.py integral268.json
binding268.py binding268.json glue268.py glue268.json
grade261.json cluster261.json worlds261.json pin266.json judge267.json off267.json
sample242.py scan239.json levels240.json levels241.json levels242.json
judge267.py sites262.py offer262.py double261.py posterior260.json posterior260.py
truth260.json boundary260.py bridge256.py atlas256.py frame257.py peel227.py
""".split())


def theorem():
    version=subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassBoundary268",LAWS)


def chain(mechanisms):
    pipe=fg.FormalGenPipeline()
    for m in mechanisms:
        r=pipe.register_mechanism(m)
        cert=r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows=[]
    for i,t in enumerate(load("integral268.json")["rows"],28):
        x=t["cost"]
        need(t["start"]==i and t["credit"]>=x+2 and t["remaining"]==t["credit"]-x-1,"Margin")
        src=dict(cost=x)
        mid=dict(allowance=x+1)
        end=dict(required=x+2)
        r=pipe.certify_chain(IDS,initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"]=="equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"],"Transfer")
        states=[{k:str(v) for k,v in z.items()} for z in (src,mid,mid,end)]
        need(r["chain_proof"]["exact_states"]==states,"Wrong charges")
        rows.append(dict(start=i,credit=t["credit"],initial=src,mid=mid,final=end,
                         point=r["point"]["certificate_sha256"],lock=r["bound_certificate_sha256"]))
    return rows


def replay():
    for stem in ("invert","integral","archive","binding","glue"):
        subprocess.run([sys.executable,"-B",stem+"268.py","--check"],cwd=HERE,check=True)
    return [load(stem+"268.json") for stem in ("invert","integral","archive","binding","glue")]


def seal(replayed,mechanisms,direct,connection):
    inv,test,arc,panel,glue=replayed
    def issue(i,values,previous=None,**extra):
        tests=tuple(fg.NumericalTestSpec(k,"Replay "+k,lambda x=x:x,y,rel_tol=0)
                    for k,(x,y) in values.items())
        out=fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                               upstream_receipt_hash=previous)
        cert=out["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Unverified test")
        return out
    s=inv["summary"]
    first=issue(0,dict(cells=(s["covered"],23),floor_gap=(test["least"],2210),
                       fixed=(s["fixed"],23),digits=(s["digits"],21),witnesses=(s["witnesses"],4),
                       shifted=(arc["diagnostic"]["shifted"]["fail_count"],75),
                       matched=(arc["diagnostic"]["matched"]["pass_count"],76),
                       reflected=(arc["mirror"]["absent"],405)),
                sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                proof=direct,scope="Conditional integer inequalities and assignment logic. Real analysis and input bounds are separate.")
    second=issue(1,dict(transfers=(len(connection),23),complete=(test["covered"],23),
                        choices=(glue["local"],32),whole=(glue["global_count"],1),
                        named=(glue["correct"],76),first=(panel["summary"][0]["isolated"],71),
                        final=(panel["summary"][-1]["isolated"],76),nearest=(panel["nearest"],76)),
                 first["receipt"]["receipt_hash"],transfers=connection,
                 scope="Two integer charges in each spectral interval. Independent interval checks and assignment enumeration are replayed in Python.")
    return first,second


if __name__=="__main__":
    create=mode()
    before=pins(*SOURCE)
    r=verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                  seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Five Lean lemmas. Two linked receipts. 23 exact transfers.")
