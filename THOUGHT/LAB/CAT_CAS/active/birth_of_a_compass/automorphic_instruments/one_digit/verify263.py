"""Check gain cancellation and exact transfers for the universal contour price.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
import subprocess
from bound235 import pins
from grade254 import load,check
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits263"
NAMES = ("ninth263","fifth263")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("offset neutral necessary split pullback divided ninth fifth price choose direction midpoint amplification remainder transcript".split())
SOURCE = tuple("""
PLAN263.md GAIN263.md TILT263.md delegate263.json replay263.py verify263.py CompassGain.lean
grid263.py signed263.py coarse263.py coarse263.json fine263.py fine263.json grade263.py grade263.json
gain263.py gain263.json opt263.py opt263.json challenge263.py challenge263.json
tilt263.py tilt263.json check263.py check263.json
pack262.py pack262.json pilot262.py pilot262.json disk262.py scout262.py scout262.json
centroid262.py centroid262.json fine262.py fine262.json grade262.py sites262.py CompassSites.lean
offer262.py fan262.py coherent262.py cut262.py cut262.json rays262.json
stimulus260.py stimulus260.json posterior260.py posterior260.json contour260.py
truth260.py truth260.json grade260.py search261.py prices261.py worlds261.py
grade261.py grade261.json double261.py double261.json frame257.py atlas256.py
grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return dict(gain=proof("CompassGain",LAWS),
                sites=proof("CompassSites",tuple("priced estimator feasible removal indistinguishable required".split())))


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for h in (F(9,1000),F(2585637965,10**12),F(2574809058,10**12)):
        src = dict(ratio=str(h))
        mid = dict(amplified=str(h/9))
        end = dict(extra=str(h/45))
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact response")
        rows.append(dict(ratio=str(h),initial=src,mid=mid,extra=end,
                         point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    import json
    from check263 import run
    from challenge263 import packet,replay as evaluate
    for name in SOURCE:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    test = load("check263.json")
    test.pop("inputs")
    need(test==json.loads(encoded(run())),"Repair")
    common = load("challenge263.json")["arms"]
    opts = load("opt263.json")["arms"]
    for a,c,t in zip(load("gain263.json")["arms"],opts,common,strict=True):
        y,w,bill = packet(c,a["quotes"])
        p,u = evaluate(y,w)
        need(p==t["certificate"] and u==t["uniform"] and bill==t["cost"],"Sparse replay")
        need(u["ratio"]<=10**11 and 45*u["extra"]<=p["outer"]+45,"One tenth")
    return test["summary"],load("grade263.json"),common,opts


def seal(replayed,mechanisms,direct,connection):
    test,grade,common,depth = replayed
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
    first = issue(0,dict(transfers=(len(connection),3),directions=(test["ray_checks"],1024),
                         legacy=(test["before"],415),after=(test["after"],417),
                         readings=(test["new_readings"],0),initial=(grade["totals"][0]["checked"],411),
                         refined=(grade["policies"][0]["refined"],42)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Equation witnesses. The separate signed and complex analytic bounds require interval replay.")
    second = issue(1,dict(repriced=(common[0]["summary"]["sites"],308),
                          universal=(common[0]["summary"]["uniform"],114807184),
                          counterexample=(common[1]["summary"]["floor"],60333248),
                          axis=(depth[1]["optima"]["required"],656),
                          control=(depth[0]["optima"]["required"],363)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="One-fifth circle only. The witness concerns arithmetic given a boundary ratio, independent of the analytic derivation.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("15 new and 6 reused Lean lemmas. Three exact contour transfers. Two linked receipts.")
