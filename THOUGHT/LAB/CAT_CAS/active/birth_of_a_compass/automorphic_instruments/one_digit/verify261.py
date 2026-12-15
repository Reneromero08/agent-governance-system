"""Verify exact transfers from root tolerance to prime displacement in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify261.py --check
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

ROOT = HERE.parent/"precision_limits261"
NAMES = ("radius261","shift261")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("square shift turn pair constants overlap cross matching slack reserve bits".split())
SOURCE = tuple("""
PLAN261.md CLUSTERPLAN261.md prices261.py prices261.json budget261.json search261.py
locate261.py locate261.json grade261.py grade261.json double261.py double261.json
cluster261.py cluster261.json worlds261.py worlds261.json resolution261.py resolution261.json
test261.py test261.json replay261.py verify261.py CompassResolve.lean delegate261.json
stimulus260.py stimulus260.json posterior260.py posterior260.json contour260.py
tight260.py tight260.json local260.py truth260.py truth260.json grade260.py
boundary260.py margin260.py major259.py observer259.py joint259.py thin258.py thin258.json
frame257.py atlas256.py bridge256.py grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassResolve",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for h in (F(3,1000),F(1,1000),F(1,10000)):
        src = dict(radius=str(h))
        mid = dict(square=str(h*h))
        end = dict(shift=str(h*h*200/21))
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact response")
        rows.append(dict(radius=str(h),initial=src,mid=mid,shift=end,
                         point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    import json
    from test261 import run
    from worlds261 import run as worlds
    from resolution261 import run as bounds
    for f in SOURCE:
        if f.endswith(".json"):
            inputs = load(f).get("inputs",{})
            if f=="prices261.json":
                # The rejected result is bound to its own historical
                # implementation. The corrected budget replays the error.
                from peel227 import digest
                tag = "9b5874058418c021382c5287d3f3a694774b15fc"
                old = subprocess.check_output(["git","show",tag+":./prices261.py"],cwd=HERE)
                need(digest(old)==inputs.pop("prices261.py"),"Historical control")
            check(inputs)
    for f,fn in (("test261.json",run),("worlds261.json",worlds),("resolution261.json",bounds)):
        t = load(f)
        t.pop("inputs")
        need(t==json.loads(encoded(fn())),"Different replay "+f)
    return (load("test261.json"),load("grade261.json")["summary"],
            load("worlds261.json")["summary"],load("resolution261.json")["prices"][0])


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
    first = issue(0,dict(transfers=(len(connection),3),zeros=(grade["full"],417),
                         disks=(grade["disks"],417),failures=(len(grade["problems"]),0),
                         wrong_binding=(test["paired"]["other_hits"],2)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Square the requested tolerance. Replay data and Lean identities are separate.")
    second = issue(1,dict(singles=(common["singles"],5),total=(common["count"],7),
                          group=(common["group"][0]["count"],2),lower=(depth["lower"],28),
                          upper=(depth["upper"],36),sites=(depth["sites"],10240)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Displacement at 4549 only. The analytic comparison and interval arithmetic are separate.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("11 Lean lemmas and three exact squared-radius transfers. Two linked receipts.")
