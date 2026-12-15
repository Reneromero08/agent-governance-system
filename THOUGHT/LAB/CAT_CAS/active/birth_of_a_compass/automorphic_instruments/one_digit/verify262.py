"""Replay the analytic pair prices as exact FormalGen equation witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify262.py --check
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

ROOT = HERE.parent/"precision_limits262"
NAMES = ("ratio262","margin262")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("square half reverse metric chord mono pair cubic failure difference slope price joint".split())
SOURCE = tuple("""
PLAN262.md pack262.py pack262.json pilot262.py pilot262.json disk262.py scout262.py scout262.json
centroid262.py centroid262.json fine262.py fine262.json grade262.py grade262.json
COHERENT262.md offer262.py offer262.json coherent262.py coherent262.json
FAN262.md rays262.py rays262.json fan262.py fan262.json law262.py law262.json
delegate262.json verify262.py CompassDisk.lean replay262.py
stimulus260.py stimulus260.json posterior260.py posterior260.json contour260.py
truth260.py truth260.json grade260.py search261.py prices261.py worlds261.py worlds261.json
grade261.py grade261.json double261.py double261.json frame257.py atlas256.py
grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassDisk",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for h in (F(3,5),F(4,5),F(5,13)):
        src = dict(distance=str(h))
        mid = dict(ratio=str(h*h))
        end = dict(error=str(h*h/2))
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact response")
        rows.append(dict(distance=str(h),initial=src,mid=mid,error=end,
                         point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    import json
    from law262 import run
    from fan262 import run as diameter
    for f in SOURCE:
        if f.endswith(".json"):
            check(load(f).get("inputs",{}))
    for f,fn in (("law262.json",run),("fan262.json",diameter)):
        t = load(f)
        t.pop("inputs")
        need(t==json.loads(encoded(fn())),"Different replay "+f)
    return (load("law262.json"),load("grade262.json")["summary"],
            load("coherent262.json")["summary"],load("fan262.json")["summary"])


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
    first = issue(0,dict(transfers=(len(connection),3),zeros=(grade["final"],417),
                         pilot=(grade["initial"],411),strict=(test["priced"],5803),
                         equality=(test["sharp"],198),refused=(int(test["negative"]["denominator_refusal"]),1)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Equation witnesses only. Disk analysis and numerical grades have separate checks.")
    second = issue(1,dict(primes=(common["moved"],139),miss=(int(common["moved_midpoint"]),0),
                          witness=(depth["witness"],60275071),diameter=(depth["diameter"],62025793),
                          gap=(depth["gap"],1750722),unit=(depth["unit"],10**12)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Prices at margin one half. The shared-tape obstruction uses separate interval bounds.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("13 Lean lemmas and three exact distance transfers. Two linked receipts.")
