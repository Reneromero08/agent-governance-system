"""Replay the bounds and interlock two exact charge equations in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import subprocess
from bound235 import pins
from grade254 import load,check
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits259"
NAMES = ("debit259","adjust259")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("ladder factor coordinate endTerm logRatio residual center evenGain debit adjust relative same reflect angleDisk twoWorlds sites window".split())

SOURCE = tuple("""
PLAN259.md PHASEPLAN259.md major259.py clock259.py clock259.json short259.py
short259.json observer259.py sample259.py sealed259.json grade259.py grade259.json
phase259.py phase259.json tube259.py compare259.py compare259.json audit259.py
audit259.json CompassClock.lean verify259.py delegate259.json thin258.py thin258.json
observer258.py audit258.json audit258.py audit257.py outer257.json limits257.py
frame257.py residual257.py atlas256.py bridge256.py thin256.py transfer252.py
grade254.py curiosity251.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassClock",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    from major259 import BASE,rem,UNIT
    offer = load("clock259.json")["rows"]["2837"]
    need(offer["window"]==16 and F(offer["gain"])==F(8287,8224),"Response")
    for b in (23,24,25):
        noise = F(offer["noise"],UNIT)*(1+rem(BASE/2**b))
        leak = F(offer["leak"],UNIT)
        src = dict(noise=str(noise),leak=str(leak))
        mid = dict(total=str(noise+leak))
        end = dict(corrected=str((noise+leak)/F(offer["gain"])))
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact response")
        rows.append(dict(prime=2837,depth=b,initial=src,mid=mid,
                         adjusted=end,point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    from grade259 import run as grades
    from compare259 import run as complex_grades
    from tube259 import estimate
    from audit259 import run as direct
    import json
    for name in SOURCE:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    for file,method in (("grade259",grades),("compare259",complex_grades),("audit259",direct)):
        record = load(file+".json")
        record.pop("inputs")
        need(record==json.loads(encoded(method())),"Replay "+file)
    g,c,a,s = map(load,("grade259.json","compare259.json","audit259.json","phase259.json"))
    need(estimate()==s["envelope"] and not c["misses"] and
         not any(row["over_disk"] for row in c["rows"].values()),"Wave")
    need(g["abstain27"]==[3701,3853] and
         [r[1] for r in g["failures"]]==["plain"]*2+["stress_old"]*4,"Control")
    need(len(load("audit258.json")["rows"])==620,"Original certificate")
    return g,c,a,s


def seal(replayed,mechanisms,direct,connection):
    g,c,a,s = replayed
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
    first = issue(0,dict(transfers=(len(connection),3),
                         outer=(len(g["rows"]),233),
                         short=(g["counts"]["reuse"],103),
                         direct=(len(a["rows"]),141)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Equation for two error charges. Numerical sums and conditional continuous bounds are separate.")
    second = issue(1,dict(sites=(g["rows"]["2837"]["sites"],2107390),
                          same=(c["same_complex"],233),
                          waves=(sum(row["graded"] for row in c["rows"].values()),2835),
                          cutoff=(s["envelope"]["crossings"]["complex"][1],765977)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Divide a charge by the gain of the even window at norm 2837. No certification of spectra or existence.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("17 Lean lemmas and three exact charge transfers. Two linked receipts.")
