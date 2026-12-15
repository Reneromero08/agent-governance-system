"""Replay the bounds and interlock two exact charge equations in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify258.py --check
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

ROOT = HERE.parent/"precision_limits258"
NAMES = ("square258","charge258")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("chebyshev ramified halo inverse cancel discharge square charge gain direction loss step stop rates floorBits".split())

SOURCE = tuple("""
PLAN258.md thin258.py thin258.json observer258.py run258.py sealed258.json lower258.py
lower258.json grade258.py grade258.json audit258.py audit258.json CompassSample.lean
verify258.py delegate258.json audit257.json audit257.py joint257.py limits257.json
outer257.json settle257.json residual257.py frame257.py limits257.py atlas256.py
bridge256.py thin256.py transfer252.py curiosity251.py grade254.py sample242.py
levels240.py picard230.py rerender251.py waves251.py dense251.txt peel227.py
bound235.py theory194.py verify188.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassSample",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for task in load("lower258.json")["rows"]:
        z = F(task["z"])
        r = z/(1-z)
        src = dict(radius=str(r))
        mid = dict(area=str(r*r))
        end = dict(charge=str(r*r/2))
        need(r*r/2==F(task["charge"])<=2*F(task["eps"]),"Noise allowance")
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact charge")
        rows.append(dict(task=task["task"],depth=task["depth"],initial=src,mid=mid,
                         charge=end,point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    from grade258 import run as grades
    from lower258 import run as obstruction
    from audit257 import run as depth_obstructions
    from thin258 import run as design
    import json
    for name in SOURCE:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    for file,method in (("lower258",obstruction),("audit257",depth_obstructions),
                        ("grade258",grades),("thin258",design)):
        record = load(file+".json")
        record.pop("inputs")
        need(record==json.loads(encoded(method())),"Replay "+file)
    a,b,c,d = map(load,("thin258.json","lower258.json","grade258.json","audit258.json"))
    v = a["design"]
    need(v["norms"]==[r[0] for r in d["rows"]] and d["rate"]<35000000
         and d["update"]<10**8 and d["gaussian"]==1755,"Direct sums")
    need(a["pairs"]["depth"]==27 and a["contrasts"]["depth"]==31
         and [z["adaptive"] for z in b["rows"]]==[128,234,349,342],"Bounds")
    need(all(r["hits"]["inner"]==666 and (r["depth"]==27 or
         r["hits"]["coded"]==r["hits"]["outer"]==2097) and F(r["worst_ratio"])<=1
         for r in c["stress"]),"Stress")
    need([r["passed"] for r in c["archive"].values()]==[[76,0,0],[76,1,0],[76,2,0]],
         "Control scores")
    return a,b,c,d


def seal(replayed,mechanisms,direct,connection):
    design,lower,grades,intervals = replayed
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
    first = issue(0,dict(transfers=(len(connection),4),
                         joint=(lower["rows"][2]["adaptive"],349),
                         outer=(lower["rows"][1]["adaptive"],234),
                         gaussian=(intervals["gaussian"],1755)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Equation witnesses for affine perturbations with bounded imaginary response. The dimension argument and analytic log inequality are separate.")
    second = issue(1,dict(sites=(design["design"]["sites"],10240),
                          inner=(design["pairs"]["depth"],27),
                          outer=(design["contrasts"]["depth"],31),
                          codes=(design["table"]["33"]["bits"],1414),
                          rows=(len(intervals["rows"]),620),
                          retrospective=(sum(r["passed"][0] for r in grades["archive"].values()),228)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Half-square bound for common-gain ambiguity. Numerical controls and the 620 interval sums are separate evidence.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("15 Lean lemmas and four exact charge transfers. Two linked receipts.")
