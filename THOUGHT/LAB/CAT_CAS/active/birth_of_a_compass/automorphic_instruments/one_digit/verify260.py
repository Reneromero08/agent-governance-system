"""Replay both graders and interlock exact panel prices in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
import subprocess
from bound235 import pins
from grade254 import load,check
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits260"
NAMES = ("square260","eighth260")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("square eighth bow chord secant centering dual iterate corner cramer tangent radius posterior clear shared twoCounts bill".split())
SOURCE = tuple("""
PLAN260.md TIGHTPLAN260.md LOCALPLAN260.md stimulus260.py stimulus260.json
posterior260.py posterior260.json contour260.py contour260.json tight260.py
tight260.json local260.py local260.json truth260.py truth260.json grade260.py
grade260.json boundary260.py boundary260.json robust260.py robust260.json
test260.py test260.json verify260.py CompassContour.lean delegate260.json
major259.py observer259.py joint259.py joint259.json thin258.py thin258.json
audit258.json observer258.py frame257.py atlas256.py bridge256.py grade254.py
bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassContour",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for h in (F(11,12),F(87,100),F(11,32)):
        src = dict(span=str(h))
        mid = dict(square=str(h*h))
        end = dict(price=str(h*h/8))
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        need(result["chain_proof"]["exact_states"]==[src,mid,mid,end],"Exact response")
        rows.append(dict(span=str(h),initial=src,mid=mid,price=end,
                         point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    from test260 import run
    from grade260 import run as grade
    from robust260 import run as widened
    import json
    for f in SOURCE:
        if f.endswith(".json"):
            check(load(f).get("inputs",{}))
    for f,fn in (("grade260.json",grade),("robust260.json",widened),("test260.json",run)):
        t = load(f)
        t.pop("inputs")
        need(t==json.loads(encoded(fn())),"Different replay "+f)
    s = load("test260.json")
    return s["summary"],s["gram"],s["witness"],load("boundary260.json")


def seal(replayed,mechanisms,direct,connection):
    counts,gram,tape,witness = replayed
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
    first = issue(0,dict(transfers=(len(connection),3),entries=(gram["full"],192510),
                         original=(counts["released"][0],73),tight=(counts["released"][1],75)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Square the segment length. Replay data and Lean identities are separate.")
    second = issue(1,dict(disks=(counts["disks"],76),all_rectangles=(counts["released"][2],76),
                          roots=(counts["zeros"],417),sites=(tape["sites"],10240),
                          left=(witness["counts"]["plus"][0],5),right=(witness["counts"]["minus"][0],6)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Factor multiplying curvature only. The argument principle and interval bounds are separate.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("17 Lean lemmas and three exact panel transfers. Two linked receipts.")
