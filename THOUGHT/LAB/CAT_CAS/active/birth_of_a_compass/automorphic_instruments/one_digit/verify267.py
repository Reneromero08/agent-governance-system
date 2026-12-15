"""Check the translated disk certificate and the sealed point deliveries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import subprocess
from bound235 import pins
from grade254 import load,check
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits267"
NAMES = ("combine267","deliver267")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("residual","center","square","combine","deliver","enclose")
SOURCE = tuple("""
PLAN267.md TEST267.md CompassCenter267.lean delegate267.json
device267.json geom267.py shape267.py shape267.json aim267.py aim267.json
off267.py off267.json pick267.py pick267.json judge267.py judge267.json verify267.py
pin266.json same266.json off266.py off266.json shared266.json joint266.py direct266.py
direct265.py off265.py codec265.py pick264.py angle264.py prices264.py attacks264.py
pick263.py jet263.py sites262.py offer262.py fan262.py coherent262.py worlds261.py
double261.py grade261.py grade254.py theory194.py verify188.py bound235.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return dict(disk=proof("CompassCenter267",LAWS))


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    z = load("shape267.json")
    rest = z["nonlinear"]["after"]
    packets = load("pick267.json")["records"]
    for a in [z["summary"]["linear"]]+[r["result"]["linear"] for r in packets]:
        src = dict(primary=a,rest=rest)
        mid = dict(radius=a+rest)
        end = dict(point=a+rest+2)
        result = pipe.certify_chain(IDS,initial_state=src)
        need(result["certified"] and result["equation_witness_verified"] and
             result["scope"]=="equation_witness" and not result["opaque_laws"] and
             not result["unresolved_conditions"] and not result["receipt_errors"],
             result.get("reason","Witness"))
        states = [{key:str(v) for key,v in z.items()} for z in (src,mid,mid,end)]
        actual = result["chain_proof"]["exact_states"]
        need(actual==states,"Changed exact response "+str(actual))
        rows.append(dict(initial=src,mid=mid,final=end,
                         point=result["point"]["certificate_sha256"],
                         lock=result["bound_certificate_sha256"]))
    return rows


def replay():
    import sys
    for name in SOURCE:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    def repeat(name):
        # Each command checks its entire sealed JSON byte for byte.
        # No simplex or process-global solver state may cross stages.
        subprocess.run([sys.executable,"-B",name+".py","--check"],cwd=HERE,check=True)
        return load(name+".json")
    from fractions import Fraction
    from math import ceil
    z = repeat("shape267")
    a = z["normals"]
    need(all(min(z[k])>0 for k in ("linear","mixed")) and
         a[0][0]*a[1][1]!=a[1][0]*a[0][1],"Full dimensional")
    v = z["nonlinear"]
    budget = 0
    for i,j in ((0,3),(1,2)):
        x,y = v["prior"][i],v["prior"][j]
        u,w = v["errors"][i],v["errors"][j]
        need(all(type(k)==int and k>=0 for k in (x,y,u,w)),"Tick units")
        budget += Fraction((x+u)*(y+w)-x*y,2*10**12)
    need(ceil(budget)==v["quadratic"] and
         v["after"]==v["quadratic"]+sum(v["pieces"][1:]),"Residual")
    repeat("aim267")
    repeat("off267")
    p = repeat("pick267")
    g = repeat("judge267")
    return z["summary"],p["summary"],g["summary"]


def seal(replayed,mechanisms,direct,connection):
    shape,reader,score = replayed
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
    first = issue(0,dict(transfers=(len(connection),11),linear=(shape["linear"],31620845),
                         mixed=(shape["mixed"],31670574),plain=(shape["plain"],33385609),
                         total=(shape["corrected"],31967171)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Disk identities and budget rules in Lean. Rational polygons and analytic bounds checked separately.")
    second = issue(1,dict(visits=(reader["visits"],920),bits=(reader["total"],61624),
                          gain=(int(score["translated"]),1),sends=(reader["sent"],10),
                          correct=(score["passed"],14),disks=(score["disks"],14),
                          worst=(score["worst"],30994168),contacts=(score["triple"]["contacts"],2)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Upper bounds before and after rounding. The replay grades every compatible history offered in the test.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Six Lean lemmas and eleven exact point transfers. Two linked receipts.")
