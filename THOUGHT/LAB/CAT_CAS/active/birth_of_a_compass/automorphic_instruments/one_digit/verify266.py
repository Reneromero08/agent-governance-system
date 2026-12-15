"""Replay mixed midpoint bounds and the delivered responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify266.py --check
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

ROOT = HERE.parent/"precision_limits266"
NAMES = ("combine266","deliver266")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("pair mixed oddTwo gain secant credit slope addTerm spare repair combine deliver remaining paid arbitrary".split())
SOURCE = tuple("""
PLAN266.md JOINT266.md SLIDE266.md CROSS266.md PAID266.md PIN266.md
CompassMixed.lean delegate266.json repair266.py repair266.json odd266.py
audit266.py audit266.json grant266.py grant266.json paid266.py paid266.json
wire266.py wire266.json joint266.py joint266.json slide266.py slide266.json
cross266.py cross266.json pin266.py pin266.json off266.py off266.json stress266.json
pick266.py pick266.json direct266.py direct266.json verify266.py replay266.py
search266.py codec265.py bare265.py bare265.json direct265.py off265.py
map265.json map265.py swap265.json swap265.py settle265.json settle265.py BASIS264.md CompassCover.lean
attacks264.py attacks264.json tree264.json wall264.py wall264.json reuse264.json
prices264.py angle264.py angle264.json pick264.py DUAL263.md pick263.py
jet263.json challenge263.json sites262.py offer262.py cut262.py fan262.py coherent262.py
double261.py double261.json grade261.py worlds261.py frame257.py atlas256.py
grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return dict(mixed=proof("CompassMixed",LAWS))


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for t in (load("joint266.json")["trials"][2],load("cross266.json")["replay"],
              load("pick266.json")["certificate"]):
        s = t["summary"]
        bound = t["methods"]["joint"]["separate"]
        need(bound==s["joint"] and s["deliver"],"Require actual joint bound")
        src = dict(primary=bound-s["higher"],rest=s["higher"])
        mid = dict(diameter=bound)
        end = dict(point=bound+2)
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
    p = repeat("audit266")
    q = repeat("paid266")
    a = repeat("pick266")
    b = repeat("direct266")
    return p["summary"],q["summary"],a,b["summary"]


def seal(replayed,mechanisms,direct,connection):
    verified,paid,reader,score = replayed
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
    first = issue(0,dict(transfers=(len(connection),3),demand=(verified["lower"],6),
                         credit=(verified["credit"],540717836),forced=(paid["given"]["old"],11),
                         prefix=(paid["covered"],10),separated=(paid["separated"],62400842)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Conditional scalar lemmas in Lean. Exact integer correction replay and analytic enclosures are checked separately outside the kernel.")
    second = issue(1,dict(sites=(score["sites"],92),visits=(reader["visits"],460),
                          bits=(reader["bits"],32184),answers=(score["correct"],7),
                          gain=(int(score["same"]),1),diameter=(score["upper"],62022429),
                          witness=(score["lower"],61978095),failures=(len(score["refuted"]),2),
                          worst=(score["worst"],31015977),sensor=(score["sensor_bits"],28980)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="The two equations add the remainder and response allowance. Numerical replays verify selected schedules, actual packets and opposite waves in the finite family.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Fifteen Lean lemmas and three exact bound transfers. Two linked receipts.")
