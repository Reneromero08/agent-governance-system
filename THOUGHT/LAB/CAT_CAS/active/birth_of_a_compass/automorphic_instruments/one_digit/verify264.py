"""Verify conditional query covers and fixed-width message accounting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify264.py --check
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

ROOT = HERE.parent/"precision_limits264"
NAMES = ("readings264","reply264")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("hit distinct cost path centered pair estimator readings reply bill".split())
SOURCE = tuple("""
PLAN264.md REFIT264.md CONTINUE264.md ANGLE264.md ABLATION264.md WALL264.md TREE264.md
DELIVERY264.md CompassCover.lean delegate264.json replay264.py search264.py verify264.py
prices264.py pool264.py pool264.json refit264.py refit264.json thin264.py thin264.json
angle264.py angle264.json ablation264.py ablation264.json attacks264.py attacks264.json
wall264.py wall264.json tree264.py tree264.json cover264.py cover264.json
off264.py off264.json pick264.py pick264.json direct264.py direct264.json
DUAL263.md jet263.py jet263.json pick263.py opt263.py opt263.json gain263.json
challenge263.json sites262.py offer262.py cut262.py fan262.py coherent262.py
double261.py double261.json grade261.py worlds261.py frame257.py atlas256.py
grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return dict(cover=proof("CompassCover",LAWS))


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for n in (load("cover264.json")["summary"]["lower"],103,308):
        src = dict(sites=n)
        mid = dict(sensor=63*n)
        end = dict(exchange=63*n+81)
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
    import json
    from cover264 import run as cover
    from pick264 import run as reader
    from direct264 import run as grade
    for name in SOURCE:
        if name.endswith(".json"):
            check(load(name).get("inputs",{}))
    def repeat(name,run):
        before = load(name+".json")
        before.pop("inputs")
        need(json.loads(encoded(run()))==before,"Replay "+name)
        return before
    p = repeat("cover264",cover)
    a = repeat("pick264",reader)
    b = repeat("direct264",grade)
    return p["summary"],a,b["summary"]


def seal(replayed,mechanisms,direct,connection):
    verified,reader,score = replayed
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
    first = issue(0,dict(transfers=(len(connection),3),depth=(verified["lower"],5),
                         witnesses=(verified["verified"],39),direct=(verified["direct"],39),
                         sites=(reader["sites"],103),sensor=(reader["bits"],6489)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Equation witnesses for the fixed sensor code. The conditional cover uses a separate general Lean theorem and an explicit interval replay.")
    second = issue(1,dict(first=(reader["first"],31392),next_call=(reader["repeat"],6584),
                          bits=(reader["output"],81),answers=(score["correct"],3),
                          gain=(int(score["same"]),1),diameter=(reader["certificate"]["upper"],62025141),
                          worst=(max(score["errors"]),14485472)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="The chain prices the unpadded exchange with shared design. The numerical checks also verify the aligned protocol and analytic control.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Ten Lean lemmas and three fixed-width transfers. Two linked receipts.")
