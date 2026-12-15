"""Replay the support proof and the minimum charge under the public code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify265.py --check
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

ROOT = HERE.parent/"precision_limits265"
NAMES = ("branch265","charge265")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("leaf branch necessary charge flat mono perSite combine exchange packing strict".split())
SOURCE = tuple("""
PLAN265.md PACK265.md WHOLE265.md CORE265.md LIVE265.md MEET265.md
MAP265.md SWAP265.md DELIVERY265.md CompassMask.lean delegate265.json
compact265.py compact265.json judge265.py judge265.json pack265.py pack265.json
check265.py check265.json whole265.py whole265.json core265.py core265.json
attack265.py attack265.json audit265.py audit265.json live265.py live265.json
confirm265.py confirm265.json meet265.py meet265.json settle265.py settle265.json
map265.py map265.json swap265.py swap265.json bare265.py bare265.json
off265.py off265.json pick265.py pick265.json direct265.py direct265.json
verify265.py replay265.py search265.py BASIS264.md CompassCover.lean
attacks264.py attacks264.json tree264.json wall264.py wall264.json reuse264.json
prices264.py angle264.py angle264.json pick264.py DUAL263.md pick263.py
jet263.json challenge263.json sites262.py offer262.py cut262.py fan262.py coherent262.py
double261.py double261.json grade261.py worlds261.py frame257.py atlas256.py
grade254.py bound235.py theory194.py verify188.py peel227.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return dict(support=proof("CompassMask",LAWS))


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows = []
    for n in (1,6,7):
        src = dict(child=n)
        mid = dict(sites=n+1)
        end = dict(sensor=63*(n+1))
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
    p = repeat("bare265")
    a = repeat("pick265")
    b = repeat("direct265")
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
    first = issue(0,dict(transfers=(len(connection),3),depth=(verified["depth"],8),
                         witnesses=(verified["pairs"],541),nodes=(verified["nodes"],182756),
                         sites=(verified["sites"],10240),charge=(verified["cost"],504)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Conditional support rule in Lean. The public finite model, analytic bounds and specific wave pairs are independently replayed outside the kernel.")
    second = issue(1,dict(first=(reader["first"],35256),next_call=(reader["repeat"],6520),
                          bits=(reader["output"],81),answers=(score["correct"],3),
                          gain=(int(score["same"]),1),diameter=(reader["certificate"]["upper"],62019928),
                          worst=(max(score["errors"]),15222027),sensor=(reader["bits"],6426)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="The chain prices the lower bound for readings only in the specified code. The separate tests cover actual response and setup costs for the sufficient design.")
    return first,second


if __name__=="__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Eleven Lean lemmas and three exact charge transfers. Two linked receipts.")
