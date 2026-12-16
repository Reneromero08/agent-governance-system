"""Audit the anonymous experiment, numerical classification and transfer proofs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
import subprocess
import sys
from bound235 import pins
from peel227 import HERE, need, encoded, mode, lock
from theory194 import proof, find_lean_binary
from grade276 import load, E, T
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits276"
NAMES = ("cell276", "gap276")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("passive", "control", "lift", "residual", "exchange", "threshold", "nearby", "floor", "ceiling", "drift", "collision", "oneLie", "uncompute")
SOURCE = tuple("""
PLAN276.md bench276.py symmetry276.py symmetry276.json design276.py design276.json compile276.py
grade276.py grade276.json attack276.py attack276.json wall276.py wall276.json
audit276.py audit276.json witness276.py witness276.json CompassGauge276.lean verify276.py
delegate276.json taps275.json grade275.py theory194.py verify188.py peel227.py bound235.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True)
    need("version 4.35.0," in version, "Lean version")
    return proof("CompassGauge276", LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"] == "equation_witness" and
             cert["point_status"] == cert["status"] == "lean_kernel_verified", "Mechanism")
    rows = []
    edge = load("grade")["twice_drift_ticks"][0]+2*E
    for x in (1,E//2,(edge-1)//4,(edge-1)//4+1):
        src, mid, end = dict(per=x), dict(cell=2*x), dict(gap=4*x)
        r = pipe.certify_chain(IDS, initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"] == "equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"], "Transfer")
        states = [{k:str(v) for k, v in z.items()} for z in (src, mid, mid, end)]
        need(r["chain_proof"]["exact_states"] == states, "Tick transfer")
        rows.append(dict(initial=src, mid=mid, final=end, clears_stored_bound=edge > end["gap"],
                         point=r["point"]["certificate_sha256"], lock=r["bound_certificate_sha256"]))
    need([r["clears_stored_bound"] for r in rows] == [True, True, True, False], "detection margin")
    return rows


def replay():
    def check(name):
        subprocess.run([sys.executable,"-B",name+"276.py","--check"],cwd=HERE,check=True)
    def isolate(name,body):
        return subprocess.check_output([sys.executable,"-B","-I","-S",name+"276.py"],
                                       cwd=HERE,input=body)
    need(isolate("symmetry",isolate("bench",b""))==lock("symmetry276.json"),"anonymous design")
    for name in ("audit","compile","grade","wall","witness","attack"):
        check(name)
    s,b,g,h,w,a = map(load,("symmetry","design","grade","wall","witness","attack"))
    for forecast,actual in zip(b["stages"],g["stages"],strict=True):
        need((forecast["guaranteed"],forecast["unresolved"])==(actual["robust"],actual["weak"]),
             "forecast")
    for r in g["stages"]:
        need(sum(r["pairs"].values())==2850 and
             sum(r["distances"].values())==b["comparisons"],"all comparisons")
    need(E==2*g["log_error"] and 1000*E==24*T and g["minimum_amplitude_ticks"]>0,"errors")
    need(g["twice_drift_ticks"][0]>0 and
         0<=2*w["per_trial_drift"]-g["twice_drift_ticks"][0]<=6,"drift")
    need(any(r["all_admit_overlap"] for r in h["attempts"]),"passive failure")
    return s,b,g,h,w,a["counts"]


def seal(replayed, mechanisms, direct, connection):
    s,b,g,h,w,a = replayed
    def issue(i, values, previous=None, **extra):
        tests = tuple(fg.NumericalTestSpec(k, "Replay "+k, lambda x=x:x, y, rel_tol=0)
                      for k, (x, y) in values.items())
        out = fg.certify_mechanism_with_evidence(FILES[i], extra, numerical_tests=tests,
                                                 upstream_receipt_hash=previous)
        cert = out["formalgen_certification"]
        need(cert["record_sha256"] == mechanisms[i].sha256() and
             len(cert["numerical_results"]) == len(tests) and
             all(t["passed"] and t["actual"] == t["predicted"] for t in cert["numerical_results"]),
             "Numerical test")
        return out
    first = issue(0,dict(anonymous_rank=(s["rank"],51),lift=(s["lift"],1),
                         source_free=(s["equivalent"],52),ordinary=(sum(h["rows"].values()),1768),
                         unknowns=(a["clean"],2926),attacks=(a["input"]+a["log"],184338),
                         wrong=(a["wrong"],0)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Nuisance invariance, budget, distance and drift lemmas.")
    second = issue(1,dict(transfers=(len(connection),4),edges=(b["comparisons"],216600),
                          passive=(g["stages"][0]["robust"],2842),two=(g["stages"][2]["robust"],2848),
                          calibrated=(g["stages"][3]["robust"],2850),exceptions=(w["counts"][2],3),
                          first_lie=(w["faults"][0][0],4),second_lie=(w["faults"][1][0],7)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Common log gain budget. Continuous interval calculations replay separately.")
    return first,second


if __name__ == "__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT, NAMES, FILES, proof=theorem, bridge=chain, replay=replay,
                    seal=seal, encode=encoded, create=create)
    need(before == pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"] == 1, "Custody")
    print("Thirteen Lean lemmas. Two linked receipts. Four integer transfers.")
