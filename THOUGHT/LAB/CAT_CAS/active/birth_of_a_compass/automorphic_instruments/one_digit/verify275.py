"""Replay the bank, distance certificate, counterexample and two proof receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
import subprocess
import sys
from bound235 import pins
from peel227 import HERE, need, encoded, mode, lock
from theory194 import proof, find_lean_binary
from grade275 import read, E, T
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits275"
NAMES = ("cell275", "gap275")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("phase", "wedge", "alias", "mixture", "zeroCharacter", "threshold", "nearby", "exchange", "distance", "collision", "oneLie", "uncompute")
SOURCE = tuple("""
PLAN275.md taps275.py taps275.json invent275.py design275.json grade275.py grade275.json
sector275.py sector275.json extend275.py extend275.json attack275.py attack275.json
height275.py height275.json CompassProbe275.lean verify275.py delegate275.json
field273.py score274.py fields274.json catalogue274.py switch274.py
first272.json trials271.json trial270.json theory194.py verify188.py peel227.py bound235.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True)
    need("version 4.35.0," in version, "Lean version")
    return proof("CompassProbe275", LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"] == "equation_witness" and
             cert["point_status"] == cert["status"] == "lean_kernel_verified", "Mechanism")
    rows = []
    edge = read("grade")["old"]["weakest"][0]+2*E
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
    def check(s):
        subprocess.run([sys.executable,"-B",s+"275.py","--check"],cwd=HERE,check=True)
    check("taps")
    raw = subprocess.check_output([sys.executable,"-B","-I","invent275.py"],
                                  cwd=HERE,input=lock("taps275.json"))
    need(raw==lock("design275.json"),"bank changed")
    for s in ("grade","sector","extend","height","attack"):
        check(s)
    d,b,g,s,x,h,a = map(read,("taps","design","grade","sector","extend","height","attack"))
    def height(addr):
        y,r,i,j = addr
        n = r*r+i*i
        return (y*y*n,1) if j<0 else (y*y,n)
    def changes(bank):
        return sum(height(q)!=height(r) for q,r in bank)
    need(changes(g["addresses"])==1 and changes(x["addresses"])==2,"height count")
    need(sum(h["settings"].values())+h["forbidden"]==3160,"complete audit")
    need(len(set(sum(b["pairs"]+x["patch"],[])))==16,"shared address")
    need(g["old"]["weakest"][0]>0 and x["old"]["weakest"][0]>0 and
         x["transfer"]["weakest"][0]>0 and min(g["minimum_port"],x["minimum_port"])>0,
         "separation or log zero")
    need(T==g["ticks"] and E==2*g["log_error"] and E*1000==24*T,"noise")
    return d,b,g,s,x,h,a


def seal(replayed, mechanisms, direct, connection):
    d,b,g,s,x,h,a = replayed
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
    first = issue(0, dict(sites=(len(d["taps"]),80), old_edges=(d["old_edges"],1043),
                          candidates=(b["legal"],2920), comparisons=(b["targets"],54644),
                          attacks=(a["primary"]["substitutions"],28620),
                          missed=(a["primary"]["false_verdicts"],0),
                          controls=(s["rewire"]["runs"],10395)),
                  sources={"../one_digit/"+k:v for k, v in pins(*SOURCE).items()},
                  proof=direct, scope="Detector ticks, algebraic identities and one-fault lemmas.")
    second = issue(1, dict(transfers=(len(connection),4), primary=(g["old"]["counts"]["robust"],719),
                           outside=(g["transfer"]["counts"]["robust"],2120),
                           settings=(h["settings"]["same_height"],682),
                           fixed=(x["transfer"]["counts"]["robust"]+x["old"]["counts"]["robust"],2850),
                           attacks=(a["after_repair"]["substitutions"],140448),
                           missed=(a["after_repair"]["false_verdicts"],0)),
                   first["receipt"]["receipt_hash"], transfers=connection,
                   scope="Two clean log budgets. Ball calculations and finite sweep replay separately.")
    return first, second


if __name__ == "__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT, NAMES, FILES, proof=theorem, bridge=chain, replay=replay,
                    seal=seal, encode=encoded, create=create)
    need(before == pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"] == 1, "Custody")
    print("Twelve Lean lemmas. Two linked receipts. Four integer transfers.")
