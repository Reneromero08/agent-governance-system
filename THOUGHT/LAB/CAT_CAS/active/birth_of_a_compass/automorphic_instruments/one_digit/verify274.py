"""Replay the detector, attack set, catalogue obstruction and two proof receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
import subprocess
import sys
from itertools import combinations
from flint import ctx
from bound235 import pins
from grade254 import load
from peel227 import HERE, need, encoded, mode, lock
from theory194 import proof, find_lean_binary
from score274 import E, T, read_fields, combine
from catalogue274 import distance, vector
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits274"
NAMES = ("cell274", "limit274")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("phase", "gain", "shared", "single", "twoGood", "spike", "adaptive", "threshold", "nearby", "ambiguity", "uncompute", "alias")
SOURCE = tuple("""
PLAN274.md switch274.py design274.json fields274.py fields274.json attack274.py attack274.json
score274.py score274.json catalogue274.py catalogue274.json CompassSwitch274.lean
verify274.py delegate274.json field273.py field273.json sentinel273.py sentinel273.json
trial270.json first272.json trials271.json field271.json tight271.json wall271.json
theory194.py verify188.py peel227.py grade254.py bound235.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True)
    need("version 4.35.0," in version, "Lean version")
    return proof("CompassSwitch274", LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"] == "equation_witness" and
             cert["point_status"] == cert["status"] == "lean_kernel_verified", "Mechanism")
    rows = []
    edge = load("sentinel273.json")["sharpened"]["drift_lower"]
    for x in (1, E//2, (edge-1)//8, (edge-1)//8+1):
        src, mid, end = dict(per=x), dict(cell=2*x), dict(limit=8*x)
        r = pipe.certify_chain(IDS, initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"] == "equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"], "Transfer")
        states = [{k:str(v) for k, v in z.items()} for z in (src, mid, mid, end)]
        need(r["chain_proof"]["exact_states"] == states, "Tick transfer")
        rows.append(dict(initial=src, mid=mid, final=end, detectable=edge > end["limit"],
                         point=r["point"]["certificate_sha256"], lock=r["bound_certificate_sha256"]))
    need([r["detectable"] for r in rows] == [True, True, True, False], "detection margin")
    return rows


def crosscheck():
    # Independently count exact overlap with one ingredient and check
    # whether the original story could be told with a third single.
    ctx.prec = 288
    rows = read_fields()
    raw = [vector(w) for w in rows]
    share = other = 0
    for a,b in combinations(range(76),2):
        x = vector(combine(rows[a],rows[b]))
        closest = min(distance(x,raw[i]) for i in (a,b))
        need(abs(closest-2*E)>2, "ingredient rounding")
        if closest < 2*E:
            share += 1
        elif any(distance(x,p) < 2*E-2 for p in raw):
            other += 1
    # Physical attenuation on the closest pair.
    need(abs(rows[0][0][0]/rows[51][0][0])*10**6 < 48 and
         abs(rows[0][1][0]/rows[51][1][0])*10**6 < 2, "attenuation changed")
    return share,other


def replay():
    raw = subprocess.check_output([sys.executable, "-I", "-S", "-B", "switch274.py"],
                                  cwd=HERE, stdin=subprocess.DEVNULL)
    need(raw == lock("design274.json"), "switch design")
    for name in ("fields274","score274","attack274","catalogue274"):
        subprocess.run([sys.executable, "-B", name+".py", "--check"], cwd=HERE, check=True)
    g,a,c = [load(s+"274.json") for s in ("score","attack","catalogue")]
    for arm in g["arms"]:
        verdicts = arm["tests"]
        need(verdicts["single_00"] == 76 and sum(verdicts.values())==8626, "challenges")
    need(g["windows"][0][0]["drift_lower"] > 4*E and g["arms"][0]["pure_max"]<=1,
         "spatial witness")
    d = c["results"]["2"]
    need(d["detected"]+d["overlap"] == 2850 and
         d["detected"]-d["recovered_beyond_drift"] == g["union"][0], "pair count")
    return g,a,c,crosscheck()


def seal(replayed, mechanisms, direct, connection):
    g,a,c,(share,other) = replayed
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
    first = issue(0, dict(pairs=(g["arms"][0]["forward_clones"],2850),
                          late=(a["bad_position"][8],192), width=(a["largest"],8*E),
                          adaptive=(sum(a["calls"].values()),28864),
                          interference=(g["arms"][0]["guaranteed"][0],1659)),
                  sources={"../one_digit/"+k:v for k, v in pins(*SOURCE).items()},
                  proof=direct, scope="Port exchange, integer log radii and conditional width theorem.")
    d = c["results"]["2"]
    second = issue(1, dict(transfers=(len(connection),4), drift=(g["union"][0],1874),
                           windows=(g["window_union"],16), catalogue=(d["detected"],2131),
                           blocked=(d["overlap"],719), ingredient=(share,672), unrelated=(other,47)),
                   first["receipt"]["receipt_hash"], transfers=connection,
                   scope="Integer drift bound. Real analysis and numerical enclosures separate.")
    return first, second


if __name__ == "__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT, NAMES, FILES, proof=theorem, bridge=chain, replay=replay,
                    seal=seal, encode=encoded, create=create)
    need(before == pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"] == 1, "Custody")
    print("Twelve Lean lemmas. Two linked receipts. Four integer transfers.")
