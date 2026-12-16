"""Replay the arithmetic detector, two control families and the proof receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE, need, encoded, mode, lock
from theory194 import proof, find_lean_binary
from grade273 import C, T, P, MODES, Q, beams
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits273"
NAMES = ("fee273", "guard273")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("vertical", "horizontal", "area", "pivot", "classify", "spanning", "singular", "fixedTrace", "rank", "atPoint", "mixture", "rawBound", "strictBound")
SOURCE = tuple("""
PLAN273.md derive273.py design273.json grade273.py grade273.json field273.py field273.json
mixture273.py mixture273.json CompassTransfer273.lean verify273.py delegate273.json
first272.json trials271.json field271.json tight271.json wall271.json
field271.py wall271.py tight271.py theory194.py verify188.py peel227.py grade254.py bound235.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True)
    need("version 4.35.0," in version, "Lean version")
    return proof("CompassTransfer273", LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"] == "equation_witness" and
             cert["point_status"] == cert["status"] == "lean_kernel_verified", "Mechanism")
    rows = []
    edge = min(z["margin"] for r in load("field273.json")["rows"] for z in r["bounds"])
    limit = (edge-1)//14
    for x in (1, 10**10, limit, limit+1):
        src, mid, end = dict(raw=x), dict(fee=14*x), dict(guard=14*x+1)
        r = pipe.certify_chain(IDS, initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"] == "equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"], "Transfer")
        states = [{k:str(v) for k, v in z.items()} for z in (src, mid, mid, end)]
        need(r["chain_proof"]["exact_states"] == states, "Tick transfer")
        rows.append(dict(initial=src, mid=mid, final=end, sufficient=end["guard"] <= edge,
                         point=r["point"]["certificate_sha256"], lock=r["bound_certificate_sha256"]))
    need([r["sufficient"] for r in rows] == [True, True, True, False], "coarse fee cutoff")
    return rows


def witness(g, design):
    # A concrete pair of corners on the weakest fit. This check works
    # directly on the two powers, independently of quadratic minimization.
    r = load("trials271.json")["rows"][33]
    need(r["id"] == 37 and Q(r["coefficients"][2]) > 0, "witness")
    modes = [tuple(v) for v in design["modes"]]
    c = {v:int(Q(r["coefficients"][MODES.index(v)])*C) for v in modes}
    change = {(4,2):-1, (6,4):-1, (5,1):1, (6,2):1}
    threshold = g["log_cutoff_floor"]
    for i in (0, 1):
        d = (5955172790+i)*(C//P)
        perturbed = {v:z+change.get(v, 0)*d for v,z in c.items()}
        a,b = beams(design["readings"], perturbed)[1]
        need(a > b > 0, "finite logs at the witness")
        need((a-b)*T > (a+b)*(threshold+1) if i == 0 else
             (a-b)*T < (a+b)*threshold, "pre-mixing edge")
    return min(min(r["safe"]) for r in g["rows"])


def replay():
    raw = subprocess.check_output([sys.executable, "-I", "-S", "-B", "derive273.py"],
                                  cwd=HERE, stdin=subprocess.DEVNULL)
    need(raw == lock("design273.json"), "detector drift")
    for name in ("grade273", "field273", "mixture273"):
        subprocess.run([sys.executable, "-B", name+".py", "--check"], cwd=HERE, check=True)
    d, g, f, m = [load(k+"273.json") for k in ("design", "grade", "field", "mixture")]
    need([r["id"] for r in f["rows"]] == list(range(4, 12)), "windows")
    for r in f["rows"]:
        for i, (cert, direct) in enumerate(zip(r["bounds"], r["direct"], strict=True)):
            need(cert["raw_safe"] >= 2*10**10 and cert["sign"] == direct["sign"]
                 and direct["residual_ceiling"] <= 1 and direct["log_floor"] > 24*10**9
                 and direct["sign"]*g["rows"][r["id"]]["predictions"][i] > 0, "spatial test")
    need(m["coefficient"][0] > 0, "mixed signal")
    return d,g,f,m,witness(g,d)


def seal(replayed, mechanisms, direct, connection):
    d,g,f,m,edge = replayed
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
    counts = g["counts"]
    first = issue(0, dict(grammar=(d["grammar"], 196), plans=(d["candidates"], 36),
                          signs=(counts["nominal"],76), guaranteed=(counts["paid"],76),
                          threshold=(edge,5955172790), cycle=(counts["cycle"],19),
                          tapes=(g["restored"],304)),
                  sources={"../one_digit/"+k:v for k, v in pins(*SOURCE).items()},
                  proof=direct, scope="Algebra, integer wave fee and replay. Analytic hypotheses separate.")
    second = issue(1, dict(transfers=(len(connection),4), fits=(len(f["rows"]),8),
                           samples=(sum(f["cost"]),44),
                           dropped=(sum(r["dropped_wrong"] for r in f["rows"]),4),
                           mixed_lower=(m["coefficient"][0],602523542096)),
                   first["receipt"]["receipt_hash"], transfers=connection,
                   scope="First strict margin tick. No formal PDE or Hecke analysis.")
    return first, second


if __name__ == "__main__":
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT, NAMES, FILES, proof=theorem, bridge=chain, replay=replay,
                    seal=seal, encode=encoded, create=create)
    need(before == pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"] == 1, "Custody")
    print("Thirteen Lean lemmas. Two linked receipts. Four integer transfers.")
