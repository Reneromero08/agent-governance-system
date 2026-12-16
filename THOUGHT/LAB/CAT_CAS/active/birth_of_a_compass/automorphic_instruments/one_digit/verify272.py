"""Replay the instrument, grades, counterexample, Lean proofs and linked receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from itertools import product
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE, need, encoded, mode, lock
from theory194 import proof, find_lean_binary
from score272 import classify
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits272"
NAMES = ("span272", "strict272")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("rawSpan", "strictSpan", "sharedRecord", "mustAgree", "obstruction",
        "strictReturns", "leastPair", "reverseReference")
SOURCE = tuple("""
PLAN272.md design272.py design272.json audit272.py audit272.json first272.py first272.json
score272.py score272.json windows272.py windows272.json control272.py control272.json
map272.py map272.json switch272.py switch272.json stress272.py stress272.json
CompassArithmetic272.lean verify272.py delegate272.json
trial270.json trials271.json field271.json tight271.json wall271.json returns271.json
field270.py trials271.py wall271.py field271.py tight271.py arcs271.py returns271.py
energy271.py sample242.py scan239.json levels240.json levels241.json levels242.json
bridge256.py transfer252.py spatial269.py frame257.py peel227.py
levels240.py picard230.py grade254.py bound235.py theory194.py
""".split())


def theorem():
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True)
    need("version 4.35.0," in version, "Lean version")
    return proof("CompassArithmetic272", LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        cert = r.lean_certification
        need(r.accepted and cert["scope"] == "equation_witness" and
             cert["point_status"] == cert["status"] == "lean_kernel_verified", "Mechanism")
    rows = []
    demo = load("switch272.json")
    edge = demo["all_times_spread_upper"]
    for x in (1, edge//4, edge//4+1, demo["noise"]):
        src, mid, end = dict(per=x), dict(span=4*x), dict(guard=4*x+1)
        r = pipe.certify_chain(IDS, initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"] == "equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"], "Transfer")
        states = [{k:str(v) for k, v in z.items()} for z in (src, mid, mid, end)]
        need(r["chain_proof"]["exact_states"] == states, "Tick transfer")
        rows.append(dict(initial=src, mid=mid, final=end, covers_upper=edge < end["guard"],
                         point=r["point"]["certificate_sha256"], lock=r["bound_certificate_sha256"]))
    need(rows[-1]["covers_upper"], "Spread obstruction")
    return rows


def diagnostics():
    # On integer point inputs, weak feasibility and the worst signed
    # margin attain integer endpoints. Include ties and opposite signs.
    count = 0
    for a, b, r, s in product(range(-3, 4), range(-3, 4), (-1, 1), (-1, 1)):
        fee = [min(r*(a+u-v), s*(b+u-w)) for u, v, w in product((-1, 0, 1), repeat=3)]
        expected = "correct" if min(fee)>0 else "wrong" if max(fee)<0 else "open"
        need(classify([(a, a), (b, b)], [r, s], 1) == expected, "Shared noise corner")
        count += 1
    return count


def replay():
    # The stdout bytes are the sole channel between designer and grader.
    raw = subprocess.check_output([sys.executable, "-I", "-S", "-B", "design272.py"],
                                  cwd=HERE, stdin=subprocess.DEVNULL)
    need(raw == lock("design272.json"), "Instrument drift")
    if FULL:
        for k in ("first272", "windows272", "control272"):
            subprocess.run([sys.executable, "-B", k+".py", "--check"], cwd=HERE, check=True)
    for k in ("audit272", "score272", "map272", "switch272", "stress272"):
        subprocess.run([sys.executable, "-B", k+".py", "--check"], cwd=HERE, check=True)
    return (load("audit272.json"), load("score272.json"), load("switch272.json"),
            load("control272.json"), load("stress272.json"), diagnostics())


def seal(replayed, mechanisms, direct, connection):
    a, g, c, h, s, checks = replayed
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
    primary = g["arms"]["primary"]["all"]
    first = issue(0, dict(eligible=(a["counts"]["complete"], 153),
                          nominal=(primary["nominal"]["both"]["correct"], 76),
                          guaranteed=(primary["paid"]["both"]["correct"], 53),
                          windows=(g["windows"]["nominal"]["both"]["correct"], 8),
                          real_control=(h["scores"]["paid"]["both"]["correct"], 5),
                          corners=(checks, 196), tape=(g["tape_checks"], 1216)),
                  sources={"../one_digit/"+k:v for k, v in pins(*SOURCE).items()},
                  proof=direct, scope="Integer record width. Analysis and wave bounds separate.")
    second = issue(1, dict(transfers=(len(connection), 4), corners=(c["adaptive"]["corners"], 160),
                           upper=(c["all_times_spread_upper"], 47821408634),
                           fixed=(len(c["fixed"]["separate"]), 5),
                           adaptive=(c["adaptive"]["worst"], 4),
                           shared=(len(c["fixed"]["common"]), 3),
                           failures=(len(s["nominal_wrong"]), 16)),
                   first["receipt"]["receipt_hash"], transfers=connection,
                   scope="Strict integer spread threshold in units of 1e-12 per natural log.")
    return first, second


if __name__ == "__main__":
    FULL = "--full" in sys.argv
    if FULL:
        sys.argv.remove("--full")
    create = mode()
    before = pins(*SOURCE)
    r = verify_pair(ROOT, NAMES, FILES, proof=theorem, bridge=chain, replay=replay,
                    seal=seal, encode=encoded, create=create)
    need(before == pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"] == 1, "Custody")
    print("Eight Lean lemmas. Two linked receipts. Four exact transfers.")
