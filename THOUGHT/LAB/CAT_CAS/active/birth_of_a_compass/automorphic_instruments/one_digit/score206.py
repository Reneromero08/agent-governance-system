"""Audit blind matches, withheld zeros, gas ratios and the new higher-prime estimates together.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from unittest.mock import patch

from band206 import RULES, CEILING, LOW, check, finish, options, pins, require
from gas196 import POINTS, pairs
from forecast206 import ARMS, LINKS
from strict_match import signature_ok
from score200 import evaluate
from mesh198 import discrepancy
from score198 import align
import score194

DATA = (*score194.DATA, "eleven", "geometry")
SRC = ("score206.py", "score200.py", "reference206.py", "reference198.py", "grade206.py", "measure206.py", "cost206.py",
       "weights204.py", "score198.py", "mesh198.py", "gas_reference196.py",
       *LINKS, *(k for k in score194.SOURCES if not k.endswith(".json")), *(n+".json" for n in DATA))


def run(write):
    src = pins(*SRC)
    data = {k: check(k+".json") for k in DATA}
    cat, waves, direct = data["catalogue"], data["waves"]["forms"], data["direct"]
    ordered = align(cat["forms"], data["eleven"]["packets"], 11)
    n = len(ordered)
    require(data["predictions"]["points"] == direct["points"] == pairs(POINTS[1:]), "Sites")
    require([f["index"] for f in ordered] == [t["index"] for t in data["geometry"]["rows"]],
            "Wrong catalogue order")
    require(all(set(data[k][name]) == set(ARMS) for k, name in
                [("predictions","rows"),("fourths","rows"),("matches","matches")]), "Method missing")
    with patch.multiple(score194, LOW=LOW, CEILING=CEILING, RULES=RULES):
        refs, health = score194.coverage(cat, data["public"], direct, waves)
    lookup = {t["index"]: t for t in direct["forms"]}
    first = {i: list(map(D, f["searches"][0]["zeros"])) for i, f in lookup.items()}
    health["gas_mesh"] = max(discrepancy(v)[1] for v in lookup.values())
    for i, v in lookup.items():
        if discrepancy(v)[1] > 1e-7:
            health["faults"].append([i, "gas mesh"])
    # coverage checks triples on mesh two. Also enforce the same tolerance on mesh one.
    first_gaps = []
    for row in waves:
        idx = row["index"]
        if signature_ok(row["first_three"], 3) and signature_ok(first[idx], 4):
            gap = max(abs(D(str(x))-y) for x, y in zip(row["first_three"], first[idx][:3], strict=True))
            first_gaps.append(float(gap))
            if gap >= D(".001"):
                health["faults"].append([idx, "first triple"])
    health["first_wave"] = max(first_gaps, default=None)
    out = {}
    for k in ARMS:
        out[k] = evaluate(k, data, ordered, lookup, (first, refs))
        print(k, out[k]["meshes"][1], flush=True)
    geometry = data["geometry"]
    health["faults"].extend([i, "coefficient grid"] for i in geometry["faults"])
    row = out["fixed"]
    tests = dict(catalogue=n >= 10 and data["survey"]["covered"], reference=not health["faults"],
                 product=all(v["product"]["passed"] == 0 for v in row["meshes"]))
    invalid = {q[0] for q in health["faults"]}
    failed = set(row["audit"]["unsettled"])
    for v in row["meshes"]:
        failed.update(v["nodes"]["failed"] if v["nodes"] else [f["index"] for f in ordered])
    earlier = geometry["earlier"]
    pre = set().union(*(v["six_failed"]+v["pair_failed"] for v in earlier.values()))
    higher = geometry["summary"]
    later = set()
    for v in higher.values():
        for key in ("corrected", "midpoint", "C"):
            t = v["at67"][key]
            later.update(t["missing"]+t["over_thousandth"])
    joint = {}
    engine = failed | invalid
    core = engine | pre
    for name, bad in (("wave_gas", engine), ("through61", core), ("through67", core | later)):
        joint[name] = dict(passed=n-len(bad), failed=sorted(bad))
    for rule in ("difference", "C"):
        misses = set().union(*(v["at71"][rule]["missing"]+v["at71"][rule]["over_tenth"]
                               for v in higher.values()))
        bad = core | later | misses
        joint["through71_"+rule] = dict(passed=n-len(bad), failed=sorted(bad))
    tests.update(wave_gas=not engine, through61=not core, through67=not (core | later))
    tests["geometry"] = {k: v["tests"] for k, v in higher.items()}
    tests["earlier"] = {k: v["tests"] for k, v in earlier.items()}
    print("References", health, "Joint", joint, flush=True)
    finish("results.json", src, write, n=n, checks=health, arms=out, joint=joint, tests=tests,
           scope="Wave plus seven gas ratios on both meshes. Cumulative prime checks require "
           "the fixed fit through 61, all three final 67 estimates and the indicated 71 method "
           "on all relevant references. Reference faults override individual accuracy claims.")


if __name__ == "__main__":
    run(options(__doc__).write)
