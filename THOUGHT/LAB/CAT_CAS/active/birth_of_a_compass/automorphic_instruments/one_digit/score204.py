"""Evaluate both original panels and the supplementary two-packet rescue on both meshes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from unittest.mock import patch

from band204 import RULES, CEILING, LOW, check, finish, options, pins, require
from gas196 import POINTS, pairs
from compare204 import ARMS, LINKS, combine
from strict_match import signature_ok
from score200 import evaluate
from mesh198 import discrepancy
from score198 import align
import score194

DATA = (*score194.DATA, "eleven", "geometry")
SRC = ("score204.py", "score200.py", "reference204.py", "reference198.py", "grade204.py", "weights204.py", "score198.py", "mesh198.py", "gas_reference196.py",
       *LINKS, *(k for k in score194.SOURCES if not k.endswith(".json")), *(n+".json" for n in DATA))


def run(write):
    src = pins(*SRC)
    data = {k: check(k+".json") for k in DATA}
    data["predictions"] = combine(data["predictions"], check("rescue.json"))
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
    tests = dict(catalogue=n >= 10 and data["survey"]["covered"], reference=not health["faults"],
                 product=all(v["product"]["passed"] == 0 for v in out["fixed"]["meshes"]),
                 geometry=all(all(t["tests"].values()) for t in geometry["results"]["fixed"].values()))
    reference_failures = {q[0] for q in health["faults"]}
    joint = {}
    for k, row in out.items():
        failed = set(row["audit"]["unsettled"])
        for v in row["meshes"]:
            failed.update(v["nodes"]["failed"] if v["nodes"] else [f["index"] for f in ordered])
        if k == "anchor":
            prime_failed = {t["index"] for t in geometry["anchor"] if t["abstained"] or
                            abs(t["r"]) > .0001 or abs(t["w"]) > .01}
        else:
            prime_failed = set().union(*(v["failed"] for v in geometry["results"][k].values()))
        combined = failed | prime_failed | reference_failures
        joint[k] = dict(wave_failed=sorted(failed), prime_failed=sorted(prime_failed),
                        passed=n-len(combined), failed=sorted(combined))
    for k in ("anchor", "fixed"):
        tests[k+"_wave"] = tests["reference"] and not joint[k]["wave_failed"]
    tests["fixed_joint"] = joint["fixed"]["passed"] == n
    subjects = [t["index"] for t in geometry["replacements"]]
    secondary = dict(subjects=subjects, joint=joint["runner"]["passed"] == n,
                     recovered=sorted(set(subjects)-set(joint["runner"]["failed"])))
    print(health, tests, joint, secondary)
    finish("results.json", src, write, n=n, checks=health, arms=out, joint=joint, tests=tests,
           secondary=secondary, scope="Both meshes. Fixed and runner include all six targets on both grids. "
           "Additional anchor diagnostics on grid two. Runner replaces only primary abstentions.")


if __name__ == "__main__":
    run(options(__doc__).write)
