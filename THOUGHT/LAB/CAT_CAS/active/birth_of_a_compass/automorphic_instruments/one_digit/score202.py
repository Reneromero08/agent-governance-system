"""Check the matched identities, all references and missing outputs for all readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from unittest.mock import patch

from band202 import RULES, CEILING, LOW, check, finish, options, pins, require
from gas196 import POINTS, pairs
from forecast202 import ARMS, LINKS
from score200 import evaluate
from mesh198 import discrepancy
from score198 import align
import score194

DATA = (*score194.DATA, "eleven", "geometry")
SRC = ("score202.py", "score200.py", "reference202.py", "reference198.py", "geometry202.py", "mesh198.py", "gas_reference196.py",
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
    out = {}
    for k in ARMS:
        out[k] = evaluate(k, data, ordered, lookup, (first, refs))
        print(k, out[k]["meshes"][1], flush=True)
    geometry = data["geometry"]
    tests = dict(catalogue=n >= 10 and data["survey"]["covered"], reference=not health["faults"],
                 product=all(v["product"]["passed"] == 0 for v in out["full"]["meshes"]),
                 geometry=all(all(t["tests"].values()) for t in geometry["results"].values()))
    joint = {}
    for k, row in out.items():
        waves_failed = set()
        for i, v in enumerate(row["meshes"]):
            waves_failed.update(v["nodes"]["failed"] if v["nodes"] else [f["index"] for f in ordered])
            waves_failed.update(t["index"] for t in row["rows"] if t["fourth"] is None
                                or t["fourth"][i] is None or t["fourth"][i] >= .001)
        waves_failed.update(row["audit"]["unsettled"])
        if k == "full":
            prime_failed = set().union(*(v["failed"] for v in geometry["results"].values()))
        else:
            prime_failed = {t["index"] for t in geometry["rows"] if not t["estimates"] or
                            abs(t["attempts"][-1]["r"]) > .0001 or abs(t["attempts"][-1]["w"]) > .01}
        combined = waves_failed | prime_failed
        joint[k] = dict(wave_failed=sorted(waves_failed), prime_failed=sorted(prime_failed),
                        passed=n-len(combined), failed=sorted(combined))
    tests["wave_full"] = not joint["full"]["wave_failed"]
    tests["joint_full"] = tests["reference"] and joint["full"]["passed"] == n
    print(health, tests, joint)
    finish("results.json", src, write, n=n, checks=health, arms=out, joint=joint, tests=tests,
           scope="Both meshes. Full tests all hidden weights on both grids, anchor tests r and 37 on grid two.")


if __name__ == "__main__":
    run(options(__doc__).write)
