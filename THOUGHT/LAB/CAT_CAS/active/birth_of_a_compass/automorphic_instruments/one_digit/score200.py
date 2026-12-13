"""Check the matched identities, all references and missing outputs for all readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from statistics import median
from unittest.mock import patch

from band200 import CEILING, LOW, check, finish, options, pins, require
from audit192 import wave_score
from counts192 import audit
from gas196 import POINTS, errors, pairs, product, radial
from guard200 import ARMS, LINKS
from mesh198 import discrepancy
from score198 import align, numbers, stats
from strict_match import signature_ok
import score194

DATA = (*score194.DATA, "eleven", "geometry", "choices")
SRC = ("score200.py", "reference200.py", "geometry200.py", "mesh198.py", "gas_reference196.py",
       *LINKS, *(k for k in score194.SOURCES if not k.endswith(".json")), *(n+".json" for n in DATA))


def measure(f, packet, pred, root, ref, item):
    truth = [numbers(t) for t in ref["ratios"]]
    control = product([v/1e6 for v in packet])
    require(control == item["product"], "Finite product drift")
    out = dict(index=f["index"], control=[max(errors(control, z)) for z in truth],
               abstained=pred["abstained"], ratios=None, gas=None, fourth=None)
    if pred["abstained"]:
        require(root["roots"] == pred["triple"]["roots"] == [], "Abstention changed")
        return out
    require(pred["used"] == 11 and radial(pred["b"], pred["fit"]["wide"]["r"]) == pred["ratios"],
            "Changed wave input or ratios")
    vals = [errors(pred["ratios"], z) for z in truth]
    out.update(ratios=vals, gas=[max(row) for row in vals])
    if signature_ok(root["roots"], 4):
        out["fourth"] = [float(abs(D(str(root["roots"][3]))-D(j["zeros"][3])))
                         if len(j["zeros"]) == 4 else None for j in ref["searches"]]
    return out


def evaluate(k, data, ordered, direct, refs):
    waves = data["waves"]["forms"]
    bank = data["predictions"]
    predictions = bank["rows"][k]
    roots = data["fourths"]["rows"][k]
    matches = data["matches"]["matches"][k]
    packets = data["eleven"]["packets"]
    cases = [measure(f, p, t, z, direct[f["index"]], det) for f, p, t, z, det in
             zip(ordered, packets, predictions, roots, bank["details"], strict=True)]
    actual = [j for j, t in enumerate(predictions) if not t["abstained"]]
    ok = [j for j in actual if not predictions[j]["screen"]["unresolved"] and "failed" not in roots[j]]
    checked = audit([predictions[j] for j in ok], [roots[j] for j in ok])
    checked["unsettled"] = [ordered[j]["index"] for j in actual if j not in ok]
    meshes = []
    for i, target in enumerate(refs):
        valid = len(target) == len(ordered) and all(signature_ok(x, 4) for x in target.values())
        gas = [v["gas"][i] for v in cases if not v["abstained"]]
        misses = [t["index"] for t in cases if t["abstained"] or t["gas"][i] >= 1e-5]
        nodes = (wave_score(k, predictions, [z["roots"] for z in roots], matches,
                            waves, ordered, target, misses) if valid else None)
        meshes.append(dict(nodes=nodes, gas=stats(gas, 1e-5, True), misses=sorted(misses),
                           product=stats([t["control"][i] for t in cases], 1e-5, True)))
    return dict(rows=cases, meshes=meshes, audit=checked)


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
    with patch.multiple(score194, LOW=LOW, CEILING=CEILING):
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
    common = [i for i, t in enumerate(data["geometry"]["rows"]) if t["common"]]
    main, old = [median(out[k]["rows"][j]["gas"][1] for j in common)
                 for k in ("adaptive", "anchor")]
    tests = dict(catalogue=n >= 10 and data["survey"]["covered"], reference=not health["faults"],
                 product=out["anchor"]["meshes"][1]["product"]["passed"] == 0,
                 gas_change_common=abs(main/old-1) < .02)
    rescued = [ordered[i]["index"] for i in data["choices"]["triggered"]]
    joint = {}
    for k in ARMS:
        faults = [t["index"] for t in data["geometry"]["rows"] if k not in t["available"]
                  or abs(t["available"][k]["r"]["error"]) > .0001
                  or abs(t["available"][k]["w"]["error"]) > .01]
        nodes = out[k]["meshes"][1]["nodes"]
        failed = set(nodes["failed"]) if nodes else {t["index"] for t in ordered}
        joint[k] = dict(failed=sorted(failed | set(faults)), passed=n-len(failed | set(faults)))
        tests[k] = joint[k]["passed"] == n
    tests["retry"] = bool(rescued) and not set(rescued).intersection(joint["guard"]["failed"])
    tests["preserved"] = set(joint["guard"]["failed"]) <= set(joint["adaptive"]["failed"])
    print(health, tests, joint)
    finish("results.json", src, write, n=n, checks=health, arms=out, joint=joint, tests=tests,
           retried=rescued, gas_change_common=main/old-1, common=len(common),
           scope="Primary scores remain separate from the later guard. Original mesh faults stand.")


if __name__ == "__main__":
    run(options(__doc__).write)
