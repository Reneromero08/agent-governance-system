"""Audit every state, both reference meshes and the independent fourth root.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from statistics import median
from unittest.mock import patch

import numpy as np

from band198 import ARMS, CEILING, COUNT, LONG, LOW, P, SHORT, WIDTH, check, finish, options, pins, require
from digitbase import micro
from audit192 import wave_score
from choose188 import loan
from counts192 import audit
from forecast198 import LINKS
from gas196 import POINTS, errors, pairs, product, radial
from loss188 import dec
from strict_match import signature_ok
import score194

DATA = (*score194.DATA, "eleven", "short", "long")
SRC = ("score198.py", "reference198.py", "gas_reference196.py", *LINKS,
       *(v for v in score194.SOURCES if not v.endswith(".json")),
       *(n+".json" for n in DATA))


def align(forms, packets, k):
    table = {tuple(micro(f["first"][p-1]) for p in P[:k]): f for f in forms}
    require(len(table) == len(forms) == len(packets), "Ambiguous packet")
    order = [table.pop(tuple(x)) for x in packets]
    require(not table, "Lost packet")
    return order


def cost(rows, k):
    size = 9*(16*WIDTH+1)
    first = sum(9*(4*j+481) for j in range(32, 4*CEILING+1))
    calls = initial = total = local = products = 0
    for row in rows:
        c, w = row["fit"]["cost"], row["fit"]["wide"]
        require(c["initial"] == first and c["calls"] > COUNT and c["minimum_norm"] > 0
                and c["full_width"] == c["calls"]*size
                and first < c["total"] <= c["full_width"], "Global work")
        calls += c["calls"]
        initial += c["initial"]
        total += c["total"]
        local += w["evaluations"]
        products += w["columns"]*size*w["evaluations"]
    return dict(measured=k, calls=calls, initial=initial, global_products=total,
                local_calls=local, local_products=products)


def numbers(row):
    zs = [complex(float(a), float(b)) for a, b in row]
    require(len(zs) == 7 and all(np.isfinite(z) and abs(z) > 0 for z in zs), "Invalid ratio")
    return zs


def stats(xs, threshold, strict=False):
    ok = [v < threshold if strict else v <= threshold for v in xs]
    return dict(median=median(xs), maximum=max(xs), passed=sum(ok))


def measure(arm, packet, prod, form, row, roots, ref):
    k = 12 if arm in LONG else 11
    fit = row["fit"]
    r, w = fit["wide"]["r"], fit["wide"]["inferred"]
    x, receipt = loan([q/10**6 for q in packet])
    require(len(x) == k and receipt == fit["receipt"] and row["used"] == (12 if arm == "twelve" else 11)
            and (w is not None) == (arm in ("project", "inner"))
            and fit["spacing"] == (.01 if arm == "inner" else .02), "Wrong arm")
    require(prod == product(x) and row["ratios"] == radial(row["b"], r), "Reading drift")
    values, baselines, fourth = [], [], []
    for expected, mesh in zip(ref["ratios"], ref["searches"], strict=True):
        truth = numbers(expected)
        values.append(errors(row["ratios"], truth))
        baselines.append(errors(prod, truth))
        fourth.append(float(abs(dec(roots[3])-D(mesh["zeros"][3])))
                      if signature_ok(roots, 4) and len(mesh["zeros"]) == 4 else None)
    return dict(index=form["index"], estimate=r, signed_error=float(dec(r)-dec(form["second_r"])),
                first_error=float(dec(r)-dec(form["r"])), global_error=abs(fit["global_r"]-form["second_r"]),
                error37=abs(w-form["second"][36]) if w is not None else None,
                first37=abs(w-form["first"][36]) if w is not None else None,
                edge=fit["wide"]["edge"], gas=max(values[1]), product=max(baselines[1]),
                errors=values, baseline=baselines, fourth=fourth)


def compare(arm, data, ordered, direct, references, waves, matches, usable):
    label = "long" if arm in LONG else "short"
    observations, bank = data[("public" if arm in LONG else "eleven")], data[label]
    rows = data["predictions"]["rows"][arm]
    full = data["fourths"]["rows"][arm]
    require(bank["rows"][arm] == rows and bank["points"] == data["direct"]["points"]
            == pairs(POINTS[1:]), "Panel or target drift")
    details = [measure(arm, packet, prod, f, row, q["roots"], direct[f["index"]])
               for packet, prod, f, row, q in zip(observations["packets"], bank["products"], ordered,
                                                  rows, full, strict=True)]
    require(len(details) == len(waves), "Missing predictions")
    excluded = [j for j, (row, q) in enumerate(zip(rows, full, strict=True))
                if row["screen"]["unresolved"] or "failed" in q]
    ok = [j for j in range(len(rows)) if j not in excluded]
    counts = audit([rows[j] for j in ok], [full[j] for j in ok])
    counts["unsettled"] = [ordered[j]["index"] for j in excluded]
    verdicts = []
    for i, refs in enumerate(references):
        misses = [u["index"] for u in details if max(u["errors"][i]) >= 1e-5]
        nodes = wave_score(arm, rows, [v["roots"] for v in full], matches[arm], waves,
                           ordered, refs, misses) if usable else None
        verdicts.append(dict(nodes=nodes, misses=sorted(misses),
                             gas=stats([max(u["errors"][i]) for u in details], 1e-5, True),
                             product=stats([max(u["baseline"][i]) for u in details], 1e-5, True)))
    weights = [x["error37"] for x in details if x["error37"] is not None]
    return dict(rows=details, meshes=verdicts, audit=counts, cost=cost(rows, len(observations["primes"])),
                edges=sum(x["edge"] for x in details), parameter=stats([abs(x["signed_error"])
                for x in details], .0001), first=stats([abs(x["first_error"]) for x in details], .0001),
                global_fit=stats([x["global_error"] for x in details], .01),
                weight=stats(weights, .01) if weights else None,
                first_weight=stats([x["first37"] for x in details], .01) if weights else None)


def run(write):
    src = pins(*SRC)
    data = {name: check(name+".json") for name in DATA}
    cat, waves, direct = data["catalogue"], data["waves"]["forms"], data["direct"]
    n = len(cat["forms"])
    with patch.multiple(score194, LOW=LOW, CEILING=CEILING):
        refs, health = score194.coverage(cat, data["public"], direct, waves)
    lookup = {v["index"]: v for v in direct["forms"]}
    earlier = {i: list(map(D, v["searches"][0]["zeros"])) for i, v in lookup.items()}
    health["gas_mesh"] = max(max(errors(v["ratios"][0], numbers(v["ratios"][1])))
                             for v in lookup.values())
    if health["gas_mesh"] > 1e-7:
        health["faults"].append("gas mesh")
    usable = len(refs) == n and all(signature_ok(t["first_three"], 3) for t in waves)
    short = align(cat["forms"], data["eleven"]["packets"], 11)
    long = align(cat["forms"], data["public"]["packets"], 12)
    require(tuple(data["eleven"]["primes"]) == P[:11], "Prime labels")
    combined = data["predictions"]["rows"]
    require(set(combined) == set(data["fourths"]["rows"]) == set(data["matches"]["matches"])
            == set(ARMS), "Arm coverage")
    for a, b in zip(combined["twelve"], combined["drop"], strict=True):
        require(a["fit"] == b["fit"], "Drop changed parameter")
    for a, b in zip(combined["plain"], combined["project"], strict=True):
        require(all(a["fit"][k] == b["fit"][k] for k in ("global_r", "loss", "cost")), "Shared search")
    arms = {}
    for arm in ARMS:
        result = compare(arm, data, short if arm in SHORT else long, lookup,
                         (earlier, refs), waves, data["matches"]["matches"], usable)
        arms[arm] = result
        print(arm, result["meshes"][1], result["parameter"], result["weight"], flush=True)
    tests = dict(catalogue=n >= 10 and data["survey"]["covered"], reference=not health["faults"])
    for key in ("twelve", "drop", "inner"):
        tests[key] = usable and arms[key]["meshes"][1]["nodes"]["end_to_end"] == n
    tests.update(plain_failure=usable and arms["plain"]["meshes"][1]["nodes"]["end_to_end"] < n,
                 smaller=arms["project"]["parameter"]["median"] < arms["plain"]["parameter"]["median"],
                 inner_parameter=arms["inner"]["parameter"]["passed"] == n,
                 inner_weight=arms["inner"]["weight"]["passed"] == n,
                 product11=arms["plain"]["meshes"][1]["product"]["passed"] < n,
                 product12=arms["twelve"]["meshes"][1]["product"]["passed"] < n)
    print(health, tests)
    finish("results.json", src, write, n=n, checks=health, arms=arms, tests=tests,
           scope="Numerical comparison on all admissions. Second grid and second mesh primary.")


if __name__ == "__main__":
    run(options(__doc__).write)
