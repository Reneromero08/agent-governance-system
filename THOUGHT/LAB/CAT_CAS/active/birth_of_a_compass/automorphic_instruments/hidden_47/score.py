"""Reveal the fresh transfer once the three-root decisions and fourths are fixed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from decimal import Decimal as D
from statistics import median

from base47 import ARMS, P, check, finish, options, pins, require
from nodes47 import decide
from audit41 import reciprocal
from strict_match import signature_ok

INPUTS = ("forecasts", "matches", "prefixes", "fits", "waves", "references", "labels", "candidates")


def number(v):
    return D(str(v))


def stats(errors):
    return dict(mean=float(sum(errors)/len(errors)), maximum=float(max(errors)),
                median=float(median(errors)))


def fields(truth, estimates, names):
    out, misses = {}, set()
    for j, name in enumerate(names):
        gaps = {row["index"]: abs(number(x[j])-row["values"][j])
                for row, x in zip(truth, estimates, strict=True)}
        failed = [idx for idx in gaps if gaps[idx] > D(".01")]
        misses.update(failed)
        out[name] = dict(**stats(list(gaps.values())), within=len(gaps)-len(failed), missed=failed,
                         worst=max(gaps, key=gaps.get))
    return dict(errors=out, joint=len(truth)-len(misses), missed=sorted(misses))


def gates(forms, refs, wave, labels):
    ids = {f["index"] for f in forms}
    for group in (refs, wave, labels):
        require(len(ids) == len(group) == len(forms) and ids == {t["index"] for t in group},
                "State coverage")
    zeros, mesh, wave_gaps = {}, [], []
    faults = [[t["index"], "labels"] for t in labels if t["flagged"]]
    for t in refs:
        i = t["index"]
        a, b = [list(map(D, m["zeros"])) for m in t["searches"]]
        require(all(signature_ok(v, 4) for v in (a, b)), "Reference order")
        zeros[i] = b
        mesh.append(max(abs(x-y) for x, y in zip(a, b, strict=True)))
        if mesh[-1] > D(".000001"):
            faults.append([i, "mesh"])
    for w in wave:
        i = w["index"]
        triple = w["first_three"]
        require(w["receipt"]["before"] == w["receipt"]["after"], "Wave restoration")
        require(signature_ok(triple, 3), "Incomplete wave")
        wave_gaps.append(max(abs(number(x)-y) for x, y in zip(triple, zeros[i][:3], strict=True)))
        if wave_gaps[-1] >= D(".001"):
            faults.append([i, "wave"])
    return zeros, dict(mesh=float(max(mesh)), wave=float(max(wave_gaps)),
                       grid47=max(t["gap"] for t in labels),
                       replay45=max(max(t[s]["max45"] for s in ("first", "second")) for t in labels),
                       faults=faults)


def align(forms, labels, packets):
    z = {t["index"]: number(t["second"]["value"]) for t in labels}
    lookup = {}
    for t in forms:
        p = tuple(format(t["first"][prime-1], ".6f") for prime in P)
        require(p not in lookup, "Duplicate input")
        lookup[p] = dict(index=t["index"], r=number(t["second_r"]),
                         values=(number(t["second"][40]), number(t["second"][42]), z[t["index"]]))
    targets = [lookup.pop(tuple(v)) for v in packets]
    require(not lookup, "Missing row")
    return targets


def grade_nodes(rows, pairs, z, wave, targets, refs, miss):
    require(all(q[:3] == t for t, q in zip(rows, z, strict=True)), "Triple drift")
    require(pairs == decide([w["first_three"] for w in wave], rows) == reciprocal(wave, z),
            "Reciprocal audit")
    assigned = {j: wave[i]["index"] for i, j in pairs["pairs"]}
    errors, correct, ordinary, tight, failures = {}, set(), set(), set(), []
    for j, (v, t) in enumerate(zip(z, targets, strict=True)):
        idx = t["index"]
        if assigned.get(j) == idx:
            correct.add(idx)
        if signature_ok(v, 4):
            gap = abs(number(v[3])-refs[idx][3])
            errors[idx] = gap
            if gap <= D(".03"):
                ordinary.add(idx)
            if gap <= D(".001"):
                tight.add(idx)
        if idx not in correct or idx not in tight:
            failures.append(dict(index=idx, assigned=assigned.get(j), gap=str(errors.get(idx))))
    return dict(correct=len(correct), wrong=len(assigned)-len(correct), abstained=len(z)-len(assigned),
                fourth_03=len(ordinary), fourth_001=len(tight), both_03=len(correct & ordinary),
                both_001=len(correct & tight), end_to_end=len((correct & tight)-set(miss)),
                failures=failures, **stats(list(errors.values()))), errors


def run(write):
    frozen = pins("score.py", "nodes47.py", "../hidden_41/audit41.py", "../hardening/strict_match.py",
                  *(k+".json" for k in INPUTS))
    forecasts, assignments, inputs, fits, waves, direct, labels, candidates = [
        check(k+".json") for k in INPUTS]
    wave, rows, packets = waves["forms"], fits["rows"], inputs["packets"]
    n = len(rows)
    require(10 <= n == len(packets) == len(forecasts["rows"]) and tuple(inputs["primes"]) == P,
            "Coverage or packet error")
    refs, health = gates(candidates["forms"], direct["forms"], wave, labels["forms"])
    targets = align(candidates["forms"], labels["forms"], packets)
    require(all(t["receipt"]["before"] == t["receipt"]["after"] for t in rows), "Input tape")
    flags = [t["index"] for t, row in zip(targets, rows, strict=True)
             if max(row["train"], row["held"]) > 1e-6]
    dr = stats([abs(number(row["r"])-t["r"]) for t, row in zip(targets, rows, strict=True)])
    fields_by_arm, nodes, errors = {}, {}, {}
    for arm in ARMS:
        weight = fields(targets, [t["raw"][arm] for t in rows], ("x41", "x43", "x47"))
        fields_by_arm[arm] = weight
        nodes[arm], errors[arm] = grade_nodes(
            [r["triples"][arm] for r in rows], assignments["matches"][arm],
            [v[arm] for v in forecasts["rows"]], wave, targets, refs, weight["missed"])
    a = fields_by_arm["three"]
    comparisons = {f"{k}_vs_{arm}": a["errors"][k]["mean"] < fields_by_arm[arm]["errors"][k]["mean"]
                   for k in ("x41", "x43") for arm in ("pair", "all")}
    wins = sum(errors["three"][idx] < errors["pair"][idx]
               for idx in errors["three"].keys() & errors["pair"].keys())
    tests = dict(weight_95=20*a["joint"] >= 19*n, **comparisons,
                 matched_and_03=nodes["three"]["both_03"] == n,
                 fourth_001=nodes["three"]["fourth_001"] == n,
                 zero_limit=4*nodes["zero"]["fourth_001"] <= 3*n)
    print("n", n, "checks", health, "flags", flags, "radius", dr, "criteria", tests)
    for k in ARMS:
        print(k, [(x["within"], x["mean"], x["maximum"]) for x in fields_by_arm[k]["errors"].values()],
              {a: v for a, v in nodes[k].items() if a != "failures"})
    print("All three", a["joint"], "misses", a["missed"], "fourth wins", wins)
    finish("results.json", frozen, write, n=n, checks=health, flags=flags, radius=dr,
           weights=fields_by_arm, nodes=nodes, wins=wins, criteria=tests,
           all_weights=a["joint"] == n, passed=not health["faults"] and all(tests.values()))


if __name__ == "__main__":
    run(options(__doc__).write)
