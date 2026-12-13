"""Grade the joint search, wide control, telemetry and one-digit trials on every packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter

from band192 import ARMS, BUYERS, P, check, finish, options, pins, require
from forecast192 import LINKS
from audit192 import gates, validate, wave_score
from exchange188 import align
from counts192 import audit
from grade188 import old
from loss188 import compare, dec, describe, mean2

DATA = ("catalogue", "public", "choices", "replies", "predictions", "waves",
        "matches", "fourths", "direct")


def decisions(plans, targets):
    ids = lambda key: {t["index"] for t, p in zip(targets, plans, strict=True) if p[key]}
    h, d, b = map(ids, ("H", "D", "margin"))
    return dict(hecke=sorted(h), margin=sorted(b), residual=sorted(d), joint=sorted(h | d),
                only_hecke=sorted(h-d), only_residual=sorted(d-h))


def run(write):
    src = pins("score192.py", "counts192.py", "audit192.py", "grade188.py", "loss188.py", "compare190.py",
               *LINKS, "../node_guard/check_guard.py", "../node_guard/score_guard.py",
               "../hidden_47/score.py", "../hidden_47/nodes47.py", "../hidden_41/audit41.py",
               *(k+".json" for k in DATA))
    cat, coarse, requests, replies, pred, wave, matches, after, direct = [check(k+".json") for k in DATA]
    packets, plans, digits = coarse["packets"], requests["rows"], replies["rows"]
    ids, outcomes, waves = pred["ids"], pred["outcomes"], wave["forms"]
    n = len(ids)
    require(tuple(coarse["primes"]) == P and set(matches["matches"]) == set(ARMS), "Labels")
    refs, health = gates(cat, direct, waves)
    ordered = align(cat["forms"], packets)
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41, 43, 47)])
               for f in ordered]
    disagreement = validate(ordered, packets, plans, digits, ids, outcomes)
    certificates = audit(outcomes, after["outcomes"])

    triggers = decisions(plans, targets)
    details = [dict(index=f["index"], selected=c["request"]["refit"], error47={}, radius_error={})
               for f, c in zip(ordered, plans, strict=True)]
    weights, nodes, losses, costs, paid, violations = {}, {}, {}, {}, {}, {}
    for k in ARMS:
        rows = [outcomes[j[k]] for j in ids]
        final = [after["outcomes"][j[k]]["roots"] for j in ids]
        raw = [r["fit"]["wide"]["raw"] for r in rows]
        weights[k] = old.fields(targets, raw, ("x41", "x43", "x47"))
        nodes[k] = wave_score(k, rows, final, matches["matches"][k], waves, targets,
                              refs, weights[k]["missed"])
        violations[k] = sorted(t["index"] for t, r in zip(targets, rows, strict=True) if r["violations"])
        losses[k] = [dec(v[2])-t["values"][2] for t, v in zip(targets, raw, strict=True)]
        for f, r, e, entry in zip(ordered, rows, losses[k], details, strict=True):
            entry["error47"][k] = float(e)
            entry["radius_error"][k] = float(dec(r["fit"]["wide"]["r"])-dec(f["second_r"]))
        narrow = n*int(k != "wide") + n*int(k in BUYERS)
        full = dict(original=0, residual=len(triggers["residual"]), wide=n).get(k, len(triggers["joint"]))
        if k in BUYERS:
            q = paid[k] = decisions([r["purchase"] for r in rows], targets)
            full += len(q["joint"])
            q["flipped"] = sorted(set(q["joint"]) ^ set(triggers["joint"]))
        costs[k] = dict(narrow=narrow, wide=full, full=narrow+full,
                        local_corrections=narrow+full, probes=24*n*int(k == "refit"),
                        replies=n*int(k in BUYERS))

    missed = set(weights["original"]["missed"])
    accuracy = {k: dict(hit=sorted(set(triggers[k]) & missed),
                        miss=sorted(missed-set(triggers[k])), extra=sorted(set(triggers[k])-missed))
                for k in ("hecke", "margin", "residual", "joint")}
    paired = {a+"_vs_"+b: compare(losses[a], losses[b]) for a, b in
              (("joint", "original"), ("joint", "wide"), ("joint", "residual"),
               ("two", "joint"), ("refit", "joint"), ("two", "refit"))}
    stats = {k: describe(v) for k, v in losses.items()}
    tests = dict(detect=(not accuracy["joint"]["miss"]) if missed else None,
                 extra_success=(nodes["joint"]["end_to_end"] > nodes["residual"]["end_to_end"]
                                if triggers["only_hecke"] else None),
                 every=nodes["joint"]["end_to_end"] == n,
                 comparison=nodes["joint"]["end_to_end"] >= nodes["wide"]["end_to_end"],
                 fewer_wide=costs["joint"]["wide"] < n,
                 two_better=mean2(losses["two"]) < mean2(losses["refit"]))
    for k in BUYERS:
        tests[k+"_accuracy"] = 20*stats[k]["passed"] >= 19*n
        tests[k+"_retention"] = set(nodes[k]["failed"]) <= set(nodes["joint"]["failed"])
    print("Checks", health, certificates, "digits", disagreement)
    print("Detectors", accuracy)
    for k in ARMS:
        print(k, stats[k], nodes[k]["end_to_end"], costs[k])
    print("Tests", tests, paired["two_vs_refit"])
    finish("results.json", src, write, n=n, criteria=tests, checks=health, audit=certificates,
           differences=disagreement, choices=Counter(str(c["request"]["refit"]) for c in plans),
           attempts=triggers, detector=accuracy, paid=paid, costs=costs, remaining=violations,
           weights=weights, losses=stats, comparisons=paired, nodes=nodes, rows=details,
           passed=not health["faults"] and all(v is True for v in tests.values()))


if __name__ == "__main__":
    run(options(__doc__).write)
