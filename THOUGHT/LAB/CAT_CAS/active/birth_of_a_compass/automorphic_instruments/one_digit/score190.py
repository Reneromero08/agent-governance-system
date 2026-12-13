"""Audit restart decisions, all losses and the unchanged independent zero test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from decimal import Decimal as D

from band190 import ARMS, P, check, finish, options, pins, require
from compare190 import RULES
from digitbase import digit, micro
from exchange188 import align
from forecast190 import LINKS, reply
from grade188 import audit, grade_nodes, old
from loss188 import compare, dec, describe, mean2
from reopen import LIMIT
from strict_match import signature_ok

DATA = ("catalogue", "public", "choices", "replies", "predictions", "waves",
        "matches", "fourths", "direct")


def gates(catalogue, direct, waves):
    entries = catalogue["forms"]
    n = len(entries)
    require(n >= 10 and catalogue["minima"] == n+len(catalogue["rejected"]), "Scan incomplete")
    for panel in (entries, direct["forms"], waves):
        require(sorted(e["index"] for e in panel) == list(range(1, n+1)), "Identity coverage")
    require(direct["last_term"] == 47, "Cutoff")
    refs, mesh, wave_errors, faults = {}, [], [], []
    for f in entries:
        require(190 <= f["r"] < 192 and 190 <= f["second_r"] < 192 and
                max(abs(f["r"]-f["second_r"]), f["first_residual"], f["second_residual"]) <= 1e-6
                and max(f["hecke"], f["coefficient_gap"]) <= 1e-5, "State admission")
    for row in direct["forms"]:
        i = row["index"]
        require(tuple(tuple(s["rule"]) for s in row["searches"]) == RULES, "Integration changed")
        a, b = [list(map(D, v["zeros"])) for v in row["searches"]]
        require(signature_ok(a, 4) and signature_ok(b, 4), "Incomplete direct signatures")
        refs[i] = b
        mesh.append(max(abs(x-y) for x, y in zip(a, b, strict=True)))
        if mesh[-1] > D(".000001"):
            faults.append([i, "mesh"])
    for wave in waves:
        i, z = wave["index"], wave["first_three"]
        receipt = wave["receipt"]
        require(receipt["before"] == receipt["after"] and receipt["changed"] > 0
                and signature_ok(z, 3), "Wave restoration or order")
        wave_errors.append(max(abs(dec(x)-y) for x, y in zip(z, refs[i][:3], strict=True)))
        if wave_errors[-1] >= D(".001"):
            faults.append([i, "wave"])
    return refs, dict(mesh=float(max(mesh)), wave=float(max(wave_errors)), faults=faults,
                      coefficient=max(e["coefficient_gap"] for e in entries),
                      hecke=max(e["hecke"] for e in entries))


def action(original, result, decision):
    trial = original["wide"]["defect"] > LIMIT
    require(decision["attempted"] == trial, "Restart trigger")
    improves = trial and decision["trial"]["defect"] < original["wide"]["defect"]
    require(decision["changed"] == improves and result["wide"] ==
            (decision["trial"] if improves else original["wide"]), "Wide choice")
    require(result["narrow"] == original["narrow"] and
            decision["anchor"] == (decision["global_r"] if improves else original["narrow"]["r"]),
            "Origin drift")
    return trial


def validate(rows, ids, ordered, packets, choices, replies):
    seen, diff = set(), []
    for f, x, c, d, idx in zip(ordered, packets, choices, replies, ids, strict=True):
        require(set(idx) == set(ARMS) and not seen.intersection(idx.values()), "Identity reuse")
        seen.update(idx.values())
        require(len(set(idx.values())) == 1+int(c["action"]["changed"])+len(set(c["request"].values())),
                "Duplicate charge")
        require(d == reply(f, x, c["request"]), "Paid reply drift")
        require(all(rows[idx[m]]["fit"] == c[m] for m in ARMS[:2]), "Original forecast")
        action(c["original"], c["restart"], c["action"])
        require(c["request"]["refit"] == P[max(range(len(P)), key=lambda j: abs(c["spans"][j]))],
                "Refit choice")
        for m in ARMS[2:]:
            outcome = rows[idx[m]]
            action(outcome["paid_original"], outcome["fit"], outcome["action"])
        for q, p in zip(x, P, strict=True):
            a, b = f["first"][p-1], f["second"][p-1]
            if q != micro(b) or digit(a, q) != digit(b, q):
                diff.append([f["index"], p])
    require(seen == set(range(len(rows))), "Unassigned forecast")
    return diff


def run(write):
    src = pins("score190.py", "compare190.py", "grade188.py", "loss188.py", *LINKS,
               "../node_guard/check_guard.py", "../node_guard/score_guard.py", "../hidden_47/score.py",
               "../hidden_47/nodes47.py", "../hidden_41/audit41.py", *(k+".json" for k in DATA))
    cat, inputs, requests, answers, pred, wave, matches, last, direct = [check(s+".json") for s in DATA]
    packets, choices = inputs["packets"], requests["rows"]
    n = len(packets)
    require(tuple(inputs["primes"]) == P, "Input order")
    rows, ids, after, waves = pred["outcomes"], pred["ids"], last["outcomes"], wave["forms"]
    refs, health = gates(cat, direct, waves)
    ordered = align(cat["forms"], packets)
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41, 43, 47)])
               for f in ordered]
    differences = validate(rows, ids, ordered, packets, choices, answers["rows"])
    certificate = audit(rows, after)
    errors, weights, nodes, flags, remaining, attempts, changes = {}, {}, {}, {}, {}, {}, {}
    detail = [dict(index=f["index"], selected=c["request"]["refit"], errors={}, radius_error={})
              for f, c in zip(ordered, choices, strict=True)]
    for m in ARMS:
        arm = [rows[id_[m]] for id_ in ids]
        actions = [c["action"] if m == "restart" else t["action"] for t, c in zip(arm, choices)]
        attempts[m] = [f["index"] for f, s in zip(ordered, actions) if s and s["attempted"]]
        changes[m] = [f["index"] for f, s in zip(ordered, actions) if s and s["changed"]]
        flags[m] = [f["index"] for f, a in zip(ordered, arm) if a["fit"]["narrow"]["flag"]]
        remaining[m] = [f["index"] for f, a in zip(ordered, arm) if a["fit"]["wide"]["defect"] > LIMIT]
        raw = [a["fit"]["wide"]["raw"] for a in arm]
        weights[m] = old.fields(targets, raw, ("x41", "x43", "x47"))
        errors[m] = [dec(v[2])-t["values"][2] for v, t in zip(raw, targets, strict=True)]
        for row, a, e, f in zip(detail, arm, errors[m], ordered, strict=True):
            row["errors"][m] = float(e)
            row["radius_error"][m] = float(dec(a["fit"]["wide"]["r"])-dec(f["second_r"]))
        nodes[m] = grade_nodes([v["triple"]["roots"] for v in arm], matches["matches"][m],
                               [after[id_[m]]["roots"] for id_ in ids], waves, targets, refs,
                               weights[m]["missed"])
    rejected = set(weights["original"]["errors"]["x47"]["missed"])
    losses = {m: describe(e) for m, e in errors.items()}
    comparisons = {a+"_vs_"+b: compare(errors[a], errors[b]) for a, b in
                   (("restart", "original"), ("refit", "two"), ("refit", "restart"))}
    new_misses = sorted(set(weights["restart"]["errors"]["x47"]["missed"])-rejected)
    tests = dict(miss=bool(rejected),
                 triggered=rejected <= set(attempts["restart"]) if rejected else None,
                 improved=mean2(errors["restart"]) < mean2(errors["original"]),
                 restart=nodes["restart"]["end_to_end"] == n,
                 beats_two=mean2(errors["refit"]) < mean2(errors["two"]),
                 beats_restart=mean2(errors["refit"]) < mean2(errors["restart"]),
                 accuracy=20*losses["refit"]["passed"] >= 19*n,
                 refit=nodes["refit"]["end_to_end"] == n)
    print("states", n, "checks", health, "tests", tests)
    print("attempts", attempts, "new misses", new_misses, "disagreements", differences)
    for m in ARMS:
        print(m, losses[m], "total", nodes[m]["end_to_end"])
    print(comparisons)
    finish("results.json", src, write, n=n, criteria=tests, passed=not health["faults"] and all(tests.values()),
           checks=health, differences=differences, audit=certificate, flags=flags, attempts=attempts,
           changes=changes, remaining=remaining, new_misses=new_misses, losses=losses,
           choices=Counter(str(c["request"]["refit"]) for c in choices), rows=detail,
           comparisons=comparisons, nodes=nodes, weights=weights)


if __name__ == "__main__":
    run(options(__doc__))
