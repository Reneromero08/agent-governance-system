"""Replay threshold, admissibility, ranking, pairing and independent reference checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from fractions import Fraction as Q

from band192 import ARMS, BUYERS, COARSE, P, require
from compare190 import RULES
from digitbase import digit, micro
from forecast190 import reply
from grade188 import old
from loss188 import dec
from strict_match import signature_ok


def gates(catalogue, direct, waves):
    entries = catalogue["forms"]
    n = len(entries)
    require(n >= 10 and catalogue["minima"] == n+len(catalogue["rejected"]), "Scan incomplete")
    for panel in (entries, direct["forms"], waves):
        require(sorted(e["index"] for e in panel) == list(range(1, n+1)), "Identity coverage")
    require(direct["last_term"] == 47, "Cutoff")
    refs, mesh, wave_errors, faults = {}, [], [], []
    for f in entries:
        require(192 <= f["r"] < 194 and 192 <= f["second_r"] < 194 and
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


def violations(fit, tolerance=Q(0)):
    raw = fit["wide"]["raw"]
    answer = []
    for p, y in zip((41, 43, 47), raw, strict=True):
        z = abs(Q(str(y)))-tolerance
        if z > 0 and p*z.numerator**2 > ((p+1)*z.denominator)**2:
            answer.append(p)
    return answer


def action(plan, control):
    a, b = plan["original"], plan["wide"]
    bad = violations(a)
    high = dec(a["wide"]["defect"]) > D(".000001")
    trigger = high or bool(bad)
    require(plan["H"] == bad and plan["D"] == high and
            plan["margin"] == violations(a, Q(1,100)), "Invalid trigger")
    require((b is not None) == (control or trigger), "Missing or uncharged search")
    if b:
        require(b["receipt"] == a["receipt"], "Search input changed")
    best = resid = "original"
    if trigger:
        improvement = b["wide"]["defect"] < a["wide"]["defect"]
        if high and improvement:
            resid = "wide"
        other = violations(b)
        if (bad and not other) or (bool(bad) == bool(other) and improvement):
            best = "wide"
    expected = dict(joint=best)
    if control:
        expected.update(original="original", wide="wide", residual=resid)
        anchor = b["global_r"] if best == "wide" else a["narrow"]["r"]
        require(plan["anchor"] == anchor and len(plan["spans"]) == len(P), "Ranking anchor")
        j = max(range(len(P)), key=lambda i: abs(Q(str(plan["spans"][i]))))
        require(plan["request"] == dict(two=2, refit=P[j]), "Digit decision")
    require(expected == plan["selected"], "Wrong search choice")
    return trigger


def validate(ordered, packets, choices, replies, ids, rows):
    seen, diff = set(), []
    for f, x, c, d, idx in zip(ordered, packets, choices, replies, ids, strict=True):
        require(set(idx) == set(ARMS) and not seen.intersection(idx.values()), "State reused")
        seen.update(idx.values())
        require(d == reply(f, x, c["request"]), "Digit value")
        require(len(set(idx.values())) == 2+len(set(c["request"].values())), "Purchase sharing")
        action(c, True)
        for m in COARSE:
            r = rows[idx[m]]
            require(r["fit"] == c[c["selected"][m]] and r["purchase"] is None, "Coarse solution")
        for m in BUYERS:
            r = rows[idx[m]]
            plan = r["purchase"]
            action(plan, False)
            require(plan[plan["selected"]["joint"]] == r["fit"], "Revised solution")
        for q, p in zip(x, P, strict=True):
            a, b = f["first"][p-1], f["second"][p-1]
            if q != micro(b) or digit(a, q) != digit(b, q):
                diff.append([f["index"], p])
    require(seen == set(range(len(rows))), "Unassigned forecast")
    require(all(v["violations"] == violations(v["fit"]) for v in rows), "Violation tag")
    return diff


def wave_score(arm, forecasts, fourths, matches, waves, targets, refs, missed):
    # Independently rebuild the eligible graph on the unmasked, complete triples.
    inputs = []
    mask, incomplete = [], []
    for f, z, t in zip(forecasts, fourths, targets, strict=True):
        v = f["triple"]["roots"]
        require(v == z[:3], "Forecast drift")
        if arm in ("joint", *BUYERS) and violations(f["fit"]):
            mask.append(t["index"])
            v = []
        if len(z) < 4:
            incomplete.append(t["index"])
        inputs.append(v)
    keep = [j for j, row in enumerate(inputs) if signature_ok(row, 3)]
    pairs = old.reciprocal(waves, [inputs[j] for j in keep])
    remapped = {k: [[i, keep[j], *v] for i, j, *v in values] for k, values in pairs.items()}
    require(remapped == matches == old.decide([w["first_three"] for w in waves], inputs), "Match drift")
    assigned = {j: waves[i]["index"] for i, j in matches["pairs"]}
    correct = {t["index"] for j, t in enumerate(targets) if assigned.get(j) == t["index"]}
    errors = {t["index"]: abs(dec(v[3])-refs[t["index"]][3])
              for t, v in zip(targets, fourths, strict=True)
              if signature_ok(v, 4) and t["index"] not in mask}
    tight = {i for i, e in errors.items() if e <= D(".001")}
    looser = {i for i, e in errors.items() if e <= D(".03")}
    passed = correct.intersection(tight).difference(missed)
    return dict(correct=len(correct), wrong=len(assigned)-len(correct),
                abstained=len(inputs)-len(assigned), masked=mask, incomplete=incomplete,
                both_03=len(correct & looser), both_001=len(correct & tight),
                fourth_03=len(looser), fourth_001=len(tight),
                maximum=float(max(errors.values())) if errors else None,
                end_to_end=len(passed), failed=sorted({t["index"] for t in targets}-passed))
