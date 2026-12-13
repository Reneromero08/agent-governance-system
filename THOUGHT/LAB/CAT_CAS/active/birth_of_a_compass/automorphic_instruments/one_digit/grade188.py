"""Score the sealed wave matches, held-out zeros and one-digit intervention menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
from fractions import Fraction as Q

from digitbase import ARMS, P, check, finish, older, options, pins, require
from compare188 import RULES
from exchange188 import align, reply
from forecast188 import LINKS
from check_guard import Enclosure, validate, polarity, D as END, T, H
from score_guard import old
from loss188 import ablations, dec
from strict_match import signature_ok

DATA = ("catalogue", "public", "choices", "replies", "predictions", "waves",
        "matches", "fourths", "alternatives", "direct", "proof")


def gates(catalogue, direct, waves):
    entries = catalogue["forms"]
    n = len(entries)
    require(n >= 10 and catalogue["minima"] == n+len(catalogue["rejected"]), "Scan incomplete")
    for panel in (entries, direct["forms"], waves):
        require(sorted(e["index"] for e in panel) == list(range(1, n+1)), "Identity coverage")
    require(direct["last_term"] == 47, "Cutoff")
    refs, mesh, wave_errors, faults = {}, [], [], []
    for f in entries:
        require(188 <= f["r"] < 190 and 188 <= f["second_r"] < 190 and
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


def empty(w, screen, z):
    """The archived verifier requires four roots. A certified empty wave fails the task."""
    require(z == dict(resolved=[], roots=[]) and screen["count"] == screen["unresolved"] == 0
            and screen["coarse"] == 0, "Expected a resolved zero count")
    leaves = screen["leaves"]
    edges = {v[0] for v in leaves} | {END}
    require(screen["samples"] == len(leaves) and set(range(0, END+1, H)) <= edges, "Mesh")
    offset = 0
    for l, r, count, a, b, m in leaves:
        h = r-l
        require(all(type(q) is int for q in (l, r, count, a, b, m)) and l == offset
                and H//2**18 <= h <= H and h & (h-1) == 0 and l % h == count == 0, "Tiling")
        offset = r
        for v, floor in ((l, a), (r, b)):
            lo, hi = w.point(v)
            require((v == floor == 0) or 0 < floor <= max(lo, -hi), "Unproved floor")
            if v not in (0, END):
                step = min(H, v & -v)
                require({v-step, v+step} <= edges, "Unknown neighbor")
        lower = min(w.global2, max(w.curvature(l), w.curvature(r))+w.global4*Q(h, T)**2/8)
        require(m >= lower and (not l or polarity(w.point(l)) == polarity(w.point(r))), "Crossing")
        k = Q(m, 2)*Q(h, T)**2
        require(k < a+b or (k-a-b)**2 < 4*a*b, "Unsafe")
    require(offset == END, "Terminal edge")
    return []


def grade_nodes(triples, assigned, z, waves, truth, refs, missed):
    # Empty signatures have no incident edge. Independently check the induced
    # graph on nonempty triples, then restore indices, including abstentions.
    require(triples == [v[:3] for v in z], "Prefix")
    ids = [j for j, row in enumerate(z) if row]
    checked = old.reciprocal(waves, [z[j] for j in ids])
    remapped = {name: [[i, ids[j], *v] for i, j, *v in rows] for name, rows in checked.items()}
    require(assigned == remapped == old.decide([w["first_three"] for w in waves], triples),
            "Pair audit")
    target = {j: waves[i]["index"] for i, j in assigned["pairs"]}
    errors, good, missing = {}, set(), []
    for j, (v, f) in enumerate(zip(z, truth, strict=True)):
        i = f["index"]
        if not v:
            missing.append(i)
            continue
        require(signature_ok(v, 4), "Root ordering")
        if target.get(j) == i:
            good.add(i)
        errors[i] = abs(dec(v[3])-refs[i][3])
    ok = {i for i, d in errors.items() if d <= D(".03")}
    tight = {i for i, d in errors.items() if d <= D(".001")}
    return dict(correct=len(good), wrong=len(target)-len(good), abstained=len(z)-len(target),
                empty=missing, fourth_03=len(ok), fourth_001=len(tight), both_03=len(good & ok),
                both_001=len(good & tight), end_to_end=len((good & tight)-set(missed)),
                observed=len(errors), **old.stats(list(errors.values())))


def audit(outcomes, fourths):
    leaves = zeros = 0
    for f, z in zip(outcomes, fourths, strict=True):
        receipt = f["fit"]["receipt"]
        require(receipt["before"] == receipt["after"] and receipt["changed"] > 0, "Loan")
        require(f["triple"]["resolved"] == z["resolved"][:3], "Changed first triples")
        w = Enclosure(f["b"])
        roots = (validate(w, f["screen"], z, True) if f["screen"]["count"] != 0
                 else empty(w, f["screen"], z))
        zeros += len(roots)
        leaves += len(f["screen"]["leaves"])
    return dict(leaves=leaves, zeros=zeros, distinct_reconstructions=len(outcomes))


def run(write):
    src = pins("grade188.py", "loss188.py", "exchange188.py", "compare188.py", "enumerate188.py",
               *LINKS, *older("check_guard.py", "score_guard.py"), "../hidden_47/score.py",
               "../hidden_47/nodes47.py", "../hidden_41/audit41.py", *(s+".json" for s in DATA))
    cat, public, saved, buy, pred, wave, matches, fourth, menu, direct, proof = [
        check(s+".json") for s in DATA]
    packets, choices, replies = public["packets"], saved["rows"], buy["rows"]
    rows, ids, after, waves = pred["outcomes"], pred["ids"], fourth["outcomes"], wave["forms"]
    refs, health = gates(cat, direct, waves)
    n = len(packets)
    require(len(proof["witnesses"]) == n and tuple(public["primes"]) == P, "Panel")
    ordered = align(cat["forms"], packets)
    truth = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41, 43, 47)])
             for f in ordered]
    seen = set()
    for f, x, c, d, idx in zip(ordered, packets, choices, replies, ids, strict=True):
        require(d == reply(f, x, c["request"]), "Extra information")
        require(set(idx) == set(ARMS) and not seen.intersection(idx.values()), "State leakage")
        seen.update(idx.values())
        require(rows[idx["none"]]["fit"] == c["base"], "Baseline changed")
        require(len(set(idx.values())) == 1+len(set(c["request"].values())), "Duplicate charge")
    require(seen == set(range(len(rows))), "Prediction coverage")
    certificate = audit(rows, after)
    raw, weights, nodes, flags = {}, {}, {}, {}
    for arm in ARMS:
        fits = [rows[i[arm]] for i in ids]
        raw[arm] = [f["fit"]["wide"]["raw"] for f in fits]
        weights[arm] = old.fields(truth, raw[arm], ("x41", "x43", "x47"))
        flags[arm] = [t["index"] for t, f in zip(truth, fits, strict=True)
                      if f["fit"]["narrow"]["flag"]]
        triples = [f["triple"]["roots"] for f in fits]
        z = [after[i[arm]]["roots"] for i in ids]
        scores = grade_nodes(triples, matches["matches"][arm], z, waves, truth, refs,
                             weights[arm]["missed"])
        nodes[arm] = scores
    report = ablations(choices, menu["rows"], ordered, raw)
    tests = dict(**report["criteria"], all_weights=weights["refit"]["joint"] == n,
                 scans=all(not f["screen"]["unresolved"] for f in rows),
                 matched=nodes["refit"]["both_03"] == n,
                 fourth=20*nodes["refit"]["fourth_001"] >= 19*n)
    print(n, health, certificate, "flags", flags)
    print("Tests", tests)
    for arm, result in report["losses"].items():
        print(arm, result["passed"], result["maximum"], result["mse"], nodes.get(arm, {}).get("both_001"))
    print("Responses", report["response"], report["refit_vs"])
    finish("results.json", src, write, n=n, checks=health, flags=flags, audit=certificate,
           weights=weights, nodes=nodes, study=report, criteria=tests,
           passed=not health["faults"] and all(tests.values()))


if __name__ == "__main__":
    run(options(__doc__).write)
