"""Check necessary Hecke inequalities before clipping, then replay only violations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B hecke190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band190 import check, finish, options, pins, require
from choose188 import loan
from exchange188 import align
from forecast188 import forecast, refine
from forecast190 import LINKS
from grade188 import audit, grade_nodes, old
from loss188 import describe, dec, compare
from profiles import BoundedContour
from nodes41 import decide
from enclose import Sine, isolate
from reopen import search
from score190 import gates
from window import Dirichlet, ReflectionModel, fit_local, grid
from digitbase import P

METHODS = ("restart", "two", "refit")
NAMES = ("public", "choices", "replies", "predictions", "fourths", "waves",
         "catalogue", "direct", "results")


def impossible(raw):
    # Compare the exact recorded decimals with the squared trivial Hecke bound.
    return [p for p, x in zip((41, 43, 47), raw, strict=True)
            if p*Q(str(x))**2 > (p+1)**2]


def repair(x, fitted):
    y, receipt = loan(x)
    require(receipt["readout"] == fitted["receipt"]["readout"], "Packet integrity")
    line, k = grid(224, 8)
    spec = Dirichlet(P, y).evaluate(line)
    spec[[0, -1]] *= .5
    r, _ = search(ReflectionModel(k, line, spec), 192)
    w = fit_local(y, r, 224, 8)
    require(not impossible(w["raw"]), "Unresolved coefficient violation")
    return dict(fitted, wide=w)


def rerun():
    packets = check("public.json")["packets"]
    choices, answers = [check(n+".json")["rows"] for n in ("choices", "replies")]
    pred = check("predictions.json")
    inputs, log = {}, []
    for x, c, d, idx in zip(packets, choices, answers, pred["ids"], strict=True):
        inputs[idx["restart"]] = [v/10**6 for v in x]
        for key in ("refit", "two"):
            inputs[idx[key]] = refine(x, c["request"][key], d[key])
        log.append(impossible(c["original"]["wide"]["raw"]))
    contour = BoundedContour.build(1.5, 1216)
    changes = []
    for j, x in sorted(inputs.items()):
        before = pred["outcomes"][j]["fit"]
        bad = impossible(before["wide"]["raw"])
        if bad:
            item = forecast(x, repair(x, before), contour)
            pred["outcomes"][j] = item
            changes.append(dict(position=j, bad=bad, prediction=item))
    return pred, log, changes, len(inputs)


def run(write):
    src = pins("hecke190.py", "grade188.py", "loss188.py", "score190.py", "compare190.py", *LINKS,
               "../node_guard/check_guard.py", "../node_guard/score_guard.py", "../hidden_47/score.py",
               "../hidden_41/audit41.py", *(k+".json" for k in NAMES))
    pred, log, changes, reviewed = rerun()
    rows = pred["outcomes"]
    wave = check("waves.json")["forms"]
    triples = [t["first_three"] for t in wave]
    matched = {k: decide(triples, [rows[d[k]]["triple"]["roots"] for d in pred["ids"]])
               for k in METHODS}
    after = check("fourths.json")["outcomes"]
    for change in changes:
        f = change["prediction"]
        z = isolate(Sine(f["b"]), f["screen"], 4)
        change["fourth"] = after[change["position"]] = z
        audit([f], [z])
    cat = check("catalogue.json")
    refs, health = gates(cat, check("direct.json"), wave)
    require(not health["faults"], "Invalid comparison")
    forms = align(cat["forms"], check("public.json")["packets"])
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41,43,47)])
               for f in forms]
    scores, gaps = {}, {}
    for arm in METHODS:
        ids = [v[arm] for v in pred["ids"]]
        raw = [rows[i]["fit"]["wide"]["raw"] for i in ids]
        gaps[arm] = [dec(x[2])-t["values"][2] for x, t in zip(raw, targets, strict=True)]
        fields = old.fields(targets, raw, ("x41", "x43", "x47"))
        nodes = grade_nodes([rows[i]["triple"]["roots"] for i in ids], matched[arm],
                            [after[i]["roots"] for i in ids], wave, targets, refs, fields["missed"])
        scores[arm] = dict(weights=fields, nodes=nodes, at47=describe(gaps[arm]))
        print(arm, nodes["end_to_end"], scores[arm]["at47"])
    original = check("results.json")
    violations = {f["index"] for f, bad in zip(forms, log, strict=True) if bad}
    flagged = set(original["attempts"]["restart"])
    missed = set(original["weights"]["original"]["errors"]["x47"]["missed"])
    detector = {}
    for label, ids in [("hecke",violations), ("residual",flagged), ("either",violations | flagged)]:
        detector[label] = dict(detected=sorted(ids & missed), overlooked=sorted(missed-ids),
                               extra=sorted(ids-missed))
    print("New searches", len(changes), "of", reviewed, detector)
    finish("hecke.json", src, write, changes=changes, scores=scores, matches=matched,
           reviewed=reviewed, detector=detector, paid=compare(gaps["refit"], gaps["two"]),
           status="Exploratory intervention after the registered results. Keep purchases fixed.")


if __name__ == "__main__":
    run(options(__doc__))
