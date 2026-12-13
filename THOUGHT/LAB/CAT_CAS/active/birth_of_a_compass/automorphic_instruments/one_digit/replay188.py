"""Replay the registered purchases with a second global search only on failed fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from digitbase import ARMS, check, finish, options, pins, require
from choose188 import INPUT
from exchange188 import align
from forecast188 import LINKS, forecast, refine
from grade188 import audit, gates, grade_nodes, old, dec
from loss188 import describe
from profiles import BoundedContour
from nodes41 import decide
from enclose import Sine, isolate
from reopen import restart

NAMES = ("public", "choices", "replies", "predictions", "fourths", "waves",
         "catalogue", "direct", "results")


def update():
    packets = check("public.json")["packets"]
    choices = check("choices.json")["rows"]
    answers = check("replies.json")["rows"]
    forecasts = check("predictions.json")
    outcomes = forecasts["outcomes"]
    inputs = {}
    for x, c, d, ids in zip(packets, choices, answers, forecasts["ids"], strict=True):
        inputs[ids["none"]] = [q/10**6 for q in x]
        for arm in ARMS[1:]:
            inputs[ids[arm]] = refine(x, c["request"][arm], d[arm])
    require(set(inputs) == set(range(len(outcomes))), "Missing forecast")
    contour = BoundedContour.build(1.50, 1216)
    changes = []
    for j, t in enumerate(outcomes):
        revised, step = restart(inputs[j], t["fit"], 190)
        if step["attempted"]:
            item = forecast(inputs[j], revised, contour)
            outcomes[j] = item
            changes.append(dict(position=j, action=step, prediction=item))
    return forecasts, changes


def run(write):
    src = pins("replay188.py", "reopen.py", "grade188.py", "loss188.py", "exchange188.py",
               *LINKS, "../node_guard/check_guard.py", "../node_guard/score_guard.py",
               "../hidden_47/score.py", "../hidden_41/audit41.py", *(name+".json" for name in NAMES))
    pred, changes = update()
    rows = pred["outcomes"]
    wave = check("waves.json")["forms"]
    triples = [t["first_three"] for t in wave]
    matched = {k: decide(triples, [rows[d[k]]["triple"]["roots"] for d in pred["ids"]]) for k in ARMS}
    after = check("fourths.json")["outcomes"]
    for item in changes:
        f = item["prediction"]
        fourth = isolate(Sine(f["b"]), f["screen"], 4)
        item["fourth"] = after[item["position"]] = fourth
        audit([f], [fourth])
    cat = check("catalogue.json")
    refs, health = gates(cat, check("direct.json"), wave)
    require(not health["faults"], "Reference gates")
    forms = align(cat["forms"], check("public.json")["packets"])
    targets = [dict(index=f["index"], values=[dec(f["second"][p-1]) for p in (41,43,47)])
               for f in forms]
    scores = {}
    for arm in ARMS:
        indices = [v[arm] for v in pred["ids"]]
        raw = [rows[i]["fit"]["wide"]["raw"] for i in indices]
        gaps = [dec(x[2])-t["values"][2] for x, t in zip(raw, targets, strict=True)]
        fields = old.fields(targets, raw, ("x41", "x43", "x47"))
        nodes = grade_nodes([rows[i]["triple"]["roots"] for i in indices], matched[arm],
                            [after[i]["roots"] for i in indices], wave, targets, refs, fields["missed"])
        scores[arm] = dict(weights=fields, nodes=nodes, at47=describe(gaps))
        print(arm, nodes["end_to_end"], scores[arm]["at47"])
    print("Restarts", len(changes), "of", len(rows))
    finish("replay.json", src, write, changes=changes, scores=scores, matches=matched,
           status="Post-score diagnostic. Original purchases and registered scores stay fixed.")


if __name__ == "__main__":
    run(options(__doc__))
