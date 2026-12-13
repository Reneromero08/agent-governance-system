"""Reveal selected digits, repeat the whole estimator, then seal matches in order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast190.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from band190 import ARMS, P, check, finish, options, pins, require
from choose190 import SOURCE
from choose188 import blind_map
from digitbase import digit
from exchange188 import align
from forecast188 import forecast, refine
from profiles import BoundedContour
from enclose import Sine, isolate
from nodes41 import decide
from reopen import initialize, restart

LINKS = ("forecast190.py", *SOURCE, "exchange188.py", "forecast188.py", "choices.json",
         "../node_guard/enclose.py", "../spectral_170_178/guess170.py",
         "../spectral_150_160/ambiguity.py")


def reply(form, public, request):
    require(set(request) == {"two", "refit"} and request["two"] == 2, "Request")
    return {k: digit(form["first"][v-1], public[P.index(v)]) for k, v in request.items()}


def send(write):
    src = pins(*LINKS, "catalogue.json")
    public = check("public.json")["packets"]
    decisions = check("choices.json")["rows"]
    forms = align(check("catalogue.json")["forms"], public)
    rows = [reply(f, x, v["request"]) for f, x, v in zip(forms, public, decisions, strict=True)]
    finish("replies.json", src, write, rows=rows)


def predict(args):
    src = pins(*LINKS, "replies.json")
    public = check("public.json")["packets"]
    rows = check("choices.json")["rows"]
    digits = check("replies.json")["rows"]
    contour = BoundedContour.build(1.5, 1216)
    jobs, ids = [], []
    for x, c, d in zip(public, rows, digits, strict=True):
        y = [q/10**6 for q in x]
        indices = dict(original=len(jobs), restart=len(jobs))
        jobs.append((y, c["original"], None))
        if c["action"]["changed"]:
            indices["restart"] = len(jobs)
            jobs.append((y, c["restart"], c["action"]))
        known = {}
        for arm in ("two", "refit"):
            p = c["request"][arm]
            modified = refine(x, p, d[arm])
            if p not in known:
                known[p] = len(jobs)
                jobs.append((modified, None, None))
            require(jobs[known[p]][0] == modified, "Answer drift")
            indices[arm] = known[p]
        ids.append(indices)

    def consume(job):
        x, chosen, action = job
        original = None
        if chosen is None:
            original = initialize(x, 192)
            chosen, action = restart(x, original, 192)
        return dict(**forecast(x, chosen, contour), action=action, paid_original=original)

    outcomes = blind_map(consume, jobs, args)
    finish("predictions.json", src, args.write, ids=ids, outcomes=outcomes)


def match(write):
    src = pins(*LINKS, "predictions.json", "waves.json")
    data = check("predictions.json")
    triples = [v["first_three"] for v in check("waves.json")["forms"]]
    matches = {arm: decide(triples, [data["outcomes"][k[arm]]["triple"]["roots"]
                                     for k in data["ids"]]) for arm in ARMS}
    finish("matches.json", src, write, matches=matches)


def fourth(write):
    src = pins(*LINKS, "predictions.json", "matches.json")
    require(tuple(sorted(check("matches.json")["matches"])) == tuple(sorted(ARMS)),
            "Incomplete decisions")
    rows = []
    for f in check("predictions.json")["outcomes"]:
        q = isolate(Sine(f["b"]), f["screen"], 4)
        require(q["resolved"][:3] == f["triple"]["resolved"], "Bracket drift")
        rows.append(q)
    finish("fourths.json", src, write, outcomes=rows)


if __name__ == "__main__":
    args = options(__doc__, ("reply", "fit", "match", "fourth"))
    if args.stage == "reply":
        send(args.write)
    elif args.stage == "fit":
        predict(args)
    elif args.stage == "match":
        match(args.write)
    else:
        fourth(args.write)
