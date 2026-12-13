"""Release the selected digits, lock each prediction, match triples, then check fourths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast192.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from band192 import ARMS, BUYERS, COARSE, check, finish, options, pins, require
from joint192 import SOURCE, hecke, schedule
from choose188 import blind_map
from exchange188 import align
from forecast188 import forecast, refine
from forecast190 import reply
from profiles import BoundedContour
from enclose import Sine, isolate
from nodes41 import decide

LINKS = ("forecast192.py", *SOURCE, "exchange188.py", "forecast188.py",
         "forecast190.py", "choose190.py", "band190.py", "choices.json",
         "../node_guard/enclose.py", "../spectral_170_178/guess170.py",
         "../spectral_150_160/ambiguity.py")


def send(write):
    src = pins(*LINKS, "catalogue.json")
    packets = check("public.json")["packets"]
    decisions = check("choices.json")["rows"]
    forms = align(check("catalogue.json")["forms"], packets)
    rows = [reply(f, x, v["request"]) for f, x, v in zip(forms, packets, decisions, strict=True)]
    finish("replies.json", src, write, rows=rows)


def predict(args):
    src = pins(*LINKS, "replies.json")
    packets = check("public.json")["packets"]
    choices = check("choices.json")["rows"]
    replies = check("replies.json")["rows"]
    contour = BoundedContour.build(1.5, 1216)
    jobs, ids = [], []
    for x, c, d in zip(packets, choices, replies, strict=True):
        y = [q/10**6 for q in x]
        # Two possible anchors on each coarse packet. Compute the wave once per anchor.
        offsets = {}
        for name in ("original", "wide"):
            offsets[name] = len(jobs)
            jobs.append((y, c[name]))
        row = {k: offsets[c["selected"][k]] for k in COARSE}
        known = {}
        for k in BUYERS:
            p = c["request"][k]
            z = refine(x, p, d[k])
            if p not in known:
                known[p] = len(jobs)
                jobs.append((z, None))
            require(jobs[known[p]][0] == z, "Inconsistent response")
            row[k] = known[p]
        ids.append(row)

    def compute(job):
        x, fitted = job
        update = None
        if fitted is None:
            update = schedule(x, False)
            fitted = update[update["selected"]["joint"]]
        return dict(**forecast(x, fitted, contour), purchase=update, violations=hecke(fitted["wide"]))

    outcomes = blind_map(compute, jobs, args)
    finish("predictions.json", src, args.write, ids=ids, outcomes=outcomes)


def signature(row, arm):
    if arm in ("joint", *BUYERS) and row["violations"]:
        return []
    return row["triple"]["roots"]


def match(write):
    src = pins(*LINKS, "predictions.json", "waves.json")
    data = check("predictions.json")
    triples = [v["first_three"] for v in check("waves.json")["forms"]]
    matches = {k: decide(triples, [signature(data["outcomes"][row[k]], k) for row in data["ids"]])
               for k in ARMS}
    finish("matches.json", src, write, matches=matches)


def fourth(write):
    src = pins(*LINKS, "predictions.json", "matches.json")
    require(set(check("matches.json")["matches"]) == set(ARMS), "Missing matches")
    rows = []
    for f in check("predictions.json")["outcomes"]:
        z = isolate(Sine(f["b"]), f["screen"], 4)
        require(z["resolved"][:3] == f["triple"]["resolved"], "Changed triple")
        rows.append(z)
    finish("fourths.json", src, write, outcomes=rows)


if __name__ == "__main__":
    args = options(__doc__, ("reply", "fit", "match", "fourth"))
    if args.stage == "fit":
        predict(args)
    else:
        {"reply": send, "match": match, "fourth": fourth}[args.stage](args.write)
