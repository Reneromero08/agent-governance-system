"""Fit one answer at a time, then match three zeros before isolating fourths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast188.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from digitbase import ARMS, P, check, finish, midpoint, older, options, pins, require
from choose188 import INPUT, blind_map, fit
from profiles import BoundedContour, reconstruct
from enclose import Sine, isolate, scan
from nodes41 import decide

LINKS = ("forecast188.py", *INPUT, *older("enclose.py"), "choices.json", "replies.json",
         "../spectral_170_178/guess170.py", "../spectral_150_160/ambiguity.py")


def refine(packet, p, answer):
    x = [c/10**6 for c in packet]
    j = P.index(p)
    x[j] = midpoint(packet[j], answer)
    return x


def forecast(x, fitted, contour):
    w = fitted["wide"]
    b = reconstruct(x, w["r"], w["raw"], contour)
    wave = Sine(b)
    screen = scan(wave, True)
    triple = isolate(wave, screen, 3)
    return dict(fit=fitted, b=b, screen=screen, triple=triple)


def predict(args):
    src = pins(*LINKS)
    rows = check("choices.json")["rows"]
    packets = check("public.json")["packets"]
    replies = check("replies.json")["rows"]
    contour = BoundedContour.build(1.50, 1216)
    # Identical requests on the same packet reuse a deterministic result.
    # Fit jobs contain exactly one modified coordinate or the original packet.
    jobs, ids = [], []
    for x, c, d in zip(packets, rows, replies, strict=True):
        jobs.append(([v/10**6 for v in x], c["base"]))
        indices, seen = {"none": len(jobs)-1}, {}
        for arm in ARMS[1:]:
            p = c["request"][arm]
            if p not in seen:
                seen[p] = len(jobs)
                jobs.append((refine(x, p, d[arm]), None))
            else:
                require(jobs[seen[p]][0] == refine(x, p, d[arm]), "Shared reply")
            indices[arm] = seen[p]
        ids.append(indices)

    def consume(job):
        x, base = job
        return forecast(x, fit(x) if base is None else base, contour)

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
    args = options(__doc__, ("fit", "match", "fourth"))
    if args.stage == "fit":
        predict(args)
    elif args.stage == "match":
        match(args.write)
    else:
        fourth(args.write)
