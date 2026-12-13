"""Test the direction of the predicted effect of 73 on the old estimate of 71.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B feed73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import fsum
from statistics import median

from band206 import check, finish, options, pins, require
from pairbox206 import FLOORS, vector

SRC = ("feed73.py", "pairbox206.py", "predictions.json", "geometry.json", "extension.json",
       "dominance.json", "grids.json", "lower.json", "extended_score.json", "score73.py")
SIDES = ("first", "second", "project")


def lookup(records, index, side, p):
    row = records[index]
    return Q((row[side] if side == "project" else row[side]["primes"])[p])


def one(i, fit, choices, ref, tail, side, radius):
    a, b = (vector(fit[k], FLOORS["primary"]) for k in ("A", "B"))
    g = [x-y for x, y in zip(a, b, strict=True)]
    rate = g[12]/g[11]
    original = Q(fit["hidden71"])-lookup(ref, i, side, "71")
    truth = lookup(tail, i, side, "73")
    z = {k: Q(v["values"]["73"]) for k, v in choices.items()}
    z.update(known=truth, reverse=-z["3-11"], original=Q(0))
    residuals = {k: original-rate*v for k, v in z.items()}
    free = 2*sum(abs(v) for j, v in enumerate(g) if j not in (11, 12))/abs(g[11])
    require(free+2*abs(rate) == radius, "Clipped interval or wrong sensitivity")
    predicted = free+abs(rate)*Q(choices["3-11"]["errors"]["73"]["radius"]["primary"])
    return dict(index=i, gain=float(rate), radius=float(free), propagated=float(predicted),
                errors={k: float(v) for k, v in residuals.items()},
                beyond_known=abs(residuals["known"]) > free,
                beyond_estimate=abs(residuals["3-11"]) > predicted)


def stats(rows):
    n = len(rows)
    def loss(k):
        return fsum(r["errors"][k]**2 for r in rows)/n
    metrics = {}
    for k in rows[0]["errors"]:
        metrics[k] = dict(mse=loss(k), relative=loss(k)/loss("original"),
                          gained=sum(abs(r["errors"][k]) < abs(r["errors"]["original"]) for r in rows),
                          maximum=max(abs(r["errors"][k]) for r in rows),
                          passed=sum(abs(r["errors"][k]) <= .1 for r in rows))
    return dict(metrics=metrics, median_after=median(r["propagated"] for r in rows),
                within=sum(r["propagated"] <= .1 for r in rows),
                outside=sorted(r["index"] for r in rows if r["beyond_estimate"]),
                outside_known=sorted(r["index"] for r in rows if r["beyond_known"]))


def run(write):
    src = pins(*SRC)
    actual, extended = check("geometry.json"), check("extended_score.json")
    require(not (actual["faults"] or extended["faults"]), "Reference faults")
    first, last = ({r["index"]: r for r in check(k+".json")["rows"]} for k in ("grids", "lower"))
    inputs = (actual["rows"], extended["rows"], check("predictions.json")["details"],
              check("extension.json")["rows"], check("dominance.json")["rows"])
    rows = {s: [] for s in SIDES}
    for j, (ref, extra, saved, alt, geom) in enumerate(zip(*inputs, strict=True)):
        i = ref["index"]
        require(i == extra["index"] == geom["index"] and j == ref["packet"] == geom["packet"],
                "Packet mismatch")
        for s in SIDES:
            item = one(i, saved["estimates"]["second"], alt, first, last, s,
                       Q(geom["primary"]["radius71"]))
            require(item["errors"]["original"] == ref["higher"][s]["at71"]["difference"], "Old error")
            rows[s].append(item)
    summary = {s: stats(r) for s, r in rows.items()}
    print(summary["second"])
    finish("feedback.json", src, write, rows=rows, summary=summary,
           scope="Retrospective check on familiar states. The known control uses the answer at 73. "
           "The forward and reverse comparisons use only the frozen estimates. The original direct "
           "estimate from the added sites is a separate benchmark.")


if __name__ == "__main__":
    run(options(__doc__).write)
