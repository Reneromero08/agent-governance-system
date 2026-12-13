"""Decompose nominal loss and replay the actual input roundoff after grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B sources202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import fsum
import numpy as np

from band202 import P, TARGETS, check, finish, options, pins, require
from choose188 import loan
from forecast202 import LINKS
from monitor202 import METHODS, OUT, project, system
from score198 import align


def attribute(packet, detail, form, reference):
    x, receipt = loan([p/1e6 for p in packet])
    anchor = detail["attempts"][-1]["fit"]
    require(anchor["receipt"] == receipt and form["index"] == reference["index"], "Input identity")
    w = anchor["wide"]
    center, y, m, n = system(x, w["r"], w["inferred"])
    a, l, z, full, info = project(m, n)
    require(info == detail["estimates"]["model"] and len(n.T) == 49, "Noise matrix drift")
    base = np.column_stack((a, np.zeros((5, 12))))
    shift = np.column_stack((np.zeros((5, OUT)), l@z))
    estimates = (base, base-shift, base+shift, full)
    rows = {}
    for k, op in zip(METHODS, estimates, strict=True):
        u = op@n
        scale = np.sum(u*u, axis=1)
        require(np.allclose(scale, info["risks"][k], rtol=1e-7, atol=0.), "Risk drift")
        require(max(abs(center+op@y-detail["estimates"]["values"][k])) < 1e-11, "Prediction drift")
        model = {name: np.sum(block**2, axis=1).tolist() for name, block in zip(
            ("rounding", "tail", "floor"), np.split(u, (11, 20), axis=1), strict=True)}
        actual = {}
        for side in ("first", "second"):
            delta = [form[side][p-1]-v for p, v in zip(P[:11], x, strict=True)]
            predicted = u[:, :11]@(np.asarray(delta)*np.sqrt(3)/5e-7)
            error = np.array([reference["estimates"][side][k][q] for q in TARGETS])
            actual[side] = dict(linear=predicted.tolist(), residual=(error-predicted).tolist(),
                                error=error.tolist())
        rows[k] = dict(model=model, observed=actual)
    return dict(index=form["index"], methods=rows)


def summarize(cases, j):
    def avg(xs):
        return fsum(xs)/len(cases)

    def items(k):
        for q in cases:
            yield q["methods"][k]

    model = {k: {key: avg(t["model"][key][j] for t in items(k))
                 for key in ("rounding", "tail", "floor")} for k in METHODS}
    actual = {}
    for s in ("first", "second"):
        actual[s] = {}
        for k in METHODS:
            d = [t["observed"][s] for t in items(k)]
            mse = {key: avg(v[key][j]**2 for v in d) for key in ("linear", "residual", "error")}
            mse["signs"] = sum(v["linear"][j]*v["error"][j] > 0 for v in d)
            mse["cross"] = avg(v["linear"][j]*v["residual"][j] for v in d)
            actual[s][k] = mse
    return dict(model=model, observed=actual)


def run(write):
    src = pins("sources202.py", "geometry202.py", *LINKS, "catalogue.json", "eleven.json",
               "predictions.json", "geometry.json")
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    bank = check("predictions.json")
    geo = check("geometry.json")
    rows = [attribute(*job) for job in zip(packets, bank["details"], forms, geo["rows"], strict=True)
            if job[1]["estimates"] is not None]
    summary = {q: summarize(rows, j) for j, q in enumerate(TARGETS)}
    print(summary["47"]["model"], summary["47"]["observed"]["second"])
    finish("sources.json", src, write, targets=TARGETS, rows=rows, summary=summary,
           scope="Retrospective. The residual includes tails, nonlinear effects and numerical errors.")


if __name__ == "__main__":
    run(options(__doc__).write)
