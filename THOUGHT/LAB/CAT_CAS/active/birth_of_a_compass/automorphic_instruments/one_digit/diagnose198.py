"""Predict omitted-weight bias and a warning from only the eleven-input experiment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnose198.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from statistics import median

import numpy as np

from band198 import P, WIDTH, check, finish, options, path, pins, require
from digitbase import HERE
from choose188 import blind_map, loan
from forecast198 import LINKS
from gas196 import errors
from prime_observer import gamma_log
from search198 import column
from window import Dirichlet, grid

SOURCES = ("diagnose198.py", "DIAGNOSE198.md", *LINKS, "eleven.json", "short.json")


def linearize(x, r, step=1e-5):
    line, kernel = grid(WIDTH, 8)
    s = Dirichlet(P[:11], x).evaluate(line)
    both = np.stack([s, column(x, s)])
    both[:, [0, -1]] *= .5

    def response(t):
        factors = np.exp(gamma_log(line, t)-gamma_log(2.5, t).real)
        z = ((both*factors)@kernel).real
        return (z+z[:, ::-1])/np.linalg.norm(z[0])

    a, b = response(r)
    j = (response(r+step)[0]-response(r-step)[0])/(2*step)
    return a, b, j


def predict(job):
    packet, plain, project = job
    x, receipt = loan([u/1e6 for u in packet])
    require(len(x) == 11 and receipt == plain["fit"]["receipt"] == project["fit"]["receipt"],
            "Input order")
    fit = project["fit"]["wide"]
    a, b, j = linearize(x, fit["r"])
    w = fit["inferred"]
    A, B, C = map(float, (j@j, b@b, j@b))
    d = w*C/A if A else 0.
    require(np.isfinite([A, B, C, d]).all(), "Invalid tangent")
    gap = max(errors(plain["ratios"], [complex(*t) for t in project["ratios"]]))
    return dict(receipt=receipt, J2=A, mode2=B, cross=C, degenerate=A == 0, d=d,
                selected=abs(d) >= 1e-5, gap=gap, warning=gap >= 1e-5,
                residual=float(np.linalg.norm(a+w*b)), direction=j.tolist(), mode=b.tolist())


def predictions(args):
    src = pins(*SOURCES)
    bank = check("short.json")["rows"]
    packets = json.loads((HERE/path("eleven.json")).read_bytes())["packets"]
    jobs = list(zip(packets, bank["plain"], bank["project"], strict=True))
    rows = blind_map(predict, jobs, args)
    finish("warnings.json", src, args.write, rows=rows)


def score(write):
    src = pins(*SOURCES, "warnings.json", "results.json")
    cases = check("results.json")["arms"]["plain"]["rows"]
    warnings = check("warnings.json")["rows"]
    plain = check("short.json")["rows"]["plain"]
    matrix = dict(tp=[], fp=[], tn=[], fn=[])
    rows = []
    for f, w, p in zip(cases, warnings, plain, strict=True):
        require(w["receipt"] == p["fit"]["receipt"] and p["fit"]["wide"]["r"] == f["estimate"],
                "Wrong row")
        err = f["signed_error"]
        event = f["gas"] >= 1e-5
        category = ("t" if event == w["warning"] else "f")+("p" if w["warning"] else "n")
        matrix[category].append(f["index"])
        rows.append(dict(index=f["index"], original=err, predicted=w["d"], corrected=err-w["d"],
                         selected=w["selected"], same_sign=err*w["d"] > 0))
    selected = [t for t in rows if t["selected"]]
    correct = sum(t["same_sign"] for t in selected)
    old, new = (median(abs(t[k]) for t in rows) for k in ("original", "corrected"))
    tests = dict(sample=len(selected) >= 10, sign=bool(selected) and 10*correct >= 9*len(selected),
                 fivefold=new*5 <= old, detects=bool(matrix["tp"]),
                 at_most_two=len(matrix["fp"])+len(matrix["fn"]) <= 2)
    summary = dict(confusion=matrix, selected=len(selected), correct=correct, old=old, new=new,
                   degenerate=sum(w["degenerate"] for w in warnings), tests=tests)
    print(summary)
    finish("diagnosis.json", src, write, rows=rows, **summary)


if __name__ == "__main__":
    args = options(__doc__, ("predict", "score"))
    if args.stage == "predict":
        predictions(args)
    else:
        score(args.write)
