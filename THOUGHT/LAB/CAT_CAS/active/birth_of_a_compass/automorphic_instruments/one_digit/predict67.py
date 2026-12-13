"""Forecast the prime at 67 by differencing two estimates at 61 and by a joint fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band204 import check, finish, options, pins, require
from choose188 import blind_map
from compare204 import LINKS
from design import Q
from forecast204 import prepare, reader
import monitor202 as model
import shape204 as shape

SRC = ("predict67.py", "DIAGNOSE204.md", *LINKS)
A, B = shape.FIXED, (10, 11)
SITES = (*A, *B)
NINE = (*shape.EIGHT, "67")


def trial(data, pair):
    center, y, m, shared, floor = data
    if len(y) == 34:
        ids = np.r_[0:30, [30+SITES.index(j) for j in pair]]
        design = m[ids]
        noise = np.column_stack((shared[ids], np.diag(floor[ids])))
    else:
        ids, design, noise = shape.subset(m, shared, floor, pair)
    op, diag = model.inverse(design, noise)
    values = center+op@y[ids]
    z = op@noise
    u = z[7]
    parts = dict(rounded=u[:11]@u[:11], next67=u[11]**2, higher=u[12:17]@u[12:17],
                 floor=u[17:]@u[17:])
    scale = np.linalg.norm(z, axis=1)
    require(abs(sum(parts.values())/scale[7]**2-1) < 1e-12 and Q[6] == 67, "Variance components")
    return dict(fit=dict(pair=list(pair), raw=values.tolist(), scale=scale.tolist(), **diag),
                response=z[6:8, 11].tolist(), variance=parts)


def replay(item):
    job, saved = item
    data = shape.system(job)
    obs = {}
    for k in ("fixed", "worst"):
        v = trial(data, tuple(saved[k]["pair"]))
        require(v["fit"] == saved[k], "Eight parameter replay")
        obs[k] = v
    return obs


def four(u, r):
    return shape.append(u, r, SITES)


def difference(job):
    data = shape.system(job)
    a, b = (trial(data, pair) for pair in (A, B))
    x, y = (q["fit"]["raw"][7] for q in (a, b))
    delta = b["response"][1]-a["response"][1]
    estimate = (y-x)/delta if delta else None
    corrected = [v-z*estimate for v, z in zip(a["fit"]["raw"][6:8], a["response"], strict=True)] if delta else None
    return dict(A=a, B=b, denominator=delta, contrast=estimate, corrected=corrected)


def joint(job):
    center, y, m, shared, floor = shape.system(job)
    design = np.column_stack((m, shared[:, 11]))
    noise = np.column_stack((shared[:, :11], shared[:, 12:], np.diag(floor)))
    op, diag = model.inverse(design, noise)
    raw = np.r_[center, 0.]+op@y
    require(len(y) == 34 and len(raw) == 9 and np.isfinite(raw).all(), "Nine-parameter fit")
    return dict(raw=raw.tolist(), scale=np.linalg.norm(op@noise, axis=1).tolist(), **diag)


def run(args):
    src = pins(*SRC)
    packets = reader()
    plan, main, extra = (check(k+".json") for k in ("plans", "predictions", "rescue"))
    active, jobs = prepare(packets, plan["attempts"])
    ids = extra["ids"]
    added, other = prepare([packets[i] for i in ids], extra["plans"]["attempts"])
    order = active+[ids[i] for i in added]
    require(sorted(order) == list(range(len(packets))), "Incomplete replacement panel")
    jobs += other
    fits = [main["details"][i]["eight"] for i in active]+[extra["forecasts"]["details"][i]["eight"] for i in added]
    with patch.multiple(model, TARGETS=shape.EIGHT, kernel=shape.append):
        controls = blind_map(replay, list(zip(jobs, fits, strict=True)), args)
    with patch.multiple(model, TARGETS=shape.EIGHT, kernel=four):
        contrasts = blind_map(difference, jobs, args)
    with patch.multiple(model, TARGETS=NINE, kernel=four):
        united = blind_map(joint, jobs, args)
    rows = []
    for i, d, c, u in zip(order, controls, contrasts, united, strict=True):
        drift = max(abs(x-y) for x, y in zip(c["A"]["fit"]["raw"], d["fixed"]["fit"]["raw"], strict=True))
        require(drift < 1e-8, "Fixed drift")
        rows.append(dict(packet=i, diagnostic=i in ids, original=d, difference=c, joint=u, drift=drift))
    finish("forecast67.json", src, args.write, rows=rows, targets=NINE, sites=SITES)


if __name__ == "__main__":
    run(options(__doc__))
