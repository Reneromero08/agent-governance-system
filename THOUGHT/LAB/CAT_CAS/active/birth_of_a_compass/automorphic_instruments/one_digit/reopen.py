"""Reopen a failed local reflection fit without learning a label or a band floor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score190.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np
from scipy.optimize import minimize_scalar

from digitbase import P, require
from choose188 import a, c, loan
from window import Dirichlet, ReflectionModel, fit_local, grid

LIMIT = 1e-6


def search(model, ceiling):
    r, loss = model.fit(ceiling)
    items = [(loss, r)]
    for lower in (8., ceiling-.25):
        point = minimize_scalar(lambda z: model.defect(lower+z), bounds=(0., .25),
                                method="bounded", options={"xatol": 1e-11})
        require(point.success, "Endpoint search")
        items.append((float(point.fun), float(lower+point.x)))
    err, best = min(items)
    require(np.isfinite([err, best]).all(), "Finite search")
    return best, err


def initialize(x, ceiling):
    y, receipt = loan(x)
    spectrum = Dirichlet(P, y).evaluate(a.LINE)
    spectrum[[0, -1]] *= .5
    r, loss = search(a.Fit(c.SMALL, a.LINE, spectrum), ceiling)
    held = a.Fit(c.CHECKS[.02], a.LINE, spectrum).defect(r)
    narrow = dict(r=r, train=loss, held=held, flag=bool(max(loss, held) > LIMIT))
    return dict(receipt=receipt, narrow=narrow, wide=fit_local(y, r, 224, 8))


def restart(x, original, ceiling):
    record = dict(attempted=False, changed=False, anchor=original["narrow"]["r"])
    w = original["wide"]
    require(np.isfinite([w["defect"], w["r"], *w["raw"]]).all(), "Finite local fit")
    if w["defect"] <= LIMIT:
        return original, record
    y, receipt = loan(x)
    require(original["receipt"]["readout"] == receipt["readout"], "Wrong public packet")
    line, k = grid(224, 8)
    spec = Dirichlet(P, y).evaluate(line)
    spec[[0, -1]] *= .5
    # a.Fit caches only the 192 grid. Use the full model for the new line.
    r, err = search(ReflectionModel(k, line, spec), ceiling)
    trial = fit_local(y, r, 224, 8)
    require(np.isfinite([trial["defect"], trial["r"], *trial["raw"]]).all(), "Finite wide search")
    record.update(attempted=True, trial=trial, global_r=r, loss=err)
    if trial["defect"] < w["defect"]:
        record.update(changed=True, anchor=r)
        return dict(original, wide=trial), record
    return original, record
