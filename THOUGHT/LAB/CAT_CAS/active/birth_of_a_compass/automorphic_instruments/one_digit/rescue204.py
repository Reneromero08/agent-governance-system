"""Retain several distinct minima for packets rejected twice, with no catalogue or wave access.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B rescue204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from band204 import CEILING, WIDTH, COUNT, P, check, finish, options, pins, require
from choose188 import blind_map, loan
import anchor200
import forecast200 as base
import forecast202 as prior
import forecast204 as run
import search198
from window import Dirichlet, grid

LINKS = ("rescue204.py", "RESCUE204.md", *run.LINKS, "eleven.json", "plans.json", "predictions.json")


def ranked(s):
    model = search198.Sweep(s, .01)
    points = np.arange(32, 4*CEILING+1)/4
    errors = [model.defect(v) for v in points]
    trials = [(errors[j], float(points[j])) for j in (0, -1)]
    for j in range(1, len(points)-1):
        if errors[j] <= min(errors[j-1], errors[j+1]):
            p = minimize_scalar(model.defect, bounds=(points[j-1], points[j+1]),
                                method="bounded", options={"xatol": 1e-11})
            require(p.success, "Interior")
            trials.append((float(p.fun), float(p.x)))
    for lo in (8., CEILING-.25):
        p = minimize_scalar(lambda z: model.defect(lo+z), bounds=(0., .25),
                            method="bounded", options={"xatol": 1e-11})
        require(p.success, "Endpoint")
        trials.append((float(p.fun), float(lo+p.x)))
    chosen = []
    for loss, r in sorted(trials):
        if all(abs(r-t["global_r"]) >= .02 for t in chosen):
            chosen.append(dict(global_r=r, loss=loss, spacing=.01))
            if len(chosen) == 8:
                break
    return dict(candidates=chosen, trials=trials, cost=model.cost())


def search(item, line, powers, sites):
    p, parent = item
    x, receipt = loan([t/1e6 for t in p])
    data = ranked(Dirichlet(P[:11], x).evaluate(line))
    tested = []
    for candidate in data["candidates"]:
        with patch.object(search198, "locate", return_value=dict(candidate, cost=data["cost"])):
            z = anchor200.anchor(p, powers, sites)
        require(z["fit"]["receipt"] == receipt, "Input receipt")
        trial = dict(fit=z["fit"], ranks=z["ranks"], alarms=prior.alarms(z))
        if not tested:
            require(trial == parent[-1], "Failed to reproduce previous winner")
        tested.append(trial)
        if not trial["alarms"]:
            break
    return dict(**data, tested=tested)


def main(args):
    src = pins(*LINKS)
    packets = run.reader()
    parents = check("plans.json")["attempts"]
    ids = [i for i, a in enumerate(parents) if a[-1]["alarms"]]
    require(ids == [13, 31] and all(len(parents[i]) == 2 for i in ids), "Diagnostic cohort")
    line = grid(WIDTH, 8)[0]
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    with patch.multiple(base, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), \
            patch.object(anchor200, "WIDTH", WIDTH), base.band():
        sites = base.kernels(line)
        items = [(packets[i], parents[i]) for i in ids]
        serial = SimpleNamespace(workers=1, write=args.write)
        audit = blind_map(lambda v: search(v, line, powers, sites), items, serial)
    inputs = [packets[i] for i in ids]
    attempts = [t["tested"] for t in audit]
    for i, t in zip(ids, attempts, strict=True):
        print("Diagnostic", i, [(v["fit"]["global_r"], v["alarms"]) for v in t])
    # The primary prepare function expects at most two attempts. This independent
    # diagnostic keeps its full search log and passes only first and final.
    compact = [[row[0], row[-1]] for row in attempts]
    active, jobs = run.prepare(inputs, compact)
    with patch.object(run.monitor202, "kernel", run.shape.append):
        table = blind_map(run.shape.plan, jobs, args)
    plans = dict(attempts=compact, active=active, rows=table, offsets=run.shape.OFFSETS)

    def save(name, source, write, **result):
        require(name == "predictions.json" and source == src and write == args.write, "Wrong output")
        finish("rescue.json", src, write, ids=ids, audit=audit, plans=plans, forecasts=result)

    def read(name):
        require(name == "plans.json", "Unexpected diagnostic input")
        return plans

    with patch.multiple(run, reader=lambda: inputs, check=read, finish=save, pins=lambda *names: src):
        run.predict(args)


if __name__ == "__main__":
    main(options(__doc__))
