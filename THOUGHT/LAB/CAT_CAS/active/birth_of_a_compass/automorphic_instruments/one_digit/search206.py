"""Keep a list of distinct candidate minima in each sweep and test rank before acceptance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B search206.py --check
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

from band206 import CEILING, COUNT, WIDTH, P, check, finish, options, path, pins, require
import anchor200
from choose188 import blind_map, loan
import forecast200 as base
from forecast202 import alarms
from forecast204 import LINKS as PRIOR
import search198
from window import Dirichlet, grid

LINKS = ("search206.py", "rescue204.py", "RESCUE204.md", "TRANSFER204.md", *PRIOR, "eleven.json")


def reader():
    with patch.object(base, "path", path):
        return base.observations()


def ranked(s, step):
    model = search198.Sweep(s, step)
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
            chosen.append(dict(global_r=r, loss=loss, spacing=step))
            if len(chosen) == 8:
                break
    return dict(candidates=chosen, trials=trials, cost=model.cost())


def run(args):
    src = pins(*LINKS)
    packets = reader()
    line = grid(WIDTH, 8)[0]
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))

    def sweep(task):
        packet, step = task
        x, _ = loan([v/1e6 for v in packet])
        return ranked(Dirichlet(P[:11], x).evaluate(line), step)

    def local(item):
        packet, data, limit = item
        tested = []
        for candidate in data["candidates"][:limit]:
            with patch.object(search198, "locate", return_value=dict(candidate, cost=data["cost"])):
                t = anchor200.anchor(packet, powers, sites)
            tested.append(dict(fit=t["fit"], ranks=t["ranks"], alarms=alarms(t)))
            if not tested[-1]["alarms"]:
                break
        return dict(**data, tested=tested)

    logs = [[] for _ in packets]
    serial = SimpleNamespace(workers=1, write=args.write)
    with patch.multiple(base, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), \
            patch.object(anchor200, "WIDTH", WIDTH), base.band():
        sites = base.kernels(line)
        active = list(range(len(packets)))
        for step, limit in ((.02, 1), (.01, 8)):
            if not active:
                break
            sweeps = blind_map(sweep, [(packets[i], step) for i in active], args)
            trials = blind_map(local, [(packets[i], z, limit) for i, z in zip(active, sweeps, strict=True)], serial)
            for i, row in zip(active, trials, strict=True):
                logs[i].append(row)
            active = [i for i in active if logs[i][-1]["tested"][-1]["alarms"]]
            print("Spacing", step, "alarms", active, flush=True)
    finish("search.json", src, args.write, logs=logs, abstentions=active)


if __name__ == "__main__":
    run(options(__doc__))
