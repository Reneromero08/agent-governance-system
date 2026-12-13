"""Estimate the next weight on 29 and 46 reflection pairs from the frozen eleven-prime search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict53.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band202 import TARGETS, check, finish, options, path, pins, require
from choose188 import blind_map, loan
from design import Q, STEPS, kernel
from forecast202 import LINKS
import forecast200
import monitor202

SOURCE = ("predict53.py", "TAIL202.md", *LINKS, "eleven.json", "predictions.json")
SIX = (*TARGETS, "53")


def extended(u, r):
    extra = np.log(2*np.pi*47/r)+np.array(STEPS)/100
    require(len(u) == 29 and len(extra) == 17, "Pair count")
    return kernel(np.r_[u, extra], r)


def prepare(job):
    p, d = job
    x, receipt = loan([v/1e6 for v in p])
    fit = d["attempts"][-1]["fit"]
    require(fit["receipt"] == receipt and d["estimates"], "Unusable anchor")
    w = fit["wide"]
    return x, w["r"], w["inferred"]


def response(job):
    point, y, m, n = monitor202.system(*job)
    a, _ = monitor202.inverse(m, n)
    return dict(full=(point+a@y).tolist(), response=float(a[3]@n[:, 11]),
                tail=float(np.linalg.norm(a[3]@n[:, 12:20])))


def fit(job):
    point, y, m, n = monitor202.system(*job)
    require(Q[3] == 53 and len(n.T) == len(y)+20, "Prime order")
    design = np.column_stack((m, n[:, 11]))
    noise = np.column_stack((n[:, :11], n[:, 12:]))
    a, info = monitor202.inverse(design, noise)
    values = np.r_[point, 0.]+a@y
    require(np.isfinite(values).all(), "Nonfinite solve")
    return dict(pairs=len(y), raw=values.tolist(), scale=np.linalg.norm(a@noise, axis=1).tolist(),
                **info)


def run(args):
    src = pins(*SOURCE)
    # Only the eleven packets and the committed forecasts are visible.
    with patch.object(forecast200, "path", path):
        packets = forecast200.observations()
    bank = check("predictions.json")["details"]
    jobs = blind_map(prepare, list(zip(packets, bank, strict=True)), args)
    original = blind_map(response, jobs, args)
    with patch.object(monitor202, "TARGETS", SIX):
        same = blind_map(fit, jobs, args)
        with patch.object(monitor202, "kernel", extended):
            extra = blind_map(fit, jobs, args)
    rows = []
    for d, a, b, c in zip(bank, original, same, extra, strict=True):
        require(a["full"] == d["estimates"]["values"]["full"] and a["response"] != 0, "Replay")
        require(b["pairs"] == 29 and c["pairs"] == 46, "Unexpected sites")
        contrast = (a["full"][3]-c["raw"][3])/a["response"]
        rows.append(dict(previous=a, same=b, extra=c, contrast=contrast,
                         receipt=d["attempts"][-1]["fit"]["receipt"]))
    finish("forecasts53.json", src, args.write, targets=SIX, rows=rows)


if __name__ == "__main__":
    run(options(__doc__))
