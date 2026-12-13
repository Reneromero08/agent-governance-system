"""Run the edge-aware global search and the two blind wave forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast202.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band202 import ARMS, WIDTH, CEILING, COUNT, TARGETS, check, finish, options, path, pins, require
import anchor200
from choose188 import blind_map, loan
import forecast194
import forecast200 as base
from gas196 import POINTS, pairs, product
import guard200
from monitor202 import estimate
from profiles import BoundedContour
import search198
from window import grid

LINKS = ("forecast202.py", "monitor202.py", *guard200.LINKS)


def alarms(row):
    w = row["fit"]["wide"]
    return [key for key, condition in (("rank", min(row["ranks"].values()) < 2),
            ("hecke", not guard200.hecke(w["inferred"])), ("edge", w["edge"])) if condition]


def choose(packets, args):
    line, _ = grid(WIDTH, 8)
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    sites = base.kernels(line)
    locate = search198.locate

    def attempt(p):
        row = anchor200.anchor(p, powers, sites)
        return dict(fit=row["fit"], ranks=row["ranks"], alarms=alarms(row))

    def inner(s, h):
        require(h == .02, "Unexpected start")
        return locate(s, .01)

    with base.band(), patch.object(anchor200, "WIDTH", WIDTH):
        rows = blind_map(attempt, packets, args)
        ids = [i for i, row in enumerate(rows) if row["alarms"]]
        with patch.object(search198, "locate", inner):
            retries = blind_map(attempt, [packets[i] for i in ids], args)
    result = [[row] for row in rows]
    for i, retry in zip(ids, retries, strict=True):
        result[i].append(retry)
        print("Retry", i, rows[i]["alarms"], retry["alarms"], flush=True)
    return result


def predict(item, contour):
    packet, attempts = item
    x, receipt = loan([q/1e6 for q in packet])
    require(all(v["fit"]["receipt"] == receipt for v in attempts), "Packet receipt")
    t = attempts[-1]
    detail = dict(attempts=attempts, product=product(x), estimates=None)
    if t["alarms"]:
        return {k: guard200.abstain(receipt) for k in ARMS}, detail
    w = t["fit"]["wide"]
    d = estimate(x, w["r"], w["inferred"])
    detail["estimates"] = d
    full = d["values"]["full"]
    fit = dict(receipt=receipt, wide=dict(r=full[-1], inferred=full[0]))
    arms = {k: dict(base.forecast(x, f, contour), abstained=False)
            for k, f in (("anchor", t["fit"]), ("full", fit))}
    return arms, detail


def run(args):
    src = pins(*LINKS, "eleven.json")
    with patch.multiple(base, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT, path=path):
        packets = base.observations()
        attempts = choose(packets, args)
    contour = BoundedContour.build(1.50, 1216)
    jobs = list(zip(packets, attempts, strict=True))
    results = blind_map(lambda item: predict(item, contour), jobs, args)
    rows = {k: [x[k] for x, _ in results] for k in ARMS}
    finish("predictions.json", src, args.write, rows=rows, details=[d for _, d in results],
           targets=TARGETS, points=pairs(POINTS[1:]))


if __name__ == "__main__":
    args = options(__doc__, ("fit", "match", "fourth"))
    if args.stage == "fit":
        run(args)
    elif args.stage == "match":
        with patch.multiple(forecast194, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            forecast194.match(args.write)
    else:
        with patch.multiple(guard200, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            guard200.fourth(args.write)
