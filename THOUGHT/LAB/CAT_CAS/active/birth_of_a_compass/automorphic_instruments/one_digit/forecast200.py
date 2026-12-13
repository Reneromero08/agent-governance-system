"""Choose sites using only the anchor, then forecast waves and three hidden prime weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast200.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from contextlib import contextmanager
import json
from unittest.mock import patch

import numpy as np

from band200 import ARMS, CEILING, COUNT, P, TARGETS, WIDTH, check, finish, options, path, pins, require
from digitbase import HERE
from choose188 import blind_map, loan
import forecast194
from forecast198 import LINKS as PREVIOUS, forecast
from gas196 import POINTS, pairs, product
from mixture200 import hidden, plan, value
from profiles import BoundedContour
import search198
import sites198
from window import Dirichlet, grid

LINKS = ("forecast200.py", "mixture200.py", "SITES198.md", "sites198.py", "score198.py", *PREVIOUS)
STEPS = sites198.SPACINGS


@contextmanager
def band():
    with patch.multiple(search198, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), \
            patch.object(sites198, "WIDTH", WIDTH), search198.band():
        yield


def observations():
    # Input provenance is checked by the separate scorer. No transit to hidden inputs.
    data = json.loads((HERE/path("eleven.json")).read_bytes())
    packets = data["packets"]
    require(tuple(data["primes"]) == P[:11] and len(packets) >= 10 and all(
        len(x) == 11 and all(type(t) is int for t in x) for x in packets), "Input format")
    return packets


def kernels(line):
    return {h: grid(WIDTH, 8)[1] if h == 20 else
            np.exp(-(line[:, None]-.5)*(h/1000*np.arange(-4, 5))) for h in STEPS}


def response(raw, h):
    risk = sites198.sensitivity(raw)
    z = raw.real
    m = (z+z[:, ::-1]).T
    scale = np.r_[np.full(11, 5e-7/np.sqrt(3)), np.ones(3)]
    directions = np.linalg.lstsq(m[:, :2], m[:, 2:]*scale, rcond=None)[0]
    require(np.array_equal(np.linalg.norm(directions, axis=1), [risk[k] for k in TARGETS]),
            "Changed sensitivity")
    return dict(step=h, risk=risk, directions={k: v.tolist() for k, v in zip(TARGETS, directions, strict=True)})


def choose_one(packet, powers, sites):
    x, receipt = loan([u/1e6 for u in packet])
    line, _ = grid(WIDTH, 8)
    s = Dirichlet(P[:11], x).evaluate(line)
    search = search198.locate(s, .02)
    anchor = search198.refine(s, search["global_r"], search198.column(x, s))
    fit = dict(receipt=receipt, **search, wide=anchor)
    # prepare() reads just global_r and receipt from its first fit. It uses
    # the projected estimate as the linearization point for all eight designs.
    job = sites198.prepare((packet, {"fit": fit}, {"fit": fit}), powers)
    records = [response(job["matrix"]@sites[h], h) for h in STEPS]
    return dict(fit=fit, records=records, choices=plan(records))


def choose(args):
    src = pins(*LINKS, "eleven.json")
    packets = observations()
    line, _ = grid(WIDTH, 8)
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    sites = kernels(line)
    with band():
        rows = blind_map(lambda p: choose_one(p, powers, sites), packets, args)
    finish("choices.json", src, args.write, rows=rows)


def prepare(item):
    packet, pick = item
    x, receipt = loan([u/1e6 for u in packet])
    require(pick["fit"]["receipt"] == receipt and pick["choices"] == plan(pick["records"]),
            "Plan or packet drift")
    s = Dirichlet(P[:11], x).evaluate(grid(WIDTH, 8)[0])
    return x, s, search198.column(x, s), pick


def local(job):
    _, s, b, pick = job
    return search198.refine(s, pick["fit"]["global_r"], b)


def predict(item, contour):
    (x, _, _, pick), fits = item
    rr = {k: t["r"] for k, t in fits.items()}
    ww = {k: t["inferred"] for k, t in fits.items()}
    arms, cache = {}, {}
    for arm, choice in pick["choices"].items():
        r = value(choice["r"], rr)
        w = value(choice["w"], ww)
        fit = dict(receipt=pick["fit"]["receipt"], wide=dict(r=r, inferred=w))
        if r not in cache:
            cache[r] = forecast(x, fit, contour)
        arms[arm] = dict(cache[r], fit=fit)
    return arms, dict(fits=fits, extra=hidden(pick["records"], ww), product=product(x))


def fit(args):
    src = pins(*LINKS, "eleven.json", "choices.json")
    packets, frozen = observations(), check("choices.json")["rows"]
    line, _ = grid(WIDTH, 8)
    sites = kernels(line)
    with band():
        jobs = blind_map(prepare, list(zip(packets, frozen, strict=True)), args)
        fits = [{20: v["fit"]["wide"]} for v in frozen]
        for h, k in sites.items():
            if h != 20:
                with patch.object(search198, "grid", return_value=(line, k)):
                    results = blind_map(local, jobs, args)
                for bundle, result in zip(fits, results, strict=True):
                    bundle[h] = result
    contour = BoundedContour.build(1.50, 1216)
    items = list(zip(jobs, fits, strict=True))
    results = blind_map(lambda item: predict(item, contour), items, args)
    rows = {k: [v[k] for v, _ in results] for k in ARMS}
    finish("predictions.json", src, args.write, rows=rows, details=[t for _, t in results],
           points=pairs(POINTS[1:]))


if __name__ == "__main__":
    args = options(__doc__, ("choose", "fit", "match", "fourth"))
    if args.stage == "choose":
        choose(args)
    elif args.stage == "fit":
        fit(args)
    else:
        with patch.multiple(forecast194, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            (forecast194.match if args.stage == "match" else forecast194.fourth)(args.write)
