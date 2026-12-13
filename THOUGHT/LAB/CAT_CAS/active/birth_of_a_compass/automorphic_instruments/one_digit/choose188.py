"""Ask which coefficient to refine, using only public six-place values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B choose188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from digitbase import H, P, check, finish, older, options, pins, require
from profiles import SOURCE, a, c, infer, previous
from window import fit_local
from design import STEPS, both, factor, kernel

INPUT = ("choose188.py", *older("window.py", *SOURCE), "public.json")


def anchor(x):
    spectrum = a.Dirichlet(P, x).evaluate(a.LINE)
    spectrum[[0, -1]] *= .5
    model = a.Fit(c.SMALL, a.LINE, spectrum)
    r, loss = model.fit(190)
    items = [(loss, r)]
    for lower in (8., 189.75):
        point = minimize_scalar(lambda z: model.defect(lower+z), bounds=(0., .25),
                                method="bounded", options={"xatol": 1e-11})
        require(point.success, "Endpoint search")
        items.append((float(point.fun), float(lower+point.x)))
    error, r = min(items)
    held = a.Fit(c.CHECKS[.02], a.LINE, spectrum).defect(r)
    require(np.isfinite([r, error, held]).all(), "Invalid radius")
    return dict(r=r, train=error, held=held, flag=bool(max(error, held) > 1e-6))


def loan(x):
    y, receipt = previous.borrow(np.asarray(x, dtype=float), np.random.default_rng(538152))
    require(receipt["before"] == receipt["after"] and receipt["changed"] > 0 and
            np.array_equal(y, x), "Dirty tape")
    return y, receipt


def fit(x):
    y, receipt = loan(x)
    narrow = anchor(y)
    wide = fit_local(y, narrow["r"], 224, 8)
    require(np.isfinite([wide["r"], *wide["raw"]]).all(), "Nonfinite fit")
    return dict(narrow=narrow, wide=wide, receipt=receipt)


def pick(spans):
    require(len(spans) == len(P) and np.isfinite(spans).all(), "Responses")
    return int(np.argmax(np.abs(spans)))


def choose(packet):
    base = fit([z/10**6 for z in packet])
    x = np.asarray([z/10**6 for z in packet])
    r = base["wide"]["r"]
    u = np.log(2*np.pi*41/r)+np.asarray(STEPS)/100
    column = both(kernel(u, r)[0])

    def fixed(values):
        terms = column@factor(values)[0]
        sites = np.column_stack((u, terms[:, 1:3], np.zeros(len(u)), -terms[:, 0]))
        return infer(float(values[0]), r, sites)["raw"][2]

    require(abs(fixed(x)-base["wide"]["raw"][2]) < 1e-7, "Fixed response drift")
    spans = dict(fixed=[], refit=[])
    for delta in H*np.eye(len(x)):
        spans["fixed"].append(fixed(x+delta)-fixed(x-delta))
        plus, minus = [fit_local(v, base["narrow"]["r"], 224, 8) for v in (x+delta, x-delta)]
        spans["refit"].append(plus["raw"][2]-minus["raw"][2])
    request = {arm: int(P[pick(z)]) for arm, z in spans.items()}
    return dict(base=base, spans=spans, request=dict(**request, two=2))


def blind_map(fun, jobs, args):
    # All requested inputs are in memory before the predictor starts.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected read")), \
                patch("io.open", side_effect=ValueError("Unexpected read")):
            out = list(pool.map(fun, jobs if args.write else jobs[::-1]))
    return out if args.write else out[::-1]


def run(args):
    src = pins(*INPUT)
    panel = check("public.json")
    require(tuple(panel["primes"]) == P and len(panel["packets"]) >= 10, "Public inputs")
    rows = blind_map(choose, panel["packets"], args)
    finish("choices.json", src, args.write, rows=rows)


if __name__ == "__main__":
    run(options(__doc__))
