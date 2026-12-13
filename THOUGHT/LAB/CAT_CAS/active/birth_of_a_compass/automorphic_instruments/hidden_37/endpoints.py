"""Evaluate the endpoint diagnostic separately, using only prior arithmetic readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B endpoints.py estimate --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from math import log, pi

import numpy as np
from scipy.optimize import minimize_scalar

from base37 import BANDS, check, finish, options, pins, require
from direct37 import factor
from fit37 import Profile, a, c, roots, spectrum
from nodes37 import WAVE_INPUTS, decide, waves


def full(prefix, r, mesh):
    """Check at low fitted r where 64 terms can truncate significant modes."""
    u = log(2*pi*37/r)
    y = np.exp([-u, -.06, -.04, -.02, 0., .02, .04, .06, u])
    theta = 1.535
    t = np.arange(10*mesh+1)/mesh
    z = 2*pi*np.outer(y, np.arange(1, 513)).reshape(-1, 1)
    values = []
    for j in range(0, len(z), 256):
        x = z[j:j+256]
        h = np.exp(-x*np.cos(theta)*np.cosh(t))*np.cos(r*t-x*np.sin(theta)*np.sinh(t))
        h[:, [0, -1]] *= .5
        values.append(h.sum(axis=1)/mesh)
    profile = (np.concatenate(values).reshape(9, 512)@factor(prefix, 512)[:, :2])*y[:, None]**1.5
    even = profile+profile[::-1]
    x = np.linalg.lstsq(even[:, 1:], -even[:, 0], rcond=None)[0][0]
    return float(np.clip(x, -2., 2.))


def adjust(prefix, fit):
    if max(fit["training"], fit["held"]) <= 1e-6:
        return None
    data, _ = spectrum(prefix)
    model = Profile(c.SMALL, a.LINE, data)
    candidates = [(fit["training"], fit["r"])]
    for start in (8., 179.75):
        best = minimize_scalar(lambda d: model.defect(start+d), bounds=(0., .25),
                               method="bounded", options={"xatol": 1e-11})
        require(best.success, "Endpoint optimizer")
        r = float(start+best.x)
        candidates.append((model.defect(r), r))
    defect, r = min(candidates)
    _, narrow = model.project(r)
    held, _ = Profile(c.CHECKS[.02], a.LINE, data).project(r, narrow)
    u = log(2*pi*37/r)
    sites = np.array([-u, -.06, -.04, -.02, 0., .02, .04, .06, u])
    kernel = np.exp(-(a.LINE[:, None]-.5)*sites)
    loss, value = Profile(kernel, a.LINE, data).project(r)
    answer = dict(r=r, training=defect, held=held, candidates=candidates,
                  locations=dict(p37=dict(u=u, value=value, residual=loss)))
    answer["triples"] = dict(p37=roots(prefix, answer, "p37", 3))
    for name, row in (("original", fit), ("refined", answer)):
        values = [full(prefix, row["r"], density) for density in (192, 256)]
        answer[name] = dict(direct=values, gap=max(abs(v-row["locations"]["p37"]["value"])
                                                   for v in values))
    return answer


def run(stage, write):
    frozen = ["endpoints.py", "ENDPOINTS.md", "direct37.py", "nodes37.py",
              "fit37.py", "fits.json", "prefixes.json"]
    fits, data = [check(name)["panels"] for name in ("fits.json", "prefixes.json")]
    if stage == "estimate":
        src = pins(*frozen)
        by_key = {}
        for key in BANDS:
            rows = [adjust(p, f) for p, f in zip(data[key], fits[key], strict=True)]
            by_key[key] = {str(j): r for j, r in enumerate(rows) if r is not None}
            for j, r in by_key[key].items():
                print(key, j, "new r", r["r"], "held", r["held"],
                      "full checks", r["original"]["gap"], r["refined"]["gap"], flush=True)
        finish("endpoints.json", src, write, panels=by_key)
        return
    frozen.append("endpoints.json")
    patch = check("endpoints.json")["panels"]
    if stage == "match":
        src = pins(*frozen, *WAVE_INPUTS, "matches.json")
        out = {}
        for key in BANDS:
            modified = [patch[key].get(str(j), f)["triples"]["p37"] for j, f in enumerate(fits[key])]
            out[key] = decide([w["first_three"] for w in waves(key)], modified)
        finish("endpoint_matches.json", src, write, panels=out)
    elif stage == "fourth":
        src = pins(*frozen, "endpoint_matches.json", "forecasts.json")
        check("endpoint_matches.json")
        out = {}
        for key in BANDS:
            out[key] = {}
            for j, fit in patch[key].items():
                prediction = roots(data[key][int(j)], fit, "p37", 4)
                require(prediction[:3] == fit["triples"]["p37"], "Triple changed")
                out[key][j] = prediction
        finish("endpoint_fourths.json", src, write, panels=out)


if __name__ == "__main__":
    args = options(__doc__, ("estimate", "match", "fourth"))
    run(args.stage, args.write)
