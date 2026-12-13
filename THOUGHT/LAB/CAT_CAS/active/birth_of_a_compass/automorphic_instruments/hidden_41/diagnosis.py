"""Post hoc diagnostics. No changes to the registered estimator or thresholds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnosis.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from math import pi

import numpy as np

from base41 import KNOWN, BANDS, check, finish, options, pins, require
from design import T, DECAY, SHIFT
from score import source, truth


def response47(sites, r, a2):
    # The only multiples through 96 are 47 and 94.
    u = np.array(sites)[:, 0]
    v = np.exp(np.r_[u, -u])
    x = (2*pi*np.outer(v, [47, 94])).reshape(-1, 1)
    f = np.exp(-x*DECAY)*np.cos(r*T-x*SHIFT)
    f[:, [0, -1]] *= .5
    h = v**1.5*(np.sum(f, axis=1).reshape(-1, 2)@[47, 94*a2])/192
    return h[:17]+h[17:]


def projection(row, vector, arm):
    data = np.asarray(row["sites"])[:, 1:3]
    if arm == "all":
        return np.linalg.lstsq(data, vector, rcond=None)[0]
    ix = row["estimates"][arm]["sites"]
    return np.linalg.solve(data[ix], vector[ix])


def compare(k, data):
    rows, prefixes, forecasts = (d["panels"][k] for d in data)
    targets = truth(k, prefixes)
    references = {t["index"]: float(t["searches"][1]["zeros"][3]) for t in source(k, "references")}
    known = {t["index"]: float(t["coefficients"][46]) for t in source(k, "reference_inputs")
             } if k in KNOWN else {}
    sites = []
    for f, prefix, t, z in zip(rows, prefixes, targets, forecasts, strict=True):
        truth_pair = np.array([t["x41"], t["x43"]])
        d = {a: abs(z[a][3]-references[t["index"]]) for a in ("primary", "zero", "inward")}
        e = {a: (f["estimates"][a]["raw"]-truth_pair).tolist() for a in ("primary", "fixed", "all")}
        effect = {}
        if known:
            term = response47(f["sites"], f["r"], float(prefix[0]))*known[t["index"]]
            effect = {a: projection(f, term, a).tolist() for a in e}
        sites.append(dict(index=t["index"], fourth=d, errors=e, from47=effect))
    return sites


def summarize(rows):
    q = {a: np.array([t["fourth"][a] for t in rows]) for a in ("primary", "zero", "inward")}
    metrics = {a: dict(median=float(np.median(x)), within_001=int(sum(x <= .001)))
               for a, x in q.items()}
    win = int(sum(q["primary"] < q["zero"]))
    first = int(sum(abs(t["errors"]["primary"][0]) < abs(t["errors"]["fixed"][0]) for t in rows))
    return dict(n=len(rows), nodes=metrics, fourth_wins_vs_zero=win, first_wins_vs_fixed=first)


def contamination(rows):
    report = {}
    for arm in ("all", "fixed", "primary"):
        actual = np.array([row["errors"][arm] for row in rows])
        effect = np.array([row["from47"][arm] for row in rows])
        residual = actual-effect
        report[arm] = dict(mean=np.mean(abs(actual), axis=0).tolist(),
                           residual_mean=np.mean(abs(residual), axis=0).tolist(),
                           correlation=[float(np.corrcoef(x, y)[0, 1]) for x, y in zip(actual.T, effect.T)],
                           before=np.sum(abs(actual) > .01, axis=0).tolist(),
                           after=np.sum(abs(residual) > .01, axis=0).tolist())
    return report


def run(write):
    src = pins("diagnosis.py", "results.json", "audit.json", *check("results.json")["sources"])
    data = [check(f) for f in ("fits.json", "prefixes.json", "forecasts.json")]
    panels = {k: compare(k, data) for k in BANDS}
    all_states = [row for rows in panels.values() for row in rows]
    old = [row for k in KNOWN for row in panels[k]]
    require(len(old) == 469 and len(all_states) == 523, "Wrong scope")
    effects = contamination(old)
    summary = {k: summarize(v) for k, v in panels.items()}
    print("All", summarize(all_states))
    for k, result in effects.items():
        print(k, result)
    finish("diagnosis.json", src, write, summary=summary, combined=summarize(all_states),
           published=effects, panels=panels)


if __name__ == "__main__":
    run(options(__doc__).write)
