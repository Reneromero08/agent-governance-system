"""Post hoc only. Combine the registered inward offset with the endpoint diagnostic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B combined.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from math import log, pi

import numpy as np

from base37 import BANDS, check, finish, options, pins, require
from direct37 import direct
from fit37 import Profile, a, spectrum
from nodes37 import WAVE_INPUTS, decide, waves
from observe170 import Locked
from score import grade, weight_report


def replay(job):
    prefix, original, change = job
    r = (change or original)["r"]
    data, _ = spectrum(prefix, 538106)
    u = log(2*pi*37/r)-.02
    sites = np.array([-u, -.06, -.04, -.02, 0., .02, .04, .06, u])
    kernel = np.exp(-(a.LINE[:, None]-.5)*sites)
    _, x = Profile(kernel, a.LINE, data).project(r)
    if change is None:
        require(x == original["locations"]["inward"]["value"], "Inward estimate drifted")
    independent = direct(prefix, r)
    central = (change or original)["locations"]["p37"]["value"]
    require(abs(independent["inward"]["value"]-x) < 1e-6 and
            abs(independent["p37"]["value"]-central) < 1e-6, "Bessel sum drift")
    measured = {}
    for name, value in (("zero", 0.), ("inward", x)):
        measured[name] = Locked([*prefix, value], r, 538107).roots(8, 4)
    return dict(x=x, baseline=central, locations=independent, predictions=measured)


def assess(key, rows, targets):
    ids = [t["index"] for t in targets]
    truth = np.array([t["x37"] for t in targets])
    wave = waves(key)
    grades = {}
    for arm in ("inward", "zero"):
        x = np.array([z["x"] if arm == "inward" else 0. for z in rows])
        stats = weight_report(ids, x, truth)
        z = [r["predictions"][arm] for r in rows]
        matched = decide([w["first_three"] for w in wave], [q[:3] for q in z])
        grades[arm] = dict(weights=stats, nodes=grade(wave, matched, z, targets, stats["missed"]))
    # The following decomposition requires the answers and is not an estimator.
    e = np.array([r["baseline"] for r in rows])-truth
    new = np.array([r["x"] for r in rows])-truth
    bias = np.array([r["locations"]["p37"]["from41"]*t["x41"]
                     for r, t in zip(rows, targets, strict=True)])
    noisy = abs(bias) > .01
    misses = abs(e) > .01
    statistics = dict(inward_better=int(sum(abs(new) < abs(e))),
                      above=int(sum(noisy)), explained=int(sum(misses & noisy)),
                      missed=int(sum(misses)), residual=float(np.abs(e-bias).mean()),
                      correlation_41=float(np.corrcoef(e, bias)[0, 1]))
    print(key, statistics, flush=True)
    for arm, g in grades.items():
        print(arm, g["weights"]["within_01"], g["weights"]["mean"], g["weights"]["maximum"],
              g["nodes"]["both"], g["nodes"]["all_three"], g["nodes"]["fourth_max"], flush=True)
    return dict(arms=grades, diagnostic=statistics, rows=rows)


def combined(write, workers):
    src = pins("combined.py", "results.json", "fits.json", "prefixes.json", "endpoints.json",
               "answers.json", "score.py", "direct37.py", "fit37.py", "nodes37.py", *WAVE_INPUTS)
    check("results.json")
    inputs, fits, patches = (check(file+".json")["panels"] for file in
                             ("prefixes", "fits", "endpoints"))
    estimates = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for key in BANDS:
            jobs = [(p, f, patches[key].get(str(j))) for j, (p, f) in
                    enumerate(zip(inputs[key], fits[key], strict=True))]
            estimates[key] = list(executor.map(replay, jobs))
    answers = check("answers.json")["panels"]
    reports = {key: assess(key, estimates[key], answers[key]["rows"]) for key in BANDS}
    finish("combined.json", src, write, panels=reports, post_hoc=True)


if __name__ == "__main__":
    args = options(__doc__)
    combined(args.write, args.workers)
