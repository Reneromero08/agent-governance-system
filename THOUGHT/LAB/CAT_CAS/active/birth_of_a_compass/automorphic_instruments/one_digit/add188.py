"""Test transfer of a linear response rule to the simultaneous twelve-digit change.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B add188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import sqrt

import numpy as np

from digitbase import H, P, check, digit, finish, midpoint, options, pins, require
from choose188 import INPUT, blind_map
from design import STEPS, both, factor, kernel
from exchange188 import align
from profiles import infer
from reopen import initialize, restart


def movement(spans, digits):
    return sum(s*(2*d-9)/20 for s, d in zip(spans, digits, strict=True))


def fixed_spans(x, wide):
    r = wide["r"]
    u = np.log(2*np.pi*41/r)+np.asarray(STEPS)/100
    column = both(kernel(u, r)[0])

    def solve(values):
        terms = column@factor(values)[0]
        sites = np.column_stack((u, terms[:, 1:3], np.zeros(len(u)), -terms[:, 0]))
        return infer(float(values[0]), r, sites)["raw"][2]

    require(abs(solve(x)-wide["raw"][2]) < 1e-7, "Fixed reconstruction")
    return [solve(x+h)-solve(x-h) for h in H*np.eye(len(P))]


def predict(job):
    # Freeze the predicted movements without performing the all-coordinate fit.
    packet, choice, digits = job
    x = np.array([v/10**6 for v in packet])
    w = choice["restart"]["wide"]
    stationary = fixed_spans(x, w)
    return dict(refit=movement(choice["spans"], digits), fixed=movement(stationary, digits),
                zero=0., base=w["raw"][2], initial_restart=choice["action"]["attempted"])


def paid(x):
    raw = initialize(x, 192)
    final, action = restart(x, raw, 192)
    return dict(weight=final["wide"]["raw"][2], radius=final["wide"]["r"],
                triggered=action["attempted"], residual=final["wide"]["defect"],
                receipt=final["receipt"])


def summary(rows):
    result = {}
    for k in ("fixed", "zero", "refit"):
        delta = [v["estimate"][k]-v["actual"] for v in rows]
        result[k] = dict(rmse=sqrt(sum(e*e for e in delta)/len(rows)), maximum=max(map(abs, delta)))
    return result


def run(args):
    src = pins("ADDITION.md", "RESTART.md", "add188.py", *INPUT, "exchange188.py", "reopen.py",
               "choose190.py", "choices.json", "alternatives.json", "results.json",
               "t190_public.json", "t190_choices.json", "t190_catalogue.json", "t190_predictions.json")
    before = []
    for c, row in zip(check("choices.json")["rows"], check("alternatives.json")["rows"], strict=True):
        base = c["base"]["wide"]["raw"][2]
        predicted = {k: movement(c["spans"][k], row["digits"]) for k in ("fixed", "refit")}
        before.append(dict(estimate=dict(**predicted, zero=0.), actual=row["all"]["raw"][2]-base))
    public = check("t190_public.json")["packets"]
    orders = check("t190_choices.json")["rows"]
    forms = align(check("t190_catalogue.json")["forms"], public)
    jobs, packets = [], []
    for x, c, f in zip(public, orders, forms, strict=True):
        answers = [digit(f["first"][p-1], z) for p, z in zip(P, x, strict=True)]
        packets.append([midpoint(z, j) for z, j in zip(x, answers, strict=True)])
        jobs.append((x, c, answers))
    estimates = blind_map(predict, jobs, args)
    paid_rows = blind_map(paid, packets, args)
    after = [dict(estimate=a, full=r, actual=r["weight"]-a["base"])
             for a, r in zip(estimates, paid_rows, strict=True)]
    older, newer = summary(before), summary(after)
    tests = dict(threshold=newer["refit"]["rmse"] < .00005,
                 improves=all(newer["refit"]["rmse"] < newer[k]["rmse"] for k in ("fixed", "zero")))
    print(older, newer, tests)
    finish("addition.json", src, args.write, development=older, transfer=newer, tests=tests,
           rows=after, development_rows=before,
           changes=sum(a["initial_restart"] != r["triggered"] for a, r in zip(estimates, paid_rows)))


if __name__ == "__main__":
    run(options(__doc__))
