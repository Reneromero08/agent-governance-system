"""Keep blind search, site choice, numerical forecasts, matching and fourth roots separate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast204.py plan --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band204 import ARMS, WIDTH, CEILING, COUNT, TARGETS, check, finish, options, path, pins, require
from choose188 import blind_map, loan
import fixed202
import forecast194
import forecast200 as base
import forecast202 as previous
from gas196 import POINTS, pairs, product
import guard200
import monitor202
import placement202
from profiles import BoundedContour
import predict53
import shape204 as shape

LINKS = ("forecast204.py", "shape204.py", "predict53.py", "placement202.py", "fixed202.py",
         "TRANSFER202.md", "PLACEMENT202.md", "TAIL202.md", *previous.LINKS)
READERS = dict(original=monitor202.kernel, fixed=fixed202.fixed,
               dense=placement202.dense, shifted=predict53.extended)


def reader():
    with patch.object(base, "path", path):
        return base.observations()


def plan(args):
    src = pins(*LINKS, "eleven.json")
    packets = reader()
    with patch.multiple(base, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), patch.object(previous, "WIDTH", WIDTH):
        attempts = previous.choose(packets, args)
    active, jobs = prepare(packets, attempts)
    with patch.object(monitor202, "kernel", shape.append):
        rows = blind_map(shape.plan, jobs, args)
    finish("plans.json", src, args.write, attempts=attempts, active=active, rows=rows,
           offsets=shape.OFFSETS, fields=["a", "c", "b", "raw"])


def prepare(packets, attempts):
    active, jobs = [], []
    for i, (p, tries) in enumerate(zip(packets, attempts, strict=True)):
        x, receipt = loan([q/1e6 for q in p])
        require(len(tries) == 1+bool(tries[0]["alarms"]) and all(
            v["fit"]["receipt"] == receipt and v["alarms"] == previous.alarms(v) for v in tries), "Search")
        if not tries[-1]["alarms"]:
            active.append(i)
            w = tries[-1]["fit"]["wide"]
            jobs.append((x, w["r"], w["inferred"]))
    return active, jobs


def waves(item, contour):
    p, attempts, six, eight, alone = item
    x, receipt = loan([q/1e6 for q in p])
    anchor = attempts[-1]["fit"]
    detail = dict(product=product(x), six=six, eight=eight, alone=alone)
    if attempts[-1]["alarms"]:
        require(six is None and eight is None and alone is None, "Forecast after abstention")
        return {k: guard200.abstain(receipt) for k in ARMS}, detail
    v = six["fixed"]["raw"]
    fit = dict(receipt=receipt, wide=dict(r=v[4], inferred=v[0]))
    reads = {k: dict(base.forecast(x, trial, contour), abstained=False)
             for k, trial in (("anchor", anchor), ("fixed", fit))}
    return reads, detail


def predict(args):
    src = pins(*LINKS, "eleven.json", "plans.json")
    packets, plans = reader(), check("plans.json")
    attempts = plans["attempts"]
    active, jobs = prepare(packets, attempts)
    require(active == plans["active"] and tuple(plans["offsets"]) == shape.OFFSETS, "Job order")
    answers = {}
    for k, kernel in READERS.items():
        with patch.multiple(monitor202, TARGETS=TARGETS, kernel=kernel):
            answers[k] = blind_map(predict53.fit, jobs, args)
    with patch.multiple(monitor202, TARGETS=shape.EIGHT, kernel=shape.append):
        eight = blind_map(shape.forecast, list(zip(jobs, plans["rows"], strict=True)), args)
    with patch.multiple(monitor202, TARGETS=shape.EIGHT, kernel=shape.two):
        alone = blind_map(shape.replay, jobs, args)
    inputs = [(p, v, None, None, None) for p, v in zip(packets, attempts, strict=True)]
    for j, i in enumerate(active):
        inputs[i] = (packets[i], attempts[i], {k: v[j] for k, v in answers.items()}, eight[j], alone[j])
    contour = BoundedContour.build(1.50, 1216)
    results = blind_map(lambda job: waves(job, contour), inputs, args)
    finish("predictions.json", src, args.write, rows={k: [r[k] for r, _ in results] for k in ARMS},
           details=[d for _, d in results], targets=shape.EIGHT, points=pairs(POINTS[1:]))


if __name__ == "__main__":
    args = options(__doc__, ("plan", "predict", "match", "fourth"))
    if args.stage == "plan":
        plan(args)
    elif args.stage == "predict":
        predict(args)
    else:
        module = forecast194 if args.stage == "match" else guard200
        with patch.multiple(module, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            getattr(module, args.stage)(args.write)
