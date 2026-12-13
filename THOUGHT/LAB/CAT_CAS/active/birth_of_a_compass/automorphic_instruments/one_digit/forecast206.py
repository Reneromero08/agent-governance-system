"""Freeze prime, interval and wave predictions from the eleven-weight packets alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast206.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from unittest.mock import patch
import numpy as np

from band206 import ARMS, TARGETS, check, finish, options, pins, require
from choose188 import blind_map, loan
from fixed202 import fixed
import forecast194
from forecast198 import forecast
from gas196 import POINTS, pairs, product
import guard200
import monitor202 as model
from pairbox206 import FLOORS, intervals
from profiles import BoundedContour
import predict53
import predict67 as old
import shape204 as shape
from search206 import LINKS as PREVIOUS, reader

LINKS = ("forecast206.py", "pairbox206.py", "predict67.py", "DIAGNOSE204.md", *PREVIOUS, "search.json")
SITES = (*old.SITES, 18)
TEN = (*old.NINE, "71")


def five(u, r):
    return shape.append(u, r, SITES)


def costs(data, pair):
    _, y, m, shared, floor = data
    ix = np.r_[0:30, [30+old.SITES.index(j) for j in pair]]
    n = np.column_stack((shared[ix], np.diag(floor[ix])))
    op = model.inverse(m[ix], n)[0]
    impacts = op[6:8]@n
    v = np.sum(impacts[:, :17]**2, axis=1)
    f = np.sum(impacts[:, 17:]**2, axis=1)
    return dict(common=v.tolist(), floor=f.tolist(),
                risk={k: float(max(v+float(scale)**2*f)) for k, scale in FLOORS.items()})


def first(job):
    data = shape.system(job)
    a, b = old.trial(data, old.A), old.trial(data, old.B)
    budgets = {k: costs(data, pair) for k, pair in (("A", old.A), ("B", old.B))}
    chosen = {s: min(budgets, key=lambda k: budgets[k]["risk"][s]) for s in FLOORS}
    gap = b["response"][1]-a["response"][1]
    z = (b["fit"]["raw"][7]-a["fit"]["raw"][7])/gap if gap else None
    return dict(A=a, B=b, denominator=gap, difference=z, budgets=budgets, chosen=chosen)


def solve(data, size, extra):
    center, y, m, shared, floor = (v[:size] if j else v for j, v in enumerate(data))
    require(len(y) == size and size in (34, 35) and extra in (1, 2), "Budget")
    design = np.column_stack((m, shared[:, 11:11+extra]))
    noise = np.column_stack((shared[:, :11], shared[:, 11+extra:], np.diag(floor)))
    op, diag = model.inverse(design, noise)
    values = np.r_[center, np.zeros(extra)]+op@y
    require(np.isfinite(values).all(), "Nonfinite estimate")
    result = dict(raw=values.tolist(), pairs=size, **diag)
    if extra == 1:
        q = op[8]@noise
        require(shape.TAIL[7:] == (71, 73, 79, 83, 89) and len(q) == 16+size, "Noise order")
        result.update(response=np.r_[np.sqrt(3)*q[:11], 2*q[11:16], q[16:], np.zeros(35-size)].tolist(),
                      gain=float(q[11]))
    return result


def second(data):
    a, b = solve(data, 34, 1), solve(data, 35, 1)
    delta = Q(a["gain"])-Q(b["gain"])
    y = Q(a["raw"][8])
    u = (y-Q(b["raw"][8]))/delta if delta else None
    ans = dict(A=a, B=b, hidden71=str(u) if delta else None,
               corrected=str(y-Q(a["gain"])*u) if delta else None)
    return dict(ans, intervals=intervals(ans))


def wave(item, contour):
    packet, facts = item
    x, receipt = loan([v/1e6 for v in packet])
    detail = dict(product=product(x), estimates=facts)
    if facts is None:
        return guard200.abstain(receipt), detail
    six = facts["six"]["raw"]
    fit = dict(receipt=receipt, wide=dict(r=six[4], inferred=six[0]))
    return dict(forecast(x, fit, contour), abstained=False), detail


def predict(args):
    src = pins(*LINKS)
    packets, plan = reader(), check("search.json")
    jobs, active = [], []
    for i, (p, sweeps) in enumerate(zip(packets, plan["logs"], strict=True)):
        t = sweeps[-1]["tested"][-1]
        x, receipt = loan([v/1e6 for v in p])
        require(t["fit"]["receipt"] == receipt and bool(t["alarms"]) == (i in plan["abstentions"]),
                "Packet drift")
        if not t["alarms"]:
            w = t["fit"]["wide"]
            active.append(i)
            jobs.append((x, w["r"], w["inferred"]))
    with patch.multiple(model, TARGETS=TARGETS, kernel=fixed):
        six = blind_map(predict53.fit, jobs, args)
    with patch.multiple(model, TARGETS=shape.EIGHT, kernel=old.four):
        pairs34 = blind_map(first, jobs, args)
    with patch.multiple(model, TARGETS=old.NINE, kernel=old.four):
        joint = blind_map(old.joint, jobs, args)
    recentered = [(job[0], t["raw"][4], t["raw"][0]) for job, t in zip(jobs, six, strict=True)]
    with patch.multiple(model, TARGETS=old.NINE, kernel=five):
        data = blind_map(shape.system, recentered, args)
        dual = blind_map(second, data, args)
    with patch.object(model, "TARGETS", TEN):
        ten = blind_map(lambda d: solve(d, 35, 2), data, args)
    results = [None]*len(packets)
    for i, a, b, c, d, e in zip(active, six, pairs34, joint, dual, ten, strict=True):
        results[i] = dict(six=a, first=b, joint=c, second=d, ten=e)
    contour = BoundedContour.build(1.50, 1216)
    wavejobs = list(zip(packets, results, strict=True))
    out = blind_map(lambda item: wave(item, contour), wavejobs, args)
    print("Predictions", len(active), "decisions", Counter(d["intervals"]["primary"]["decision"] for d in dual))
    finish("predictions.json", src, args.write, rows={"fixed": [q for q, _ in out]},
           details=[d for _, d in out], points=pairs(POINTS[1:]), targets=TEN, sites=SITES)


if __name__ == "__main__":
    args = options(__doc__, ("predict", "match", "fourth"))
    if args.stage == "predict":
        predict(args)
    else:
        module = forecast194 if args.stage == "match" else guard200
        with patch.multiple(module, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            getattr(module, args.stage)(args.write)
