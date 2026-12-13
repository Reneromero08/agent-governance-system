"""Retain the failed anchor, allow abstention and charge a separately triggered search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B guard200.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band200 import ARMS as PRIMARY, P, WIDTH, check, finish, options, pins, require
from choose188 import blind_map, loan
from enclose import Sine, isolate
import forecast194
import forecast200 as base
from gas196 import POINTS, pairs, product
from mixture200 import hidden, plan, value
from profiles import BoundedContour
from window import Dirichlet, grid
import anchor200
import search198

LINKS = ("guard200.py", "anchor200.py", "FAULT200.md", *base.LINKS)
ARMS = (*PRIMARY, "guard")


def hecke(w):
    return 37*w*w <= 38*38


def convert(row):
    fit = row["fit"]
    valid = all(n == 2 for n in row["ranks"].values())
    records = ([base.response(np.array(row["raw"][str(h)]), h) for h in base.STEPS]
               if valid else [])

    def fixed(h):
        return dict(steps=[h], t="0", risk2=None)

    choices = (plan(records) if valid else
               dict(anchor=dict(r=fixed(20), w=fixed(20)), fixed=dict(r=fixed(15), w=fixed(25))))
    return dict(fit=fit, records=records, choices=choices, valid=valid,
                admissible=hecke(fit["wide"]["inferred"]))


def choose(args):
    src = pins(*LINKS, "anchors.json", "eleven.json")
    anchors = check("anchors.json")["rows"]
    packets = base.observations()
    rows = blind_map(convert, anchors, args)
    require(len(packets) == len(rows), "Missing anchor")
    triggered = [i for i, v in enumerate(rows) if not (v["valid"] and v["admissible"])]
    line, _ = grid(WIDTH, 8)
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    sites = base.kernels(line)
    locate = search198.locate

    def inner(s, h):
        require(h == .02, "Changed initial method")
        return locate(s, .01)

    def retry(x):
        return convert(anchor200.anchor(x, powers, sites))

    with base.band(), patch.object(search198, "locate", inner):
        new = blind_map(retry, [packets[i] for i in triggered], args)
    for i, pick in zip(triggered, new, strict=True):
        require(pick["fit"]["receipt"] == rows[i]["fit"]["receipt"], "Packet changed")
        rows[i]["retry"] = pick
        print("Retry", i, pick["valid"], pick["admissible"], pick["fit"]["global_r"])
    finish("choices.json", src, args.write, rows=rows, triggered=triggered)


def setup(item):
    packet, pick = item
    if pick["valid"]:
        return base.prepare(item)
    x, receipt = loan([v/1e6 for v in packet])
    require(pick["fit"]["receipt"] == receipt, "Anchor order")
    s = Dirichlet(P[:11], x).evaluate(grid(WIDTH, 8)[0])
    return x, s, search198.column(x, s), pick


def abstain(receipt):
    return dict(abstained=True, fit=dict(receipt=receipt), triple=dict(roots=[], resolved=[]))


def predict(item, contour):
    (x, _, _, pick), fits = item
    rr = {h: q["r"] for h, q in fits.items()}
    ww = {h: q["inferred"] for h, q in fits.items()}
    receipt = pick["fit"]["receipt"]
    cache, arms = {}, {}
    for arm, choice in pick["choices"].items():
        if pick.get("only_retry") and arm != "adaptive":
            continue
        r, w = value(choice["r"], rr), value(choice["w"], ww)
        fit = dict(receipt=receipt, wide=dict(r=r, inferred=w))
        if r not in cache:
            cache[r] = base.forecast(x, fit, contour)
        arms[arm] = dict(cache[r], fit=fit, abstained=False)
    for arm in PRIMARY:
        arms.setdefault(arm, abstain(receipt))
    extra = hidden(pick["records"], ww) if pick["valid"] else dict(single=None, both=None)
    return arms, dict(fits=fits, extra=extra, product=product(x))


def fit(args):
    src = pins(*LINKS, "eleven.json", "choices.json")
    packets, selected = base.observations(), check("choices.json")
    rows = selected["rows"]
    items = list(zip(packets, rows, strict=True))
    ids = {}
    for j in selected["triggered"]:
        alt = rows[j]["retry"]
        if alt["valid"] and alt["admissible"]:
            ids[j] = len(items)
            items.append((packets[j], dict(alt, only_retry=True)))
    line, _ = grid(WIDTH, 8)
    with base.band():
        jobs = blind_map(setup, items, args)
        fits = [{20: v["fit"]["wide"]} for _, v in items]
        for h, k in base.kernels(line).items():
            if h != 20:
                with patch.object(search198, "grid", return_value=(line, k)):
                    results = blind_map(base.local, jobs, args)
                for bundle, result in zip(fits, results, strict=True):
                    bundle[h] = result
    contour = BoundedContour.build(1.50, 1216)
    results = blind_map(lambda t: predict(t, contour), list(zip(jobs, fits, strict=True)), args)
    forecasts = {k: [] for k in ARMS}
    details = []
    for j, (arms, detail) in enumerate(results[:len(rows)]):
        for k in PRIMARY:
            forecasts[k].append(arms[k])
        if j in ids:
            guard, detail["retry"] = results[ids[j]]
            forecasts["guard"].append(guard["adaptive"])
        elif j in selected["triggered"]:
            forecasts["guard"].append(abstain(rows[j]["fit"]["receipt"]))
        else:
            forecasts["guard"].append(arms["adaptive"])
        details.append(detail)
    finish("predictions.json", src, args.write, rows=forecasts, details=details, points=pairs(POINTS[1:]))


def fourth(write):
    src = pins(*LINKS, "predictions.json", "matches.json")
    require(set(check("matches.json")["matches"]) == set(ARMS), "Missing decisions")
    bank = check("predictions.json")["rows"]
    out = {}
    for k in ARMS:
        out[k] = []
        for t in bank[k]:
            q = (dict(roots=[], resolved=[]) if t["abstained"] else isolate(Sine(t["b"]), t["screen"], 4))
            require(q["resolved"][:3] == t["triple"]["resolved"], "Triple drift")
            out[k].append(q)
    finish("fourths.json", src, write, rows=out)


if __name__ == "__main__":
    args = options(__doc__, ("choose", "fit", "match", "fourth"))
    if args.stage == "choose":
        choose(args)
    elif args.stage == "fit":
        fit(args)
    elif args.stage == "match":
        with patch.multiple(forecast194, pins=pins, check=check, finish=finish, ARMS=ARMS, LINKS=LINKS):
            forecast194.match(args.write)
    else:
        fourth(args.write)
