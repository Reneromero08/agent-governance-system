"""Advance only the first edge-only candidate, preserving the original abstentions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh retry210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band210 import WIDTH, CEILING, COUNT, check, committed, finish, options, pins, require
import anchor200
from choose188 import blind_map
import forecast200 as base
import forecast206
from forecast202 import alarms
import predict208
import search198
from window import grid

SRC = ("retry210.py", "EDGE210.md", "extension.json", "predictions.json", *predict208.SRC)


def advance(origin, attempt):
    steps = []
    start = next((i for i, row in enumerate(origin) if row["alarms"] == ["edge"]), None)
    if start is not None:
        prev = origin[start]
        for _ in range(8):
            r = prev["fit"]["wide"]["r"]
            if not 8 <= r <= CEILING:
                break
            prev = attempt(r)
            require(prev["fit"]["global_r"] == r, "Skipped endpoint")
            if not 8 <= prev["fit"]["wide"]["r"] <= CEILING:
                prev["alarms"].append("outside")
            steps.append(prev)
            if prev["alarms"] != ["edge"]:
                break
    return dict(start=start, steps=steps, accepted=bool(steps and not steps[-1]["alarms"]))


def follow(packets, plan):
    line = grid(WIDTH, 8)[0]
    powers = np.exp(-line[:, None]*np.log(np.arange(1, 513)))
    traces = []
    with patch.multiple(base, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT), \
            patch.object(anchor200, "WIDTH", WIDTH), base.band():
        sites = base.kernels(line)
        for i in plan["abstentions"]:
            prior = plan["logs"][i][-1]["tested"]
            require(all(t["alarms"] and t["alarms"] == alarms(t) for t in prior), "Not an abstention")

            def attempt(r):
                with patch.object(search198, "locate", return_value=dict(global_r=r)):
                    row = anchor200.anchor(packets[i], powers, sites)
                return dict(fit=row["fit"], ranks=row["ranks"], alarms=alarms(row))

            trace = advance(prior, attempt)
            traces.append(dict(packet=i, **trace))
            print("Endpoint", i, "candidate", trace["start"], "fits", len(trace["steps"]),
                  "accepted", trace["accepted"], flush=True)
    return traces


def extend(packets, traces, args):
    chosen = [t for t in traces if t["accepted"]]
    if not chosen:
        return []
    subset = [packets[v["packet"]] for v in chosen]
    cache = {"search.json": dict(abstentions=[], logs=[[{"tested": [v["steps"][-1]]}] for v in chosen])}

    def remember(name, src, write, **data):
        require(name in ("predictions.json", "extension.json") and name not in cache, "Unexpected output")
        cache[name] = data

    hooks = dict(reader=lambda: subset, check=cache.__getitem__, pins=lambda *names: pins(*SRC), finish=remember)
    with patch.multiple(forecast206, **hooks), patch.multiple(predict208, **hooks):
        forecast206.predict(args)
        predict208.run(args)
    pred = cache["predictions.json"]
    return [dict(packet=t["packet"], wave=w, detail=d, extension=e) for t, w, d, e in zip(
        chosen, pred["rows"]["fixed"], pred["details"], cache["extension.json"]["rows"], strict=True)]


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    committed("search", "predictions", "extension")
    src = pins(*SRC)
    packets = check("eleven.json")["packets"]
    plan = check("search.json")
    missing = [i for i, r in enumerate(check("predictions.json")["rows"]["fixed"]) if r["abstained"]]
    require(missing == plan["abstentions"] == [3, 21, 28], "Changed blind eligibility")
    trace = blind_map(lambda _: follow(packets, plan), [None], args)[0]
    rows = extend(packets, trace, args)
    finish("retry.json", src, args.write, trace=trace, rows=rows,
           scope="Secondary predictions using additional local searches on the original abstentions only.")


if __name__ == "__main__":
    run(options(__doc__))
