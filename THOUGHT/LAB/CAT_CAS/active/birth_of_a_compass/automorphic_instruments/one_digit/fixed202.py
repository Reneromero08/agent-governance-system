"""Repeat the chosen placement with exactly thirty kernel pairs and no candidate search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fixed202.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import numpy as np

from band202 import check, finish, options, path, pins, require
from choose188 import blind_map
from design import kernel
import forecast200
import monitor202
from predict53 import SIX, SOURCE, fit, prepare
from score198 import align


def fixed(u, r):
    require(len(u) == 29, "Twenty-nine original pairs")
    return kernel(np.r_[u, np.log(2*np.pi*47/r)+.06], r)


def forecast(args):
    src = pins("fixed202.py", "PLACEMENT202.md", *SOURCE)
    with patch.object(forecast200, "path", path):
        packets = forecast200.observations()
    bank = check("predictions.json")["details"]
    jobs = blind_map(prepare, list(zip(packets, bank, strict=True)), args)
    with patch.multiple(monitor202, TARGETS=SIX, kernel=fixed):
        rows = blind_map(fit, jobs, args)
    require(all(t["pairs"] == 30 for t in rows), "Unexpected cost")
    finish("fixed53.json", src, args.write, rows=rows, targets=SIX,
           scope="Independent execution of the fixed rule on the previous anchors. Known panel.")


def score(write):
    src = pins("fixed202.py", "placement202.py", "fixed53.json", "sites53.json", "site_score53.json",
               "eleven.json", "catalogue.json", "reference53.json", "score53.json")
    bank = check("fixed53.json")
    old = check("sites53.json")["rows"]
    truth = {q["index"]: q for q in check("reference53.json")["rows"]}
    forms = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    require(tuple(bank["targets"]) == SIX and not check("score53.json")["faults"], "Reference failure")
    rows = []
    for a, b, f in zip(bank["rows"], old, forms, strict=True):
        v, j = a["raw"][-1], f["index"]
        delta = abs(v-b["values"]["fixed_shifted"])
        errors = {k: abs(v-truth[j][k]["value"]) for k in ("first", "second")}
        rows.append(dict(index=j, delta=delta, errors=errors, correct=max(errors.values()) <= .001))
    summary = dict(n=len(rows), passed=sum(q["correct"] for q in rows),
                   maximum=max(max(q["errors"].values()) for q in rows), drift=max(q["delta"] for q in rows))
    print(summary)
    finish("fixed_score53.json", src, write, rows=rows, summary=summary)


if __name__ == "__main__":
    args = options(__doc__, ("predict", "score"))
    if args.stage == "predict":
        forecast(args)
    else:
        score(args.write)
