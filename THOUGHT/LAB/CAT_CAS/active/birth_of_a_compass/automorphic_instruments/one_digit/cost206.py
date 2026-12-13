"""Reconcile candidate lists, alarm rules, profile sweeps and local search costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band206 import WIDTH, CEILING, COUNT, require
from choose188 import loan
from forecast202 import alarms
import geometry200 as earlier


def candidates(row, h):
    chosen = []
    for loss, r in sorted(row["trials"]):
        if all(abs(x["global_r"]-r) >= .02 for x in chosen):
            chosen.append(dict(global_r=r, loss=loss, spacing=h))
        if len(chosen) == 8:
            break
    require(chosen == row["candidates"], "Ranking changed")
    return chosen


def reconcile(packet, sweeps, pred):
    _, receipt = loan([q/1e6 for q in packet])
    require(1 <= len(sweeps) <= 2 and len(sweeps[0]["tested"]) == 1 and
            bool(sweeps[0]["tested"][0]["alarms"]) == (len(sweeps) == 2), "Retry")
    bills = []
    for j, row in enumerate(sweeps):
        choices = candidates(row, .01 if j else .02)
        tests = row["tested"]
        require(1 <= len(tests) <= len(choices) and all(t["alarms"] for t in tests[:-1]), "Stop rule")
        for k, t in enumerate(tests):
            z = t["fit"]
            require(z["receipt"] == receipt and z["cost"] == row["cost"] and
                    all(z[u] == v for u, v in choices[k].items()) and
                    t["alarms"] == alarms(t), "Wrong candidate")
            bills.append(earlier.bill({20}, {"20": z["wide"]}, [t] if k == 0 else [], 1))
        if j and tests[-1]["alarms"]:
            require(len(tests) == len(choices), "Stopped before exhausting candidates")
    require(pred["fit"]["receipt"] == receipt and
            pred["abstained"] == bool(sweeps[-1]["tested"][-1]["alarms"]), "Forecast eligibility")
    return earlier.add(bills)


def account(plan, packets, preds):
    require(plan["abstentions"] == [i for i, p in enumerate(preds) if p["abstained"]], "Lost abstention")
    with patch.multiple(earlier, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT):
        rows = [reconcile(p, log, pred) for p, log, pred in zip(packets, plan["logs"], preds, strict=True)]
    return dict(total=earlier.add(rows), rows=rows)
