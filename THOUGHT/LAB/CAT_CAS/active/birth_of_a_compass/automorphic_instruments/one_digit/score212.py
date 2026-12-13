"""Audit the new evidence, including the cost of every failed endpoint fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score212.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band212 import WIDTH, check, committed, options, require, routed
from measure212 import FROZEN
from forecast212 import plan as working_plan
import certify_feedback208
import check_four208
import cost206
import direct208
import feedback208
import four208
import gas_gap208
import geometry200
import grade206
import grade208
import grid208
import grid_four208
import joint208
import judge208
import score208

GRID = ("base", "high", "next")
GRADES = {"geometry":grade208, "judge":judge208, "four":check_four208,
          "correction":feedback208, "optimum":certify_feedback208,
          "joint":joint208, "score":score208, "gas":gas_gap208}
SRC = ("score212.py", "measure212.py", "forecast212.py", "choose212.py",
       "edges.json", "choices.json")


def cost(plan, packets, predictions):
    # The original sweep accountant requires its own pre-retry eligibility.
    prior = [dict(p, abstained=i in plan["abstentions"]) for i, p in enumerate(predictions)]
    audit = cost206.account(plan, packets, prior)
    extra = check("edges.json")
    selected = working_plan()
    require(selected["abstentions"] == [i for i, p in enumerate(predictions) if p["abstained"]],
            "Lost alarm")
    with patch.object(geometry200, "WIDTH", WIDTH):
        for case in extra["trace"]:
            i = case["packet"]
            bills = []
            for item in case["steps"]:
                require(item["fit"]["receipt"] == prior[i]["fit"]["receipt"], "Packet changed")
                bills.append(geometry200.bill({20}, {"20":item["fit"]["wide"]}, [], 1))
            audit["rows"][i] = geometry200.add([audit["rows"][i], *bills])
    return dict(rows=audit["rows"], total=geometry200.add(audit["rows"]), before=audit["total"])


def confirm():
    for i, (pred, answer, grid) in enumerate(zip(check("choices.json")["rows"], check("feedback.json")["rows"],
                                                 check("judge.json")["rows"], strict=True)):
        require(grid["packet"] == i and grid["index"] == answer["index"] and
                (pred["correction"] if pred else {}) == answer["answers"], "Correction drift")


def run(args):
    require(1 <= args.workers <= 4, "Worker count")
    committed(*FROZEN)
    stage = args.stage
    if stage in ("score", "gas"):
        committed("waves", "matches", "fourths")
    with routed(grid208, grid_four208, direct208, four208, *GRADES.values(), extra=SRC):
        if stage in GRID:
            (grid_four208 if stage == "next" else grid208).run(args)
        elif stage == "geometry":
            with patch.object(grade206, "account", cost):
                grade208.run(args.write)
        else:
            GRADES[stage].run(args.write)
            if stage == "correction":
                confirm()


if __name__ == "__main__":
    run(options(__doc__, (*GRID,*GRADES)))
