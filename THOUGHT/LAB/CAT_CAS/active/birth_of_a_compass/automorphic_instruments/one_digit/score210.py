"""Run held-out comparisons on the committed 210 forecasts without adjusting the previous thresholds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score210.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import batch210 as extra
import grade206
import cost206
import geometry200
from band210 import WIDTH, FROZEN, check, committed, options, pins, require, routed
import check_four208
import feedback208
import gas_gap208
import grade208
import grid208
import grid_four208
import judge208
import score208
import certify_feedback208
import joint208

GRID = ("base", "high", "next")
GRADES = {"geometry": grade208, "judge": judge208, "four": check_four208,
          "correction": feedback208, "score": score208, "gas": gas_gap208,
          "optimum": certify_feedback208, "joint": joint208}


def confirm():
    choices = check("choices.json")["rows"]
    rows = check("feedback.json")["rows"]
    graded = check("extra_judge.json")["rows"]
    for j, (choice, row, tag) in enumerate(zip(choices, rows, graded, strict=True)):
        require(tag["packet"] == j and row["index"] == tag["index"], "Misaligned forecast")
        require((choice["correction"] if choice else {}) == row["answers"], "Unsigned correction drift")


def retry_cost(plan, packets, forecasts):
    # Charge all original work including every failed fit, then each new
    # local fit and derivative evaluation. The extra work adds no sweeps.
    originals = check("predictions.json")["rows"]["fixed"]
    require(forecasts == extra.union("predictions.json")["rows"]["fixed"], "Joined forecast drift")
    cost = cost206.account(plan, packets, originals)
    with patch.object(geometry200, "WIDTH", WIDTH):
        for case in check("retry.json")["trace"]:
            i = case["packet"]
            rows = [geometry200.bill({20}, {"20": s["fit"]["wide"]}, [], 1) for s in case["steps"]]
            cost["rows"][i] = geometry200.add([cost["rows"][i], *rows])
    return dict(rows=cost["rows"], total=geometry200.add(cost["rows"]))


def run(args):
    committed(*FROZEN, "retry")
    require(1 <= args.workers <= 4, "One to four workers")
    stage = args.stage
    if stage in ("score", "extra_score", "gas"):
        committed("waves", "matches", "extra_matches")
    combined = stage not in (*GRID, "geometry", "judge", "score")
    make_pins = extra.sources if combined else pins

    def sources(*names):
        return make_pins("score210.py", "choices.json", *names)

    mods = (grid208, grid_four208, *GRADES.values())
    route = extra.batch if combined else routed
    with route(*mods):
        if stage in GRID:
            mod = grid_four208 if stage == "next" else grid208
            with patch.object(mod, "pins", sources):
                mod.run(args)
            return
        mod = GRADES[stage.removeprefix("extra_")]
        with patch.object(mod, "pins", sources):
            if stage == "extra_geometry":
                with patch.object(grade206, "account", retry_cost):
                    mod.run(args.write)
            else:
                mod.run(args.write)
        if stage == "correction":
            confirm()


if __name__ == "__main__":
    run(options(__doc__, (*GRID, *GRADES, "extra_geometry", "extra_judge", "extra_score")))
