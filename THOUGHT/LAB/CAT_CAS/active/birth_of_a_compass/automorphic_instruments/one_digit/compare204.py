"""Match the registered forecasts and a distinct runner-up arm without changing any primary answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B compare204.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band204 import ARMS as REGISTERED, check, finish, options, pins, require
import forecast194
import guard200
from rescue204 import LINKS as PREVIOUS

ARMS = (*REGISTERED, "runner")
LINKS = ("compare204.py", *PREVIOUS, "rescue.json")


def combine(main, extra):
    require(set(main["rows"]) == set(REGISTERED), "Wrong registered arms")
    q = extra["forecasts"]
    ids = [j for j, t in enumerate(main["rows"]["fixed"]) if t["abstained"]]
    require(ids == extra["ids"] and q["points"] == main["points"] and
            q["targets"] == main["targets"], "Diagnostic membership")
    runner = list(main["rows"]["fixed"])
    for j, trial, detail in zip(ids, q["rows"]["fixed"], q["details"], strict=True):
        require(runner[j]["fit"]["receipt"] == trial["fit"]["receipt"] and
                main["details"][j]["product"] == detail["product"], "Wrong packet")
        runner[j] = trial
    return dict(main, rows=dict(main["rows"], runner=runner))


def read(name):
    if name == "predictions.json":
        return combine(check(name), check("rescue.json"))
    return check(name)


def run(args):
    module = forecast194 if args.stage == "match" else guard200
    with patch.multiple(module, pins=pins, check=read, finish=finish, ARMS=ARMS, LINKS=LINKS):
        getattr(module, args.stage)(args.write)


if __name__ == "__main__":
    run(options(__doc__, ("match", "fourth")))
