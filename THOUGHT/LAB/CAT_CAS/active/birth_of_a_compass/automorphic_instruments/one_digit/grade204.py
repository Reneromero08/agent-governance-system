"""Audit attempt costs and grade all withheld coefficients on both grids.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from unittest.mock import patch

from band204 import CEILING, COUNT, WIDTH, check, finish, options, pins, require
from compare204 import combine
from forecast202 import alarms
from forecast204 import prepare
import geometry200 as old
from grid204 import GRIDS, SIDES
from score198 import align
from weights204 import SRC, measure, summarize


def charge(plan, extra):
    def bill(t, sweep):
        require(alarms(t) == t["alarms"], "Alarm drift")
        return old.bill({20}, {"20": t["fit"]["wide"]}, [t] if sweep else [], 1)

    with patch.multiple(old, WIDTH=WIDTH, CEILING=CEILING, COUNT=COUNT):
        a = old.add([bill(t, True) for tries in plan["attempts"] for t in tries])
        other = []
        for i, z in zip(extra["ids"], extra["audit"], strict=True):
            require(z["tested"][0] == plan["attempts"][i][-1] and
                    all(t["alarms"] for t in z["tested"][:-1]) and
                    all(t["fit"]["cost"] == z["cost"] for t in z["tested"]), "Bad secondary bill")
            other.extend(bill(t, j == 0) for j, t in enumerate(z["tested"]))
    return dict(primary=a, additional=old.add(other))


def grade(packets, forms, grids, plan, forecasts):
    require(prepare(packets, plan["attempts"])[0] == plan["active"], "Active packets")
    jobs = dict(zip(plan["active"], plan["rows"], strict=True))
    return [measure(p, f, grids[f["index"]], d, jobs.get(i), t)
            for i, (p, f, d, t) in enumerate(zip(packets, forms, forecasts["details"],
                                                 forecasts["rows"]["fixed"], strict=True))]


def run(write):
    src = pins("grade204.py", "score198.py", *SRC)
    packets = check("eleven.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets, 11)
    ref = check("grids.json")
    grids = {g["index"]: g for g in ref["rows"]}
    require(len(grids) == len(ref["rows"]) == len(forms) and
            ref["grids"] == json.loads(json.dumps(GRIDS)), "Reference coverage")
    plan, forecasts, extra = (check(k+".json") for k in ("plans", "predictions", "rescue"))
    combine(forecasts, extra)
    rows = grade(packets, forms, grids, plan, forecasts)
    anchor = []
    for f, tries, pred in zip(forms, plan["attempts"], forecasts["rows"]["anchor"], strict=True):
        t = tries[-1]
        require(pred["abstained"] == bool(t["alarms"]) and
                (t["alarms"] or pred["fit"] == t["fit"]), "Anchor drift")
        w = t["fit"]["wide"]
        anchor.append(dict(index=f["index"], abstained=pred["abstained"],
                           r=w["r"]-f["second_r"], w=w["inferred"]-f["second"][36]))
    ids = extra["ids"]
    other = grade([packets[i] for i in ids], [forms[i] for i in ids], grids,
                  extra["plans"], extra["forecasts"])
    runner = list(rows)
    for i, row in zip(ids, other, strict=True):
        require(rows[i]["index"] == row["index"] and not rows[i]["second"], "Replacement")
        runner[i] = row
    faults = [t["index"] for t in rows if t["reference"]["faults"]]
    summary = {arm: {s: summarize(values, s) for s in SIDES}
               for arm, values in (("fixed", rows), ("runner", runner))}
    cost = charge(plan, extra)
    print("Reference faults", faults, "Search costs", cost)
    finish("geometry.json", src, write, rows=rows, anchor=anchor, replacements=other, results=summary,
           faults=faults, cost=cost, scope="Thresholds over all admitted states. Losses on common forecasts.")


if __name__ == "__main__":
    run(options(__doc__).write)
