"""Replay retrospectively selected message partitions with the sites frozen before scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh transfer_codes212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import sqrt

from band212 import check,finish,options,pins,require
from colors212 import PLAN
from cover210 import proof
from prove210 import le
from span212 import MODES,grade,restore,tables

SRC = ("transfer_codes212.py","span212.py","colors212.py","cover210.py","prove210.py",
       "colors.json","span.json","enclosures.json","lengths.json","order.json")


def run(write):
    src = pins(*SRC)
    data = restore()
    colors = check("colors.json")
    forecast = check("lengths.json")["report"]
    answers = forecast["answers"]
    groups,results = {},{}
    for mode in MODES:
        lo = tables(data["rows"],mode,"lower")
        plans = colors["results"][mode]["scan"][-1]["ordered"]
        require(plans==[[c,25] for c in range(19,25)] and list(PLAN)==colors["cuts"],"Coverage")
        out = [grade(lo,answers,cuts,[]) for cuts in plans]
        require(not data["reports"][mode]["excluded"] and all(len(v["rows"])==35 for v in out),"Cohort")
        for v in out:
            values = [Q(r["bound"]) for r in v["rows"]]
            groups[mode+str(v["cuts"][0])] = [le(Q(1),u) if u>=1 else le(u,Q(1),True) for u in values]
            require(v["minimum"]==sqrt(min(values)),"Inner limit")
        print(mode,[(v["cuts"],v["passed"],v["minimum"]) for v in out])
        results[mode] = out
    verified = proof(groups)
    finish("code_replay.json",src,write,results=results,comparisons=verified,
           scope="Interval-specific actions were frozen on 212 to 214. The partitions themselves were "
           "selected retrospectively using the pooled tables. Keep the original ordered failure.")


if __name__=="__main__":
    run(options(__doc__).write)
