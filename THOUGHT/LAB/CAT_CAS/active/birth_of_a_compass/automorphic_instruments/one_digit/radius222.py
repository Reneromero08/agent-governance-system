"""Retain the original open question and score its first enlarged radius independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh radius222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from unittest.mock import patch

from band222 import route, prior, options, require
import reach218 as reach


def levels(job):
    s,policy,prior = job
    i = s["packet"]
    require(prior==reach.forecast(s,policy),"Forecast drift")
    if s["abstained"]:
        return dict(packet=i,abstained=True,first=[],violations=[])
    guide = s["forecasts"]["primary"]
    r = list(map(Q,policy["disks"]["radii"]))
    outcomes,first,violations = {},[],[]
    for p,x,aff in reach.prefixes(s["fit"]["weights"]):
        k = str(p)
        before = prior["menu"][k]["status"]
        # An original open endpoint is still eligible at its first stress level.
        states = {}
        for level in LEVELS:
            small,big = (reach.inputs(aff,[guide],[reach.T+sign*(1+reach.T)*level*b for b in r])
                         for sign in (-1,1))
            result = reach.predict(small,big,x)
            status = result["status"]
            if status!=before and status!="open":
                violations.append([p,level,before,status])
            if status=="open" and "open" not in states.values():
                order, = requests(dict(packet=i,abstained=False,menu={k:result}))
                first.append(dict(**order,level=level,guide=result))
            states[str(level)] = status
            before = status
        outcomes[k] = states
    return dict(packet=i,abstained=False,first=first,status=outcomes,violations=violations)


if __name__=="__main__":
    args = options(__doc__)
    require(1<=args.workers<=4,"Worker limit")
    with route():
        import radius220 as base
        from radius220 import LEVELS, requests
        def save(name,src,write,**payload):
            payload["scope"] = ("First open stress level in 2,4,8,16,32 per endpoint, including any already "
                                "open at 1. The original question is separate and keeps its own replies.")
            prior.finish(name,src,write,**payload)
        with patch.multiple(base,levels=levels,finish=save,SRC=(*base.SRC,"radius222.py")):
            base.freeze(args)
