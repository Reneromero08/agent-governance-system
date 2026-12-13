"""Recompute one endpoint with only that endpoint's permitted disclosures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh decide220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json

from ask220 import ARMS, requests
from band220 import SEALED, check, committed, finish, frozen, options, pins, require, translated
from choose188 import blind_map
import reach218 as reach
from verify_shift212 import relative

SRC = ("decide220.py", "deliver220.py", "ask220.py", "requests.json", "reach.json", *reach.SRC)


def payload(order,arm,reply,case):
    i,k = order["packet"],order["p"]
    require(arm in ARMS and set(reply)=={"packet","p","matched","values"} and
            (i,k)==(reply["packet"],reply["p"]) and type(reply["matched"]) is bool, "Wrong reply")
    expected = order[arm] if reply["matched"] else []
    require([v["site"] for v in reply["values"]]==expected,"Unexpected disclosure")
    for v in reply["values"]:
        require(set(v)=={"site","targets"} and len(v["targets"])==2 and
                all(len(t)==2 for t in v["targets"]), "Incomplete target")
    s,pol = case
    require(s["packet"]==pol["packet"]==i and not s["abstained"] and not pol["abstained"], "Wrong forecast")
    return (i,k,s["fit"]["weights"],s["forecasts"]["primary"],pol["disks"]["radii"],
            reply["matched"],reply["values"])


def decide(job):
    i,k,weights,wave,radii,matched,values = job
    base = dict(packet=i,p=k,sites=[d["site"] for d in values])
    if not matched:
        return dict(**base,status="missing")
    r = list(map(Q,radii))
    values = {d["site"]:d["targets"] for d in values}
    for j,targets in values.items():
        if any(relative(t,wave[j])>r[j]**2 for t in targets):
            return dict(**base,status="invalid")
    x,aff = next((value,a) for p,value,a in reach.prefixes(weights) if p==k)
    mixed = [[values[j][h] if j in values else wave[j] for j in range(7)] for h in range(2)]
    def test(s):
        tau = reach.T
        tols = [tau if j in values else tau+s*(1+tau)*b for j,b in enumerate(r)]
        return reach.inputs(aff,mixed,tols)
    decision = reach.predict(test(-1),test(1),x)
    return dict(**base,**decision)


def run(args):
    require(1<=args.workers<=4, "Worker limit")
    committed(*SEALED)
    orders = check("requests.json")["orders"]
    require(orders==[q for r in check("reach.json")["rows"] for q in requests(r)], "Request drift")
    with translated(reach):
        cases = reach.read()
    for arm in ARMS if args.write else reversed(ARMS):
        name = "reply_"+arm+".json"
        # Check the committed reply bytes here. Only the grader should
        # follow the reply's source hashes to the undisclosed measurements.
        data = json.loads(frozen(name))
        require(data["arm"]==arm, "Crossed channels")
        jobs = [payload(o,arm,r,cases[o["packet"]]) for o,r in zip(orders,data["rows"],strict=True)]
        src = pins(*SRC,name)
        output = blind_map(decide,jobs,args)
        print(arm,Counter(o["status"] for o in output))
        finish("decisions_"+arm+".json",src,args.write,arm=arm,rows=output,
               scope="Only this endpoint's requested targets on its assigned wave. "
                     "The other sites retain the original guide and the two registered tolerances.")


if __name__=="__main__":
    run(options(__doc__))
