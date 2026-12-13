"""Find the first loss of certainty in a separate, controlled reduction in guide precision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh radius220.py freeze --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json

from ask220 import ARMS, LABELS, cost, requests
from band220 import (SEALED, check, committed, finish, frozen, options, pins, preflight,
                     require, translated)
from choose188 import blind_map
from decide220 import payload, decide
from deliver220 import extract
import reach218 as reach

LEVELS = (2,4,8,16,32)
SRC = ("radius220.py","RADIUS220.md","ask220.py","decide220.py","deliver220.py","theory218.py",
       "choose188.py","reach.json","requests.json",*reach.SRC)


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
        require(before!="open","Existing unresolved endpoint")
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


def bank():
    with translated(reach):
        return reach.read()


def freeze(args):
    preflight(args.write)
    committed(*SEALED)
    src = pins(*SRC)
    jobs = [(s,p,t) for (s,p),t in zip(bank(),check("reach.json")["rows"],strict=True)]
    rows = blind_map(levels,jobs,args)
    orders = [o for row in rows for o in row["first"]]
    costs = {a:cost(orders,a) for a in ARMS}
    events = [[row["packet"],*v] for row in rows for v in row["violations"]]
    stats = {str(t):dict(Counter(v[str(t)] for r in rows if not r["abstained"] for v in r["status"].values()))
             for t in LEVELS}
    print("Stress",stats,"violations",events)
    print("Questions",len(orders),"counts",[(a,v["total"],v["unique"]) for a,v in costs.items()])
    finish("radius.json",src,args.write,rows=rows,orders=orders,costs=costs,labels=LABELS,levels=LEVELS,
           counts=stats,violations=events,scope="Supplemental. No change to the original zero requests.")


def deliver(args):
    committed("radius","direct","midpoint_matches","midpoint_fourths","waves")
    src = pins(*SRC,"radius.json","midpoint_matches.json","midpoint_fourths.json","waves.json","direct.json")
    orders = check("radius.json")["orders"]
    forms = check("waves.json")["forms"]
    pairs = check("midpoint_matches.json")["matches"]["fixed"]["pairs"]
    assignment = {j:forms[b]["index"] for b,j in pairs}
    refs = {v["index"]:v["ratios"] for v in check("direct.json")["forms"]}
    require(len(pairs)==len(assignment)==len(set(assignment.values())) and
            set(refs)=={f["index"] for f in forms},"Unexpected assignment")
    for a in ARMS if args.write else reversed(ARMS):
        out = [extract(q,a,assignment,refs) for q in (orders if args.write else reversed(orders))]
        if not args.write:
            out.reverse()
        print(a,"readings",sum(len(v["values"]) for v in out),"missing",sum(not v["matched"] for v in out))
        finish("stress_reply_"+a+".json",src,args.write,arm=a,rows=out)


def item(q,arm,reply,case):
    i,k,w,g,rs,m,v = payload(q,arm,reply,case)
    require(q["level"] in LEVELS,"Scale")
    return i,k,w,g,[str(q["level"]*Q(r)) for r in rs],m,v


def respond(args):
    committed(*SEALED,"radius")
    orders,cases = check("radius.json")["orders"],bank()
    for a in ARMS if args.write else reversed(ARMS):
        name = "stress_reply_"+a+".json"
        data = json.loads(frozen(name))
        require(data["arm"]==a,"Crossed channels")
        jobs = [item(q,a,v,cases[q["packet"]]) for q,v in zip(orders,data["rows"],strict=True)]
        src = pins(*SRC,"radius.json",name)
        out = blind_map(decide,jobs,args)
        print(a,Counter(v["status"] for v in out))
        finish("stress_decisions_"+a+".json",src,args.write,arm=a,rows=out,
               scope="First open level only, using only the replies on that specific endpoint and method.")


if __name__=="__main__":
    stages = dict(freeze=freeze,deliver=deliver,respond=respond)
    args = options(__doc__,tuple(stages))
    require(1<=args.workers<=4,"Worker limit")
    stages[args.stage](args)
