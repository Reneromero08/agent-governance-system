"""Replay the interval certificate laws and an exploratory question proposal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh theory218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from itertools import product
import subprocess

from band218 import check, committed, finish, options, pins, require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary

LAWS = {"Disclosures":("hitting","forced","exactSet"),
        "IntervalQueries":("maximum","obstruction","twoSuffice","allNeeded")}
SRC = ("theory218.py","QUESTIONS218.md","questions218.py","reach218.py","reach.json",
       "questions.json","order212.py","theory194.py","verify188.py",*(k+".lean" for k in LAWS))


def proposal(guide):
    # After-the-fact policy proposal. Only the archived guide enters this function.
    require(guide["status"]=="open","Question on a closed case")
    inner,outer = guide["inner"],guide["outer"]
    if inner.get("reason")=="single":
        return [min(inner["sites"])]
    if outer["status"]!="interval" or len(outer["sites"])!=2:
        return []
    return sorted({min(side) for side in outer["sites"] if side})


def test_negative():
    # Include touching endpoints, inverted intervals and duplicates.
    values = list(product(range(3),repeat=2))
    totals = dict(yes=0,single=0,pair=0)
    for data in product(values,repeat=4):
        lo = max(x for x,y in data)
        hi = min(y for x,y in data)
        feasible = any(all(2*x<t<2*y for x,y in data) for t in (1,3))
        require(feasible==(lo<hi),"Interval test")
        if feasible:
            totals["yes"]+=1
        elif any(x>=y for x,y in data):
            totals["single"]+=1
        else:
            totals["pair"]+=1
            require(any(y<=u for _,y in data for u,_ in data),"No conflict")
    return totals


def test_positive():
    # Any proper disclosure permits a change of one omitted site.
    counts = {}
    for n in range(2,12):
        def verdict(flips):
            return flips in (0,(1<<n)-1)
        full = (1<<n)-1
        for mask in range(full):
            bit = (full^mask)&-(full^mask)
            require(not bit&mask and verdict(0)!=verdict(bit),"No separating completion")
        counts[str(n)] = full
    return counts


def run(write):
    committed("reach","questions")
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    laws = {k:proof(k,v) for k,v in LAWS.items()}
    forecast = check("reach.json")["rows"]
    costs = []
    for r in check("questions.json")["rows"]:
        if not r["valid"]:
            continue
        i,k = r["packet"],r["p"]
        f = forecast[i]["menu"][str(k)]
        ask = proposal(f)
        selected = sum(1<<j for j in ask)
        necessary = sum(1<<j for j in r["necessary"])
        complete = r["answers"][necessary]=="decided"
        if complete:
            for m,status in enumerate(r["answers"]):
                require(status==("decided" if m&necessary==necessary else "ambiguous"),"Law mismatch")
        costs.append(dict(packet=i,p=k,ask=ask,suffices=r["answers"][selected]=="decided",
                          exact=complete and selected==necessary,necessary=r["necessary"],complete=complete))
    require(engine()==before,"FormalGen drift")
    print("Costs",costs,flush=True)
    finish("theory.json",src,write,version=version,engine=before,laws=laws,costs=costs,
           obstruction=test_negative(),positive=test_positive(),
           scope="Rational open intervals in Lean. The proposal uses archived guide fields only, "
                 "but was devised after inspection of all three outcomes. No prospective credit.")


if __name__=="__main__":
    run(options(__doc__).write)
