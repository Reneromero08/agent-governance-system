"""Select an iterator before beginning its search and seal the timed alternatives for audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import Counter
from random import Random
from runpy import run_path
import sys

from search import ROOT,check,forecast,represent,translated,tabulate,by_weight,combine
from panels import instances,system

# The inherited reader imports an earlier module called native. Keep
# this experiment's weight writer out of that module's namespace.
controller = run_path(str(ROOT/"native.py"),run_name="price_model")
reopen,decode,sensor,digest,ident,package,open_record,save = (
    controller[k] for k in ("reopen","decode","sensor","digest","ident","package","open_record","save"))

PIN = "3320896f454fc4c7ec7dcbe4fd6b4aa9839b7f08d2a99ddce105e3398b55101c"
KIND = "compass.priced_families.v1"
BUDGET = 1<<16


def run(i,x,program,period,models):
    recipe = represent(x,program,period)
    prices = [forecast([t],recipe.dimensions) for t in models]
    choice = min(range(2),key=prices.__getitem__)
    if prices[choice]>BUDGET:
        choice = None
    coin = Random(81009+i).randrange(2)
    # Compute the ordinary fixed arms, sharing the work when an
    # arm is chosen. The controller cannot consult these outcomes.
    attempts = [f(recipe,BUDGET) for f in (translated,tabulate,by_weight)]
    for j,(cost,mask) in enumerate(attempts):
        if mask is not None:
            check(combine(recipe.responses,mask)==recipe.target,"Invalid replacement")
        if j<2:
            check(cost==min(prices[j],BUDGET) and (mask is None)==(prices[j]>BUDGET),
                  "Forecast missed the visit count")
    def arm(program):
        if program is None:
            return [0,None]
        return attempts[program]
    half = BUDGET//2
    split = [(cost,mask) for cost,mask in attempts[:2] if cost<=half and mask is not None]
    # Two iterators reserve equal budgets and return their own
    # consumed prefixes. Report the aggregate charge for the split.
    shared = [sum(min(c,half) for c,_ in attempts[:2]),min(split)[1] if split else None]
    strategies = dict(learned=arm(choice),translate=arm(0),tabulate=arm(1),
                      sparse=arm(2),coin=arm(coin),split=shared)
    return dict(source=ident(x),dimensions=recipe.dimensions,initial=recipe.incumbent,
                target=recipe.target,responses=recipe.responses,moves=recipe.moves,
                prices=prices,choice=choice,coin=coin,strategies=strategies)


def main(mode):
    weights = reopen(PIN)
    models = decode(weights)
    program = sensor.decode(weights)[-1]
    _,period = sensor.previous.decode(weights)
    print(program,period,models,flush=True)
    rows = []
    for i,task in enumerate(instances()):
        rows.append(run(i,system(i,task),program,period,models))
        if i%50==49:
            print(i+1,"sealed in memory",flush=True)
    check(len(rows)==374,"Lost settings")
    print(Counter(t["choice"] for t in rows),flush=True)
    data = dict(parent=PIN,sources={f:digest((ROOT/f).read_bytes()) for f in ("panels.py","transfer.py")},
                models=models,limit=BUDGET,rows=rows)
    raw = package(KIND,data,"carry_prices_and_complete_dependence_families")
    check(open_record(raw,digest(raw),KIND)==data,"Bad envelope")
    save("proposals.holo",raw,mode)


if __name__=="__main__":
    main(*sys.argv[1:])
