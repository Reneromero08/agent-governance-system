"""Bind all candidate circuits before trying either continuation and selecting a procedure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from reader_bank import PARENT,Search,check,ident,plan,programs,realize
from new_panels import development,panel
from measure_value import observe_trial
from ceiling import analyze


def execute(w,p,pin):
    z,compilation = realize(w,p,True)
    if z is None:
        return dict(direction=None,compiled=compilation)
    trial = observe_trial(z,pin)
    won = trial["won"]
    check(won==analyze(z)(list(range(len(z.decks))))[1],"Independent deployment mismatch")
    return dict(direction=won.index(1) if sum(won)==1 else None,outcome=trial,compiled=compilation)


def performance(pair,p):
    done = wrong = failed = 0
    for r in pair:
        d = r["direction"]
        if d is not None:
            done += int(d==p["anchor"])
            wrong += int(d!=p["anchor"])
        failed += int("outcome" in r and (d is None or d!=p["anchor"]))
    return int(done==2),wrong,failed


def learn():
    cases = []
    for seed,kind,n in development():
        w = panel(seed,kind,n,0)
        selector = Search(w)
        choices = [selector.parent()]+[selector.try_program(p) for p in programs()]
        cases.append(dict(seed=seed,source=ident(vars(w)),products=selector.table,
                          choices=choices,observations={}))
    lock = ident([r["choices"] for r in cases])
    def measure(row,choice,worlds):
        key = ident(plan(choice))
        if key not in row["observations"]:
            row["observations"][key] = [execute(w,choice,PARENT) for w in worlds]
        return performance(row["observations"][key],choice)
    parents = []
    for (seed,kind,n),row in zip(development(),cases,strict=True):
        worlds = [panel(seed,kind,n,i) for i in (1,2)]
        row["targets"] = [ident(vars(z)) for z in worlds]
        parents.append(measure(row,row["choices"][0],worlds))
    trigger = sum(1-g for g,_,_ in parents)
    check(trigger>=2,"No evidence for a revision")
    for (seed,kind,n),row in zip(development(),cases,strict=True):
        worlds = [panel(seed,kind,n,i) for i in (1,2)]
        row["results"] = [measure(row,p,worlds) for p in row["choices"]]
    check(ident([r["choices"] for r in cases])==lock,"Training commitment drift")
    totals = [[sum(v) for v in zip(*items,strict=True)]
              for items in zip(*(row["results"] for row in cases),strict=True)]
    def score(i):
        correct,wrong,failed = totals[i+1]
        work = sum(row["choices"][i+1]["products"] for row in cases)
        _,constraints,veto = programs()[i]
        return -correct,wrong,failed,work,len(constraints),veto,i
    winner = min(range(len(programs())),key=score)
    num,bad,_ = totals[winner+1]
    return dict(accepted=num>totals[0][0] and bad==0,winner=winner,programs=programs(),
                evidence=cases,lock=lock,totals=totals,trigger=trigger)
