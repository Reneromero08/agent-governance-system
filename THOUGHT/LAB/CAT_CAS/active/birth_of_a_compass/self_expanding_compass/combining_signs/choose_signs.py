"""Learn the useful operation groups before choosing any evaluation probe.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import sys

from sign_functions import (PIN,PREVIOUS,baseline,check,compile_table,divided,groups,ident,start)
from sign_worlds import sources
from rank_signs import Candidates
from write_signs import KIND,PICKS,cli,fit,restore,save,seal
from offer_order import propose_trial
from prior_menus import compose,confirm,draw,rotation,update
from remember_policy import classes
from measure_value import observe_trial


def measure(w,pick,key):
    action = pick["action"]
    if len(action)==3:
        i,j,r = action
        z = rotation(compose(w,i,j),r)
        trace = confirm(w,i,j)
    else:
        z,trace = compile_table(w,action,True)
    votes = divided(z)
    actual = observe_trial(z,key)
    prior = start()[1]
    left = update(prior,votes,actual["won"])[1]
    check(left and len(classes(prior[1]))==2,"Empty decision family")
    return dict(choice=pick,bill=trace,outcome=actual,remaining=left,
                success=int(len(classes(left))==1))


def learn(write):
    old,active = baseline()
    tasks = [(seed,draw(2,seed)) for seed in range(851000000,851000008)]
    past = []
    for seed,w in tasks:
        divided(w)
        proposal = propose_trial(w,seed,active)
        result = measure(w,proposal["picks"]["learned"],PIN)
        past.append(dict(seed=seed,source=ident(vars(w)),bill=proposal["bill"],paid=result))
    score = sum(p["paid"]["success"] for p in past)
    trigger = len(tasks)-score>=2
    successes = [0]*len(groups())
    if trigger:
        for row,(seed,w) in zip(past,tasks,strict=True):
            pool = Candidates(w,seed)
            picks = [pool.take(pool.family([g])) for g in range(len(groups()))]
            trials = [measure(w,pick,PIN) for pick in picks]
            for i,t in enumerate(trials):
                successes[i] += t["success"]
            row.update(inspected=pool.bill,alternatives=trials)
    selected = [i for i,s in enumerate(successes) if s==max(successes) and s>score]
    print("Earlier",score,"trigger",trigger,"groups",successes,"selected",selected,flush=True)
    weights,log = fit(selected) if selected else (old["weights"],None)
    obj = dict(parent=(PREVIOUS/"reader.holo").read_text(),native=ident(weights),
               weights=weights,fit=log,groups=groups(),selected=selected,development=past,
               state=start()[1],trigger=trigger,score=score,successes=successes)
    pin = save("operations.holo",seal(KIND,obj),write)
    restore(pin)


def bind(write,pin):
    body,selected = restore(pin)
    check(selected,"No learned update. Retain the parent and report the failure.")
    rows = []
    for level,seed,w in sources():
        divided(w)
        pool = Candidates(w,seed)
        picks = pool.choose(selected)
        check(picks["random"]["options"]==picks["learned"]["options"],"Unequal candidate limit")
        rows.append(dict(level=level,seed=seed,source=ident(vars(w)),picks=picks,bill=pool.bill))
        if len(rows)%64==0:
            print("Bound",len(rows),flush=True)
    check(len(rows)==len({r["source"] for r in rows})==320,"Repeated source")
    save("picks.holo",seal(PICKS,dict(reader=pin,rows=rows)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    if mode=="learn":
        learn(*cli(0))
    elif mode=="bind":
        bind(*cli(1))
    else:
        raise ValueError("Use learn or bind")
