"""Audit the operation dictionary and score one paid diagnostic followed by one fresh task.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn from the mistakes of the ranking that selects the next sign operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import permutations,product
import sys

import numpy as np

from revision import baseline,check,compile_table,groups,ident,measure,previous,recount
from native_revision import PICKS,PLANS,cli,load,reopen,save,seal
from sign_worlds import sources
from prior_menus import compose,draw,rotation
from opportunities import possibilities
from offer_order import SIMPLE
from audit_order import future,outcome_mask,reference
from measure_value import observe_trial
from ceiling import analyze
from check_share import history
from growth import ancestor

ARMS = ("learned","random","unranked","simple","triple","full","parent","frozen")


def interpret(chosen):
    def switch(i,j,k,signs,x):
        branch = x>>i&1
        return (x>>(j if branch else k)&1)^signs[branch]
    maps = {sum(switch(i,j,k,signs,x)<<x for x in range(8))
            for i,j,k in permutations(range(3)) for signs in product((0,1),repeat=2)}
    words = {f for k in chosen for f in groups()[k]}
    def rectangle(f):
        for u,v in ((1,2),(1,4),(2,4)):
            for x in range(8):
                square = (x,x^u,x^v,x^u^v)
                if sum(f>>q&1 for q in square)%2:
                    return list(square)
        return None
    return dict(multiplexer=words=={min(v,255-v) for v in maps},
                nonlinear={str(v):rectangle(v) for v in sorted(words)})


def paid(w,row,selected,active,pin):
    old = baseline()[1]
    truth,bound = possibilities(w,selected)
    picks = row["picks"]
    check(set(picks)==set(ARMS) and bound["all"]==row["bill"]["offers"] and
          bound["learned"]==picks["learned"]["options"]==picks["random"]["options"],
          "Changed pool")
    states,hits,actions = {},{},{}
    for arm in ARMS:
        p = picks[arm]
        action = tuple(p["action"])
        if arm!="parent":
            z = compile_table(w,action)
            votes = recount(z,(old if arm=="frozen" else active)+[SIMPLE])
            check(sum(votes[:-1])==p["votes"] and votes[-1]==p["simple"],"Scoring mismatch")
            if arm in ("learned","frozen","unranked","simple"):
                check(action[0] in selected,"Unlearned operation")
        else:
            i,j,r = action
            z = rotation(compose(w,i,j),r)
        if action not in actions:
            receipt = measure(w,p,pin)
            won = receipt["outcome"]["won"]
            check(analyze(z)(list(range(len(z.decks))))[1]==won and
                  outcome_mask(reference(z),won)==receipt["remaining"],"Incorrect diagnosis")
            if arm!="parent":
                check(truth[action]==receipt["success"],"Wrong opportunity classification")
            actions[action] = receipt
        states[arm] = actions[action]["remaining"]
        hits[arm] = actions[action]["success"]
    return dict(trials=list(actions.values()),states=states,hits=hits,ceiling=bound)


def test(write,pin):
    packet = load("picks.holo",PICKS,pin)
    _,(selected,active) = reopen(packet["reader"])
    decode = interpret(selected)
    logs = []
    for (level,seed,w),row in zip(sources(),packet["rows"],strict=True):
        check(row["seed"]==seed and row["level"]==level and row["source"]==ident(vars(w)),
              "Different calibration")
        log = paid(w,row,selected,active,pin)
        x = draw(2,seed+2000000)
        decisions = future(x,log["states"])
        logs.append(dict(level=level,seed=seed,world=ident(vars(x)),choices=decisions,**log))
        if len(logs)%64==0:
            group = logs[-64:]
            print("Level",level,{a:sum(r["hits"][a] for r in group) for a in ARMS},
                  "eligible",sum(r["ceiling"]["within"]>0 for r in group),
                  "any",sum(r["ceiling"]["best"]>0 for r in group),flush=True)
    check(len(logs)==len({r["world"] for r in logs})==320,"Repeated deployment")
    save("plans.holo",seal(PLANS,dict(picks=pin,rows=logs,meaning=decode)),write)


def totals(level,rows):
    n = len(rows)
    check(n==64,"Wrong sample")
    arms = list(rows[0]["good"])
    wins = {a:sum(r["hits"][a] for r in rows) for a in ARMS}
    good = {a:sum(r["good"][a] for r in rows) for a in arms}
    error = {a:sum(r["bad"][a] for r in rows) for a in arms}
    paired = {}
    for a in ARMS[1:]:
        x = np.array([r["hits"]["learned"]-r["hits"][a] for r in rows])
        draws = np.random.default_rng(858000000+level).choice(x,(10000,n)).mean(axis=1)
        paired[a] = dict(mean=float(x.mean()),interval=np.quantile(draws,[.025,.975]).tolist(),
                         wins=int((x>0).sum()),losses=int((x<0).sum()))
    base = paired["random"]
    passed = bool(base["mean"]>=.1 and base["interval"][0]>0 and not error["learned"])
    return dict(hits=wins,good=good,error=error,deferred={a:n-good[a]-error[a] for a in arms},
                possible=sum(r["upper"] for r in rows),within=sum(r["within"] for r in rows),
                differences=paired,primary=bool(level<4),passed=passed)


def audit(write,pin):
    packet = load("plans.holo",PLANS,pin)
    bound = load("picks.holo",PICKS,packet["picks"])
    body,(selected,active) = reopen(bound["reader"])
    check(ident(interpret(selected))==ident(packet["meaning"]),"Different semantics")
    groups = [[] for _ in range(5)]
    for (level,seed,_),row in zip(sources(),packet["rows"],strict=True):
        w = draw(2,seed+2000000)
        check(row["seed"]==seed and row["level"]==level and row["world"]==ident(vars(w))
              and row["choices"]==future(w,row["states"]),"Deployment drift")
        result = observe_trial(w,pin,True)
        check(result["feasible"]==1,"Broken target")
        actions = dict(row["choices"],direct=result["direct"])
        good = {a:int(k!=-1 and result["won"][k]) for a,k in actions.items()}
        bad = {a:int(k!=-1 and not result["won"][k]) for a,k in actions.items()}
        good["exact"],bad["exact"] = result["feasible"],0
        groups[level].append(dict(hits=row["hits"],good=good,bad=bad,evidence=result,
                                  upper=int(row["ceiling"]["best"]>0),
                                  within=int(row["ceiling"]["within"]>0)))
    results = [totals(i,x) for i,x in enumerate(groups)]
    for i,r in enumerate(results):
        print(i,r["good"],r["differences"]["random"],r["passed"],flush=True)
    past = history(dict(ancestor()[0],weights=body["weights"]))
    passed = all(r["passed"] for r in results if r["primary"])
    save("scores.json",dict(source=pin,results=results,groups=groups,retention=past,
                            passed=passed and not any(r["error"]["learned"] for r in results)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"measure":test,"audit":audit}[mode](*cli(1))
