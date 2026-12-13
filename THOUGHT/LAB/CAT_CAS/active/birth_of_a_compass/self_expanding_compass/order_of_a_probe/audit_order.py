"""Verify purchased diagnostics and bind future decisions before opening task outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a lost distinction in earlier trials and learn how to expose it on new menus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations
import sys

import numpy as np

from learn_order import check,ident,parent,start
from order_weights import PICKS,PLANS,cli,load,reopen,save,seal
from offer_order import ARMS,SIMPLE,tests
from prior_menus import compose,confirm,draw,inspect,release,rotation,update
from remember_policy import classes
from measure_value import observe_trial
from bound_value import counts,decisions
from ceiling import analyze
from check_share import history
from growth import ancestor
from test_order import recount


def reference(w):
    _,votes = decisions(counts(w),{},parent()["expressions"])
    return {k:int(v) for k,v in votes.items() if start()[1][1]>>k&1}


def outcome_mask(votes,won):
    return sum(1<<i for i,v in votes.items() if won[v] or not any(won))


def unanimous(votes,word):
    viable = {v for i,v in votes.items() if word>>i&1}
    return next(iter(viable)) if len(viable)==1 else -1


def enumerate_orders(w):
    # Compare all proposed tests independently using conflicts between
    # concrete rows and direct reconstruction of the public votes.
    known = {}
    stats = Counter(offers=0,split=0,decisive=0)
    for i,j in combinations(range(len(w.decks)),2):
        z = compose(w,i,j)
        if z is None:
            continue
        votes = reference(z)
        ids = list(range(len(z.decks)))
        ref = analyze(z)
        for r in ids:
            _,won,_ = ref(ids[r:]+ids[:r])
            word = outcome_mask(votes,won)
            check(word>0,"No explanation for opportunity")
            yes = int(len(set(votes.values()))>1)
            decisive = int(yes and sum(won)==1)
            stats.update(offers=1,split=yes,decisive=decisive)
            known[i,j,r] = (won,word,decisive)
    return known,stats


def purchase(w,row,active,pin):
    state = start()[1]
    check(len(classes(state[1]))==2,"Starting condition")
    receipts,states,hits = {},{},{}
    for arm in ARMS:
        pick = row["picks"][arm]
        i,j,r = action = tuple(pick["action"])
        if action not in receipts:
            z = rotation(compose(w,i,j),r)
            tallies = recount(z,active+[SIMPLE])
            check(sum(tallies[:-1])==pick["learned"] and tallies[-1]==pick["simple"],
                  "Rank prediction changed")
            compilation = confirm(w,i,j)
            paid = observe_trial(z,pin)
            after = update(state,inspect(z),paid["won"])
            check(after[1] and after[1]==outcome_mask(reference(z),paid["won"]),
                  "Unjustified memory change")
            receipts[action] = dict(action=action,compiled=compilation,paid=paid,
                                    remaining=after[1],decisive=int(len(classes(after[1]))==1))
        record = receipts[action]
        states[arm] = record["remaining"]
        hits[arm] = record["decisive"]
    exact,bill = enumerate_orders(w)
    check(bill["offers"]==row["bill"]["rotations"] and bill["split"]==row["disagreement"],
          "Incomplete proposal set")
    for action,q in receipts.items():
        check(exact[action]==(q["paid"]["won"],q["remaining"],q["decisive"]),
              "Incorrect opportunity")
    return dict(receipts=list(receipts.values()),states=states,decisive=hits,opportunities=bill)


def future(w,states):
    prior = start()[1][1]
    obs = inspect(w)
    votes = reference(w)
    choices = {}
    for arm,mask in dict(states,unresolved=prior).items():
        choices[arm] = release(obs,(0,mask),True)
        check(choices[arm]==unanimous(votes,mask),"Different release")
    choices["majority"] = int(2*sum(votes.values())>len(votes))
    return choices


def measure(write,pin):
    bound = load("picks.holo",PICKS,pin)
    _,active = reopen(bound["reader"])
    rows = []
    for (level,seed,w),row in zip(tests(),bound["rows"],strict=True):
        check((row["level"],row["seed"],row["world"])==(level,seed,ident(vars(w))),
              "Different diagnostic source")
        result = purchase(w,row,active,pin)
        next_w = draw(2,seed+2000000)
        choices = future(next_w,result["states"])
        rows.append(dict(seed=seed,level=level,world=ident(vars(next_w)),choices=choices,**result))
        if len(rows)%64==0:
            this = rows[-64:]
            print("Trial",level,{a:sum(x["decisive"][a] for x in this) for a in ARMS},
                  "possible",sum(x["opportunities"]["decisive"]>0 for x in this),flush=True)
    check(len({r["world"] for r in rows})==len(rows)==256,"Repeated target")
    save("plans.holo",seal(PLANS,dict(picks=pin,rows=rows)),write)


def summary(level,records):
    names = list(records[0]["complete"])
    diagnostics = {a:sum(r["hits"][a] for r in records) for a in ARMS}
    good = {a:sum(r["complete"][a] for r in records) for a in names}
    wrong = {a:sum(r["wrong"][a] for r in records) for a in names}
    deferred = {a:len(records)-good[a]-wrong[a] for a in names}
    ceiling = sum(r["possible"] for r in records)
    check(len(records)==64 and max(diagnostics.values())<=ceiling,"Bad accounting")
    gains = {}
    for arm in ARMS[1:]:
        x = np.array([r["hits"]["learned"]-r["hits"][arm] for r in records])
        draws = np.random.default_rng(845000000+level).choice(x,(10000,len(records))).mean(axis=1)
        ci = np.quantile(draws,[.025,.975]).tolist()
        gains[arm] = dict(mean=float(x.mean()),ci=ci,win=int((x>0).sum()),loss=int((x<0).sum()))
    comparison = gains["inherited"]
    return dict(diagnostic=diagnostics,ceiling=ceiling,good=good,wrong=wrong,deferred=deferred,
                paired=gains,primary=bool(level<3),pass_control=bool(not wrong["learned"] and
                    comparison["mean"]>=.1 and comparison["ci"][0]>0))


def audit(write,pin):
    plan = load("plans.holo",PLANS,pin)
    bound = load("picks.holo",PICKS,plan["picks"])
    body,active = reopen(bound["reader"])
    panels = [[] for _ in range(4)]
    for (level,seed,_),row in zip(tests(),plan["rows"],strict=True):
        w = draw(2,seed+2000000)
        check(row["seed"]==seed and row["level"]==level and row["world"]==ident(vars(w))
              and row["choices"]==future(w,row["states"]),"Changed transfer")
        report = observe_trial(w,pin,True)
        check(report["feasible"]==1,"Infeasible target")
        choices = dict(row["choices"],direct=report["direct"])
        complete = {a:int(q!=-1 and report["won"][q]) for a,q in choices.items()}
        wrong = {a:int(q!=-1 and not report["won"][q]) for a,q in choices.items()}
        complete["exact"],wrong["exact"] = report["feasible"],0
        panels[level].append(dict(evidence=report,hits=row["decisive"],
                                  possible=int(row["opportunities"]["decisive"]>0),
                                  complete=complete,wrong=wrong))
    results = [summary(i,panel) for i,panel in enumerate(panels)]
    for i,r in enumerate(results):
        print(i,r["diagnostic"],r["ceiling"],r["good"],r["paired"]["inherited"],flush=True)
    old = history(dict(ancestor()[0],weights=body["weights"]))
    passed = all(r["pass_control"] for r in results if r["primary"])
    save("scores.json",dict(plan=pin,results=results,panels=panels,retention=old,
                            passed=passed and not any(r["wrong"]["learned"] for r in results)),write)


if __name__=="__main__":
    mode = sys.argv.pop(1)
    {"measure":measure,"audit":audit}[mode](*cli(1))
