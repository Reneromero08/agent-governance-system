"""Evaluate commitments under both wirings and compute an independent unlimited bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer generative constraints on questions and identify a hidden assignment of planners
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import product
import sys

import numpy as np

from width_memory import (ARMS,ROOT,PICKS,REPLIES,MOVES,challenges,check,cli,digest,ident,load,
                          reopen,save,start)
from policy_width import trial
from port_reader import OUTCOMES,future,reply_index
from switch_width import prepare
from oracle_width import minimum
from audit_order import reference,outcome_mask,unanimous
from measure_value import observe_trial
from ceiling import analyze
from check_share import history
from growth import ancestor

SCRIPTS = {"port_reader.py":"e6f26b4dbad4c1d304c15cdfa3af6423109d48eea5099527eb523cf262c3ee90",
           "oracle_width.py":"12a997e48698d11b331d4bc2e6eb2d54c33526f031402301c63b7e64cf36b6c7"}


def belief(z,obs,stable):
    mask = start()[1][1]
    unknown = [[0,mask],[1,mask]]
    if obs is None or z is None:
        return unknown
    if sum(obs)==0:
        return []
    if sum(obs)==2:
        return unknown
    h = obs.index(1)^stable
    labels = [int(i==stable) for i in (0,1)]
    new = outcome_mask(reference(z),labels)
    return [[h,new]] if new else []


def verify_release(votes,possible):
    result = []
    for state in possible:
        out = []
        for ballot in votes:
            r = [unanimous(ballot,word) for h,word in state]
            ports = [a^h for (h,_),a in zip(state,r,strict=True) if a>=0]
            out.append(ports[0] if ports and len(ports)==len(state) and min(ports)==max(ports) else -1)
        result.append(out)
    return result


def performance(chosen,won):
    good = bad = deferred = 0
    outcomes = []
    for h,actions in enumerate(chosen):
        success = 0
        for a,label in zip(actions,won,strict=True):
            if a==-1:
                deferred += 1
            elif label[h^a]:
                good += 1
                success += 1
            else:
                bad += 1
        outcomes.append(int(success==len(won)))
    check(good+bad+deferred==4,"Incomplete evaluation")
    return dict(robust=int(all(outcomes)),orientations=outcomes,
                completed=good,wrong=bad,deferred=deferred)


def measure(w,tasks,pick,states,moves,rule,pin):
    check([ident(vars(x)) for x in tasks]==moves["targets"],"Different targets")
    reports = [observe_trial(x,pin,True) for x in tasks]
    ballots = [reference(x) for x in tasks]
    labels = [r["won"] for r in reports]
    check(sorted(labels)==[[0,1],[1,0]] and all(r["feasible"] for r in reports),
          "Expected opposing exclusive targets")
    check(moves["direct"]==[q["direct"] for q in reports] and
          moves["majority"]==[int(2*sum(x.values())>len(x)) for x in ballots],
          "Incorrect no-information baseline")
    bound = minimum(w)
    logs = {}
    scores = {}
    for arm in ARMS:
        plan = pick["picks"][arm]
        tag = ident(plan["question"])
        if tag not in logs:
            r = trial(w,plan,pin)
            z = prepare(w,plan["question"]) if plan["question"] is not None else None
            obs = None
            if z is not None:
                obs = r["result"]["won"]
                check(analyze(z)(list(range(len(z.decks))))[1]==obs,"Independent planner drift")
                check(obs[rule["stable"]]==1,"Stability prediction falsified")
                check(r["left"]==outcome_mask(reference(z),obs),"Incorrect decision update")
                if sum(obs)==1:
                    check(bound["width"] is not None and len(plan["question"]["support"])>=bound["width"],
                          "Question below minimum")
            possible = [belief(z,q,rule["stable"]) for q in OUTCOMES]
            logs[tag] = dict(evidence=r,possible=possible,
                             branches=verify_release(ballots,possible),response=obs)
        record = logs[tag]
        check(states["possible"][arm]==record["possible"] and
              moves["choices"][arm]==record["branches"],"Port commitment invalid")
        obs = record["response"]
        # Both branches were committed before opening either response.
        # No orientation argument enters the action policy.
        routes = (obs,obs[::-1]) if obs is not None else (None,None)
        decisions = [moves["choices"][arm][reply_index(reply)] for reply in routes]
        score = performance(decisions,labels)
        check(not score["robust"] or routes[0]!=routes[1],"Leaked assignment")
        scores[arm] = score
    for a in ("direct","majority"):
        scores[a+"_guess"] = performance([moves[a]]*2,labels)
    scores["known"] = performance([[v^h for v in moves["direct"]] for h in (0,1)],labels)
    return dict(seed=pick["seed"],minimum=bound,receipts=logs,results=scores,
                future=reports,width=pick["picks"]["learned"]["width"])


def summarize(level,rows):
    names = list(rows[0]["results"])
    def total(key):
        return {a:sum(q["results"][a][key] for q in rows) for a in names}
    robust,wrong,abstain = total("robust"),total("wrong"),total("deferred")
    pairs = {}
    for a in names:
        xs = np.array([q["results"]["learned"]["robust"]-q["results"][a]["robust"] for q in rows])
        resamples = np.random.default_rng(866000000+level).choice(xs,(10000,len(xs))).mean(axis=1)
        pairs[a] = dict(mean=float(xs.mean()),interval=np.quantile(resamples,[.025,.975]).tolist(),
                        wins=int((xs>0).sum()),losses=int((xs<0).sum()))
    exact = [q["minimum"]["width"] for q in rows]
    possible = sum(k is not None for k in exact)
    minimal = sum(q["width"]==k and q["results"]["learned"]["robust"]
                  for k,q in zip(exact,rows,strict=True))
    passed = not wrong["learned"]
    if level<3:
        passed &= all(pairs[a]["mean"]>=.1 and pairs[a]["interval"][0]>0 for a in ("parent","blind"))
    if level==4:
        passed &= possible==0 and abstain["learned"]==4*len(rows)
    return dict(level=level,robust=robust,wrong=wrong,deferred=abstain,completed=total("completed"),
                paired=pairs,minimum=Counter(map(str,exact)),minimal=minimal,possible=possible,
                passed=passed)


def evaluate(write,pin):
    check(all(digest((ROOT/k).read_bytes())==v for k,v in SCRIPTS.items()),"Unbound verifier")
    decisions = load("actions.holo",MOVES,pin)
    states = load("responses.holo",REPLIES,decisions["responses"])
    picks = load("questions.holo",PICKS,states["questions"])
    body,(rule,_) = reopen(picks["parent"])
    groups = [[] for _ in range(5)]
    for (level,seed,n,w),p,s,d in zip(challenges(),picks["rows"],states["rows"],
                                      decisions["rows"],strict=True):
        check(ident(vars(w))==p["source"] and p["seed"]==s["seed"]==d["seed"]==seed,
              "Broken linkage")
        groups[level].append(measure(w,future(seed,n),p,s,d,rule,pin))
        if len(groups[level])%32==0:
            summary = summarize(level,groups[level])
            print(level,len(groups[level]),summary["robust"],summary["minimal"],
                  summary["possible"],summary["minimum"],flush=True)
    check([len(g) for g in groups]==[64,64,64,32,32],"Incomplete transfer")
    results = [summarize(i,rows) for i,rows in enumerate(groups)]
    retention = history(dict(ancestor()[0],weights=body["weights"]))
    save("scores.json",dict(parent=pin,groups=groups,results=results,retention=retention,
                            passed=all(r["passed"] for r in results)),write)


if __name__=="__main__":
    evaluate(*cli(1))
