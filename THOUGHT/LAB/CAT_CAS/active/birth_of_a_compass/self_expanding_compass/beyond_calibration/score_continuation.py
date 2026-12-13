"""Check circuits, measure both withheld panels and score all eight conditional decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct intermediate questions and preserve alternative continuations on unseen inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
import numpy as np

from reader_bank import ARMS,ROOT,check,digest,ident,plan,realize
from bank_memory import MOVES,PICKS,cli,load,panel,reopen,save,tests
from bank_development import execute
from check_bank import audit,reconstruct,words
from port_reader import OUTCOMES,future,reply_index
from measure_width import belief,performance,verify_release
from measure_value import observe_trial
from audit_order import reference
from check_share import history
from growth import ancestor

SCRIPTS = {"before_continuation.py":"f7f52108943ff5ee74aa45b7a18a4bd4c40a14f6ffb51956080f07764e61b8e5",
           "check_bank.py":"fe12f06873db0149e3c45fd8523311b00fc9981482956998856156c2b09b2878"}


def verify(w,p):
    z,_ = realize(w,p)
    check((None if z is None else words(z))==reconstruct(w,p),"Physical partition mismatch")
    return z


def score(seed,kind,n,row,moves,pin):
    w = panel(seed,kind,n,0)
    check(seed==row["seed"]==moves["seed"] and ident(vars(w))==row["source"],"Mismatched source")
    panels = [panel(seed,kind,n,i) for i in (1,2)]
    findings = audit(seed,kind,w,panels,row)
    tasks = future(seed,n)
    check([ident(vars(t)) for t in tasks]==moves["targets"],"Target changed")
    ballots = [reference(t) for t in tasks]
    reports = [observe_trial(t,pin,True) for t in tasks]
    labels = [t["won"] for t in reports]
    check(sorted(labels)==[[0,1],[1,0]] and all(r["feasible"] for r in reports) and
          moves["direct"]==[r["direct"] for r in reports],"Opposite tasks required")
    info,results = {},{}
    for a in ARMS:
        p = row["picks"][a]
        key = ident(plan(p))
        cal = verify(w,p)
        possible = [belief(cal,resp,p["anchor"]) for resp in OUTCOMES]
        check(possible==moves["possible"][a] and
              verify_release(ballots,possible)==moves["choices"][a],"Conditional transfer drift")
        if key not in info:
            pair = []
            for z in panels:
                actual = verify(z,p)
                trial = execute(z,p,pin)
                check((actual is None)==("outcome" not in trial) and
                      (actual is None or ident(vars(actual))==trial["outcome"]["world"]),
                      "No deployment link")
                pair.append(trial)
            info[key] = pair
        costs = Counter(paid=0,completed=0,wrong=0,deferred=0,empty=0,diagnostic_errors=0,
                        bank_inputs=0,bank_checks=0,menu_inputs=0,menu_checks=0,planner=0)
        sides = []
        for r in info[key]:
            reply = None
            for name in ("bank","menu"):
                item = r["compiled"].get(name,{})
                for k in ("inputs","checks"):
                    costs[name+"_"+k] += item.get(k,0)
            if "outcome" in r:
                costs["paid"] += 1
                reply = r["outcome"]["won"]
                costs["planner"] += sum(c["queries"] for c in r["outcome"]["receipts"] if c)
                costs["diagnostic_errors"] += int(sum(reply)==1 and reply.index(1)!=p["anchor"])
            routes = [reply,reply[::-1]] if reply is not None else [None,None]
            decisions = [moves["choices"][a][reply_index(q)] for q in routes]
            measured = performance(decisions,labels)
            check(not measured["robust"] or routes[0]!=routes[1],"Guessed both assignments")
            costs["empty"] += int(not possible[reply_index(reply)])
            costs.update({k:measured[k] for k in ("completed","wrong","deferred")})
            sides.append(measured["robust"])
        check(costs["completed"]+costs["deferred"]+costs["wrong"]==8,"Lost decision")
        check(kind!=4 or p["kind"]=="append" or sum(sides)<2,"Violated counting bound")
        results[a] = dict(costs,robust=int(all(sides)),sides=sides,receipt=key)
    return dict(seed=seed,audit=findings,receipts=info,results=results,future=reports)


def summary(level,rows):
    totals = {a:Counter() for a in ARMS}
    pairs = {}
    simple = [r["results"]["learned"]["robust"] for r in rows]
    picks = np.random.default_rng(888000000+level).integers(len(rows),size=(10000,len(rows)))
    for a in ARMS:
        for r in rows:
            totals[a].update({k:v for k,v in r["results"][a].items() if type(v)==int})
        x = np.array(simple)-np.array([r["results"][a]["robust"] for r in rows])
        pairs[a] = dict(gain=float(x.mean()),wins=int((x>0).sum()),losses=int((x<0).sum()),
                        ci=np.quantile(x[picks].mean(axis=1),[.025,.975]).tolist())
    ok = not totals["learned"]["wrong"]
    if level==3:
        ok &= totals["learned"]["paid"]==0
    else:
        ok &= all(pairs[a]["gain"]>=.10 and pairs[a]["ci"][0]>0 for a in ("parent","short"))
    return dict(passed=ok,totals=totals,paired=pairs,
                raw=[sum(r["audit"]["raw"][i] for r in rows) for i in range(3)],
                dimensions=Counter(str(len(r["audit"]["space"]).bit_length()-1) for r in rows))


def evaluate(write,pin):
    check(all(digest((ROOT/name).read_bytes())==v for name,v in SCRIPTS.items()),"Auditor drift")
    decisions = load("actions.holo",MOVES,pin)
    public = load("questions.holo",PICKS,decisions["questions"])
    body,_ = reopen(public["parent"])
    groups = [[] for _ in range(4)]
    for i,((seed,kind,n),row,moves) in enumerate(zip(tests(),public["rows"],decisions["rows"],strict=True)):
        level = i//32
        group = groups[level]
        group.append(score(seed,kind,n,row,moves,pin))
        if len(group)%16==0:
            outcome = summary(level,group)
            print(level,len(group),{k:r["robust"] for k,r in outcome["totals"].items()},
                  outcome["raw"],outcome["dimensions"],outcome["passed"],flush=True)
    check([len(g) for g in groups]==[32]*4,"Missing results")
    results = [summary(level,g) for level,g in enumerate(groups)]
    retention = history(dict(ancestor()[0],weights=body["weights"]))
    save("scores.json",dict(parent=pin,groups=groups,results=results,retention=retention,
                            passed=all(s["passed"] for s in results)),write)


if __name__=="__main__":
    evaluate(*cli(1))
