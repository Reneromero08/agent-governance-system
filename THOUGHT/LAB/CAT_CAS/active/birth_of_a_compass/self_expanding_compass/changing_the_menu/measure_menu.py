"""Reconstruct every anonymous transfer independently and test the registered comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the experiment and the interpretation of a port response from archived evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
import sys

import numpy as np

from memory_menu import ROOT,PICKS,REPLIES,MOVES,check,cli,digest,ident,load,reopen,save,tests
from search_menu import ARMS,offer_id
from menu_operations import prepare,purchase
from port_reader import OUTCOMES,future,reply_index
from measure_width import belief,verify_release,performance
from check_menus import bounds
from audit_order import reference
from measure_value import observe_trial
from ceiling import analyze
from check_share import history
from growth import ancestor

SCRIPTS = {
    "conditional_menu.py":"d5233777455af1145af6eea6f113a425ff2830b5bfd9c9f83b077d491a5d09a0",
    "check_menus.py":"4db4774d0b984b3fc3ba6c2e59ac49f2375c313582d7a8000106f3e87fc2e8a4",
    "../question_width/measure_width.py":"8dcd36419a0a70a573a1be149d6d436af4b31ef991cc255506f3fe0dd5de1827",
    "../question_width/oracle_width.py":"12a997e48698d11b331d4bc2e6eb2d54c33526f031402301c63b7e64cf36b6c7",
}


def measure(w,tasks,pick,states,moves,pin):
    check([ident(vars(x)) for x in tasks]==moves["targets"],"Different targets")
    reports = [observe_trial(x,pin,True) for x in tasks]
    ballots = [reference(x) for x in tasks]
    labels = [r["won"] for r in reports]
    check(sorted(labels)==[[0,1],[1,0]] and all(r["feasible"] for r in reports),
          "Expected opposing exclusive targets")
    check(moves["direct"]==[q["direct"] for q in reports] and
          moves["majority"]==[int(2*sum(x.values())>len(x)) for x in ballots],
          "Incorrect no-information baseline")
    bound = bounds(w,pick["level"])
    logs,scores,diagnoses = {},{},{}
    check(offer_id(pick["picks"]["learned"])==offer_id(pick["picks"]["frozen"]),
          "Frozen decoder received different menu")
    for arm in ARMS:
        plan = pick["picks"][arm]
        tag = offer_id(plan)
        z,_ = prepare(w,plan)
        if tag not in logs:
            r = purchase(w,plan,pin)
            if z is not None:
                observed = r["outcome"]["won"]
                check(analyze(z)(list(range(len(z.decks))))[1]==observed,"Planner drift")
                if sum(observed)==1:
                    if plan["kind"]=="append":
                        check(bound["append"]["width"] is not None,"Impossible append")
                    else:
                        lang = {"mask":0,"multiply":1}.get(arm,2)
                        check(bound["levels"][lang]["witness"] is not None,"Impossible cut")
            logs[tag] = r
        record = logs[tag]
        obs = record["outcome"]["won"] if z is not None else None
        possible = [belief(z,q,plan["anchor"]) for q in OUTCOMES]
        check(states["possible"][arm]==possible and
              moves["choices"][arm]==verify_release(ballots,possible),"Port commitment invalid")
        routes = (obs,obs[::-1]) if obs is not None else (None,None)
        decisions = [moves["choices"][arm][reply_index(reply)] for reply in routes]
        score = performance(decisions,labels)
        check(not score["robust"] or routes[0]!=routes[1],"Leaked assignment")
        scores[arm] = score
        d = record["direction"]
        actual = possible[reply_index(obs)]
        diagnoses[arm] = dict(receipt=tag,wrong=int(d is not None and d!=plan["anchor"]),
                               correct=int(d is not None and d==plan["anchor"]),
                               empty=int(not actual),remaining=actual)
    for a in ("direct","majority"):
        scores[a+"_guess"] = performance([moves[a]]*2,labels)
    scores["known"] = performance([[v^h for v in moves["direct"]] for h in (0,1)],labels)
    return dict(seed=pick["seed"],bound=bound,receipts=logs,diagnoses=diagnoses,
                results=scores,future=reports)


def summarize(level,rows):
    names = list(rows[0]["results"])
    def total(key):
        return {a:sum(q["results"][a][key] for q in rows) for a in names}
    robust,wrong,abstain = total("robust"),total("wrong"),total("deferred")
    pairs = {}
    # The unit is a source, including both port assignments and both
    # transfer tasks. Use identical resample indices for every arm.
    samples = np.random.default_rng(878000000+level).integers(len(rows),size=(10000,len(rows)))
    for a in names:
        xs = np.array([q["results"]["learned"]["robust"]-q["results"][a]["robust"] for q in rows])
        resamples = xs[samples].mean(axis=1)
        pairs[a] = dict(mean=float(xs.mean()),interval=np.quantile(resamples,[.025,.975]).tolist(),
                        wins=int((xs>0).sum()),losses=int((xs<0).sum()))
    diagnoses = {a:{k:sum(q["diagnoses"][a][k] for q in rows)
                    for k in ("correct","wrong","empty")} for a in ARMS}
    exact = Counter(str(q["bound"]["append"]["width"]) for q in rows)
    possible = [sum(q["bound"]["levels"][i]["witness"] is not None for q in rows)
                for i in range(3)] if level!=4 else []
    passed = not wrong["learned"]
    if level<4:
        passed &= all(pairs[a]["mean"]>=.1 and pairs[a]["interval"][0]>0 for a in ("parent","frozen"))
    if level==5:
        passed &= abstain["learned"]==4*len(rows)
    return dict(level=level,robust=robust,wrong=wrong,deferred=abstain,completed=total("completed"),
                paired=pairs,diagnoses=diagnoses,append=exact,possible=possible,passed=passed)


def evaluate(write,pin):
    check(all(digest((ROOT/k).read_bytes())==v for k,v in SCRIPTS.items()),"Unbound verifier")
    decisions = load("actions.holo",MOVES,pin)
    states = load("responses.holo",REPLIES,decisions["responses"])
    picks = load("questions.holo",PICKS,states["questions"])
    body,_ = reopen(picks["parent"])
    groups = [[] for _ in range(6)]
    for (level,seed,n,w),p,s,d in zip(tests(),picks["rows"],states["rows"],
                                      decisions["rows"],strict=True):
        check(ident(vars(w))==p["source"] and p["seed"]==s["seed"]==d["seed"]==seed
              and p["level"]==level and p["n"]==n,"Broken linkage")
        groups[level].append(measure(w,future(seed,n),p,s,d,pin))
        if len(groups[level])%32==0:
            summary = summarize(level,groups[level])
            print(level,len(groups[level]),summary["robust"],summary["possible"],
                  summary["append"],summary["passed"],flush=True)
    check([len(g) for g in groups]==[64,64,64,64,32,32],"Incomplete transfer")
    results = [summarize(i,rows) for i,rows in enumerate(groups)]
    retention = history(dict(ancestor()[0],weights=body["weights"]))
    save("scores.json",dict(parent=pin,groups=groups,results=results,retention=retention,
                            passed=all(r["passed"] for r in results)),write)


if __name__=="__main__":
    evaluate(*cli(1))
