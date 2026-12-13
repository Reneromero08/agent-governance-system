"""Seal all downstream choices, then verify the actual restored phase measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import sys
import numpy as np

from prior_menus import check,ident,inspect,release,start,tests
from remember_policy import PLAN,cli,load,parent,reopen,save,seal
from measure_value import observe_trial
from growth import ancestor
from check_share import history
from bound_value import counts,decisions


def choose(ob,states):
    state = start()[1]
    votes = (ob.extra&state[1]).bit_count()
    return dict({a:release(ob,m,True) for a,m in states.items()},
                original=ob.fixed[4],majority=int(2*votes>state[1].bit_count()))


def readers(pin):
    packet,native = reopen(pin)
    results = packet["results"]
    states = dict(native=native,retained=start()[1])
    for kind in results:
        for key in ("selected","random"):
            states[kind+"_"+key] = (0,results[kind][key]["left"])
    return packet,states


def plan(write,pin):
    _,states = readers(pin)
    rows = [dict(level=k,world=ident(vars(w)),choice=choose(inspect(w),states)) for k,w in tests()]
    check(len({r["world"] for r in rows})==len(rows)==624,"Wrong transfer set")
    save("plans.holo",seal(PLAN,dict(parent=pin,rows=rows)),write)


def independent(w,states):
    _,votes = decisions(counts(w),{},parent()["expressions"])
    result = {}
    for a,(_,mask) in states.items():
        possible = {int(x) for i,x in votes.items() if mask>>i&1}
        result[a] = next(iter(possible)) if len(possible)==1 else -1
    return result


def evaluate(write,pin):
    jobs = load("plans.holo",PLAN,pin)
    body,states = readers(jobs["parent"])
    groups = [[] for _ in range(12)]
    for (level,w),row in zip(tests(),jobs["rows"],strict=True):
        check(row["level"]==level and row["world"]==ident(vars(w)),"Device drift")
        choice = row["choice"]
        check(choice==choose(inspect(w),states) and
              all(choice[a]==x for a,x in independent(w,states).items()),"Deployment change")
        report = observe_trial(w,pin,True)
        check(report["feasible"]==int(level<9),"Wrong control")
        actions = dict(choice,direct=report["direct"])
        completed = {a:int(d!=-1 and report["won"][d]) for a,d in actions.items()}
        completed["exact"] = report["feasible"]
        bad = {a:int(d!=-1 and not report["won"][d]) for a,d in actions.items()}
        if level>=9:
            check(not any(completed.values()),"Impossible release")
        groups[level].append(dict(evidence=report,completed=completed,failed=bad))
    summary = []
    for level,items in enumerate(groups):
        good = {a:sum(r["completed"][a] for r in items) for a in items[0]["completed"]}
        failed = {a:sum(r["failed"][a] for r in items) for a in items[0]["failed"]}
        stats = dict(completed=good,failed=failed)
        if level<9:
            delta = np.array([q["completed"]["native"]-q["completed"]["retained"] for q in items])
            draws = np.random.default_rng(835000000+level).choice(delta,(10000,64)).mean(axis=1)
            ci = np.quantile(draws,[.025,.975]).tolist()
            requirement = (not (delta<0).any() if level<3 else delta.mean()>=.1 and ci[0]>0)
            stats.update(gain=float(delta.mean()),ci=ci,wins=int((delta>0).sum()),
                         losses=int((delta<0).sum()),passed=bool(requirement and not failed["native"]))
        else:
            stats.update(correct_refusals=len(items)-good["native"],passed=True)
        print(level,good,stats["passed"],flush=True)
        summary.append(stats)
    old = history(dict(ancestor()[0],weights=body["weights"]))
    save("scores.json",dict(pin=pin,summary=summary,groups=groups,retention=old,
                            passed=all(s["passed"] for s in summary)),write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    {"plan":plan,"audit":evaluate}[phase](*cli(1))
