"""Score paired gains and forecast calibration without treating repeated graph requests as independent.

FRAME: readout
OFF-FRAME: independent evaluation of previously sealed minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from collections import Counter,defaultdict
from random import Random
from statistics import mean

from forge import check

ARMS = ("old","learned","half","random","scratch","sparse")
INDEPENDENT = {"rank","nullity","generated","bounded"}


def comparison(cases,budget):
    rows = [(q["plans"][str(budget)],t) for q,t in cases]
    out = dict(n=len(rows),minimum=sum(t["minimum"] for _,t in rows),
               inherited=sum(t["initial"] for _,t in rows))
    for name in ARMS:
        done,paid,calls,peak = 0,0,0,0
        for row,t in rows:
            arm = row["arms"][name]
            done += int(arm["mask"] is not None)
            calls += arm["visits"]
            paid += t["initial"] if arm["mask"] is None else arm["mask"].bit_count()
            peak = max(peak,arm["peak"])
        out[name] = dict(done=done,paid=paid,visits=calls,slots=peak)
    for name in ("old","half"):
        delta = [int(r["arms"]["learned"]["mask"] is not None)
                 -int(r["arms"][name]["mask"] is not None) for r,_ in rows]
        out["vs_"+name] = dict(wins=delta.count(1),losses=delta.count(-1),gain=mean(delta))
    return out


def interval(cases,control):
    deltas = []
    for row,t in cases:
        arms = row["plans"]["65536"]["arms"]
        deltas.append(int(arms["learned"]["mask"] is not None)-int(arms[control]["mask"] is not None))
    rng = Random(2019535)
    n = len(deltas)
    sampling = sorted(sum(rng.choices(deltas,k=n))/n for _ in range(10000))
    return [sampling[249],sampling[9749]]


def reliability(cases):
    errors = []
    constant = []
    bins = defaultdict(list)
    for row,t in cases:
        record = row["plans"]["65536"]
        p,q,category = record["estimate"]
        y = int(record["arms"]["learned"]["mask"] is not None)
        check(0<=p<=1 and 0<=q<=1,"Not a probability")
        errors.append((p-y)**2)
        constant.append((q-y)**2)
        bins[category].append((y,p))
    return dict(brier=mean(errors),constant=mean(constant),
                bins={k:[len(vals),mean(y for y,_ in vals),mean(p for _,p in vals)]
                      for k,vals in bins.items()})


def summaries(groups):
    independent = []
    result = {}
    named = defaultdict(list)
    for cohort,cases in enumerate(groups):
        fresh = [(x,y) for x,y in cases if y["group"] in INDEPENDENT]
        for row,t in cases:
            if t["group"] not in INDEPENDENT:
                named[t["group"]].append((row,t))
        check(len(fresh)==72,"Lost a test")
        independent.extend(fresh)
        result["cohort"+str(cohort)] = comparison(fresh,65536)
    all_cases = groups[0]+groups[1]
    result["curves"] = {str(b):comparison(independent,b) for b in (4096,16384,65536)}
    result["by_type"] = {k:comparison([(x,y) for x,y in independent if y["group"]==k],65536)
                         for k in sorted(INDEPENDENT)}
    result["intervals"] = {name:interval(independent,name) for name in ("old","half")}
    result["named"] = {k:comparison(g,65536) for k,g in named.items()}
    result["calibration"] = reliability(independent)
    result["all"] = comparison(all_cases,65536)
    result["useful"] = bool(result["curves"]["65536"]["vs_old"]["gain"]>=.05 and
                result["all"]["vs_old"]["losses"]==0 and
                all(result["cohort"+str(i)]["vs_old"]["gain"]>0 for i in (0,1)))
    return result
