"""Paired inference over installations with full accounting for the observations spent learning.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
from collections import Counter
from random import Random
from statistics import mean
import sys

from apparatus import HERE,LIMIT,TEST,START,check,save
from ledger import pack
from observe_results import inspect_cohorts,NAMES,FORECAST,POLICY


def interval(rows,other,key,n):
    diff = [(z["results"]["learner"][key]-z["results"][other][key])/n for z in rows]
    rng = Random(647201)
    boot = sorted(sum(rng.choices(diff,k=len(rows)))/len(rows) for _ in range(10000))
    return dict(gain=mean(diff),lower=boot[249],upper=boot[9749],
                wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff))


def summarize(rows,paired=False):
    out = dict(n=len(rows),uses_history=sum(r["states"]>1 for r in rows),
               right_number=sum(r["states"]==r["sources"] for r in rows),
               inferred=dict(Counter(str(r["states"]) for r in rows)),
               choices=sum(r["choices"] for r in rows),
               changes=sum(r["changes"] for r in rows),
               oracle=mean(r["oracle"]/TEST for r in rows),
               shortlist=mean(r["shortlist"]/TEST for r in rows),
               charge=sum((r["bill"]["records"]+r["bill"]["probes"])*LIMIT for r in rows))
    for label in NAMES:
        data = [r["results"][label] for r in rows]
        out[label] = dict(hits=sum(r["hits"] for r in data),
                        total=sum(r["total"] for r in data),
                        after=mean(r["hits"]/TEST for r in data),
                        whole=mean(r["total"]/LIMIT for r in data),
                        early=mean(2*r["early"]/TEST for r in data),
                        late=mean(2*r["late"]/TEST for r in data),
                        expected=mean(r["expected"]/TEST for r in data))
        if label in FORECAST:
            for metric in ("brier","rate_error"):
                out[label][metric] = mean(v[metric] for v in data)
        if paired and label!="learner":
            out[label]["paired"] = interval(rows,label,"hits",TEST)
            out[label]["full_pair"] = interval(rows,label,"total",LIMIT)
    return out


def aggregate(rows):
    populations = {k:[r for r in rows if r["clock"]==k] for k in
                   ("stable","redraw","shock","blind")}
    stable = populations["stable"]
    check([len(v) for v in populations.values()]==[48,16,8,8],"Lost control")
    report = {k:summarize(v,paired=(k=="stable")) for k,v in populations.items()}
    report["cohorts"] = [summarize([r for r in stable if r["cohort"]==c]) for c in (0,1)]
    report["domains"] = {d:summarize([r for r in stable if r["group"]==d])
                         for d in ("binary","network")}
    report["all"] = summarize(rows)
    pair = report["stable"]["static"]["paired"]
    report["useful"] = (pair["gain"]>=.05 and pair["lower"]>0 and
            all(z["learner"]["hits"]>z["static"]["hits"] for z in report["cohorts"]))
    return report


def main(mode,first,second):
    rows = inspect_cohorts(first,second)
    summary = aggregate(rows)
    result = dict(model=POLICY,inputs=[first,second],summary=summary,installations=rows)
    save("scores.json",mode,pack(result)+b"\n")
    primary = summary["stable"]
    print("Useful",summary["useful"],"History",primary["uses_history"])
    for label in NAMES:
        print(label,round(primary[label]["after"],6),round(primary[label]["whole"],6),
              primary[label].get("paired"))


if __name__=="__main__":
    main(*sys.argv[1:])
