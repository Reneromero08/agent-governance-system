"""Score full sessions, isolate clock changes and compare retained and rejected edits on paired histories.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from statistics import mean
import sys

import numpy as np

from records import check,LIMIT,START,save
from receipt_audit import (load,audit_development,verify_trial,physical,generate,tasks,duration)
from trust_audit import confirm,check_gate,development,attacks

LEARNING = "978b4bd2e5e349cdca8f2588c7d585af38e43a633572512f9c0455e7c73d9214"
WEIGHTS = "568f8aa7e95e3cf84bdda9d8134c49782190eae5f28c51b90c907bfe8ba778fe"


def record(trial,plans,task,bill,spec,summary):
    world = generate(*task)
    rates,geometry = physical(world)
    check(world["cost"]==geometry["records"]+geometry["probes"],"Different price")
    logs = verify_trial(world,[trial[k] for k in plans],list(plans.values()),bill,spec)
    stage,domain,kind,i = task
    cut = world["cut"]
    split = duration(plans["proposed"][0])
    locations = world["state"]
    if kind=="blind":
        check(all(pool==world["pools"][0] for pool in world["pools"]),"Blind control changed")
    s = dict(stage=stage,domain=domain,kind=kind,index=i,cut=cut,seed=world["seed"],
             cost=world["cost"],geometry=geometry,delay=world["delay"],outcomes={})
    for (name,design),log in zip(plans.items(),logs,strict=True):
        trace = trial[name]
        actions,bits = log
        vote = check_gate(trace,design,log)
        if name in ("proposed","duration"):
            n,d = confirm(trace,design,log)
            summary["forecasts"] += n
            summary["decisions"] += d
        hist = dict(hits=trace["hits"],early=int(bits[:split].sum()),middle=int(bits[split:START].sum()),
                    late=int(bits[START:].sum()),expected=float(rates[locations,actions].sum()))
        check(hist["early"]+hist["middle"]+hist["late"]==hist["hits"],"Incomplete charge")
        if vote is not None:
            hist.update(switches=int(np.count_nonzero(np.diff(vote))),active=int(vote.sum()))
        if cut:
            # All arms finish calibration before this common comparison starts.
            phases = [START,*cut,LIMIT]
            hist.update(phase=[int(bits[a:b].sum())/(b-a) for a,b in zip(phases,phases[1:])])
            if vote is not None:
                t = duration(design[0])
                hist.update(trust=[float(vote[a-t:b-t].mean()) for a,b in zip(phases,phases[1:])])
                delays = []
                for step,stop,want in zip(cut,[cut[1],LIMIT],[0,1],strict=True):
                    same = np.flatnonzero(vote[step-t:stop-t]==want)
                    delays.append(int(same[0]) if len(same) else None)
                hist.update(delay=delays)
        s["outcomes"][name] = hist
    return s


def differences(rows,first,second,phase=None):
    def measure(name,r):
        a = r["outcomes"][name]
        return a["hits"]/LIMIT if phase is None else a["phase"][phase]

    d = np.array([measure(first,r)-measure(second,r) for r in rows])
    rng = np.random.default_rng(137885)
    boot = np.sort(d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1))
    return dict(gain=float(d.mean()),lower=float(boot[249]),upper=float(boot[9749]),
                wins=int((d>0).sum()),losses=int((d<0).sum()))


def group(rows,main):
    info = dict(n=len(rows),visits=LIMIT*sum(r["cost"] for r in rows),arms={})
    for name in rows[0]["outcomes"]:
        outcomes = [r["outcomes"][name] for r in rows]
        a = {key:sum(z[key] for z in outcomes) for key in ("hits","early","middle","late","expected")}
        a["rate"] = a["hits"]/(LIMIT*len(rows))
        a["end_rate"] = a["late"]/((LIMIT-START)*len(rows))
        a["switches"] = sum(z.get("switches",0) for z in outcomes)
        a["paired"] = differences(rows,main,name)
        if all(r["kind"]=="change" for r in rows):
            a["phase"] = [mean(z["phase"][p] for z in outcomes) for p in range(3)]
            if "trust" in outcomes[0]:
                a["trust"] = [mean(z["trust"][p] for z in outcomes) for p in range(3)]
                a["delays"] = []
                for p in range(2):
                    seen = [z["delay"][p] for z in outcomes if z["delay"][p] is not None]
                    a["delays"].append(dict(observed=len(seen),median=float(np.median(seen)) if seen else None))
        info["arms"][name] = a
    info["proposal_vs_duration"] = differences(rows,"proposed","duration")
    if all(r["kind"]=="change" for r in rows):
        info["effect_by_phase"] = [differences(rows,"proposed","duration",p) for p in range(3)]
    return info


def analyze(first,second):
    study = audit_development(LEARNING)
    train = development(LEARNING)
    tally = dict(forecasts=0,decisions=0,attacks=0)
    records = []
    retained = None
    for stage,pin in zip(["first","second"],[first,second],strict=True):
        data = load(stage,pin,WEIGHTS,study)
        check(retained is None or data["reader"]==retained,"Cold restart mismatch")
        retained = data["reader"]
        chosen = data["deployed"]
        spec = retained["spec"]
        plans = data["plans"]
        check(len(data["bills"])==1,"Duplicate evaluation")
        cases = tasks(stage)
        tally["attacks"] += attacks(data["data"][0],data["bills"][0][0],cases[0],plans,spec)
        for task,trial,bill in zip(cases,data["data"],data["bills"][0],strict=True):
            records.append(record(trial,plans,task,bill,spec,tally))
        print("Audited",stage,tally,flush=True)
    primary = [r for r in records if r["kind"] in ("steady","change")]
    check(len(primary)==72 and len(set(r["seed"] for r in records))==len(records)==88,"Sample size")
    groups = {kind:group([r for r in records if r["kind"]==kind],chosen)
              for kind in ("steady","change","blind","redraw")}
    for category,name in (("stage","first"),("stage","second"),("domain","binary"),("domain","graph")):
        groups[name] = group([r for r in primary if r[category]==name],chosen)
    groups["all"] = group(records,chosen)
    groups["primary"] = group(primary,chosen)
    contrast = groups["primary"]["arms"]["parent"]["paired"]
    success = (contrast["gain"]>=.02 and contrast["lower"]>0 and
               all(groups[name]["arms"]["parent"]["paired"]["gain"]>0 for name in ("first","second")))
    return dict(inputs=[first,second],study=study,model=WEIGHTS,training_checks=train,checks=tally,
                main=chosen,useful=success,groups=groups,records=records)


def main(mode,first,second):
    result = analyze(first,second)
    save("scores.json",mode,result)
    print("Deployment",result["main"],"useful",result["useful"])
    for name,a in result["groups"]["primary"]["arms"].items():
        print(name,round(100*a["rate"],3),a["paired"])
    return result


if __name__=="__main__":
    main(*sys.argv[1:])
