"""Reconstruct every one-bit payment and bootstrap by independent installation for all horizons.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from hashlib import sha256
import sys

import numpy as np

from lifetime import (HERE,check,read,restore,KIND,TEST,MODEL,BUDGET,END,LIMIT,COSTS,ORDER,
                      ident,unpack,estimate,save,history,decide)
from market import tasks,create,pins,PRICE
from raw_check import physical
from plans import INITIAL,CALIBRATION,shortlist,build

PINS = ["f4cc539cee751066bb15a40ac0c55886116da6bea52358f16f9c97ce6ac488bc",
        "168852f5f06a966ff57959866a93b7b637b8328ab6ee5ebae3715b2d8fa5037f"]


def verify_rules(prices):
    check(prices==estimate(),"Changed estimator")
    data,reader,paid = history()
    for law in prices["rules"]:
        # Scalar comparisons at all observed budgets, then both
        # endpoints of each linear piece including the final budget.
        w = law["tail"]
        observed = data[:,-1].tolist()
        slope = [a-b for a,b in zip(observed,data[:,-1-w].tolist(),strict=True)]
        check(slope==law["slopes"],"Wrong marginal return")
        for h,row in enumerate(data.T.tolist(),1):
            check(decide(law,h)==max(ORDER,key=row.__getitem__),"Bad prefix price")
        check(law["intervals"][0][0]==1 and law["intervals"][-1][1]==END and
              all(b+1==x for (_,b,_),(x,_,_) in zip(law["intervals"],law["intervals"][1:])),
              "Discontinuous budget partition")
        for a,b,i in law["intervals"]:
            for h in (max(a,LIMIT+1),b):
                if b>=h>LIMIT:
                    scores = [x*w+(h-LIMIT)*y for x,y in zip(observed,slope,strict=True)]
                    check(i==max(ORDER,key=scores.__getitem__),"Wrong extrapolation")
    return reader


def verify_case(world,row,rule):
    _,bill = physical(world)
    check(row["stamp"]==world["stamp"] and row["price"]==world["cost"]==bill["records"]+bill["probes"],
          "Wrong physical price or case")
    logs = [np.frombuffer(unpack(s),dtype=np.uint8) for s in row["logs"]]
    check(len(logs)==10 and all(len(x)==END and x.max()<130 for x in logs),"Bad order stream")
    acts,bits = np.divmod(np.stack(logs,axis=1),2)
    keys = {x:i for i,x in enumerate(set(world["rows"]))}
    maps = np.array([[(v>>a)&1 for a in range(65)] for v in keys],dtype=np.uint8)
    cases = np.fromiter((keys[x] for x in world["rows"]),dtype=int)
    check(np.array_equal(maps[cases[:,None],acts],bits),"Wrong answer")
    check(sorted(r["schedule"] for r in row["states"])==list(range(9)),"Lost candidate")
    for state in row["states"]:
        j = state["schedule"]
        cut = 390*(1,3,6)[j//3]
        stop = COSTS[j]
        arms = shortlist(bits[:cut,j].tobytes())
        check(arms==state["orders"] and acts[:cut,j].tolist()==INITIAL[:cut] and
              acts[cut:stop,j].tolist()==[arms[i] for i in CALIBRATION[:stop-cut]] and
              np.all(np.isin(acts[stop:,j],arms)),"Wrong calibration")
        fits,idx,rival = build(bits[cut:stop,j].tobytes(),tuple(rule))
        check(fits==state["models"] and (idx,rival)==(state["idx"],state["rival"]),
              "Changed learning procedure")
    hits = np.cumsum(bits,axis=0)[np.array(BUDGET)-1].tolist()
    return acts,bits,hits,bill


def evaluate_rows(stage,pin,spec,chosen):
    data = restore(stage+".holo",pin,TEST)
    jobs = tasks(stage)
    check(data["choice"]==chosen and data["source"]==pins() and data["model"]==MODEL and
          data["prices"]==PRICE and data["jobs"]==[list(t) for t in jobs] and
          data["stage"]==stage and data["inherited"]["spec"]==spec,"Broken commitments")
    paid = np.empty((END,2,len(jobs),10),dtype=np.uint8)
    records = []
    for i,(task,row) in enumerate(zip(jobs,data["histories"],strict=True)):
        world = create(task)
        acts,bits,hits,bill = verify_case(world,row,spec[0])
        paid[:,0,i] = acts
        paid[:,1,i] = bits
        records.append(dict(task=list(task),seed=world["seed"],hits=hits,price=world["cost"],
                            targets=bill["atoms"],minimum=bill["minimum_distance"]))
    check(sha256(paid.tobytes()).hexdigest()==data["pipe"],"Transcript changed")
    print("Audited",stage,END*len(jobs)*10,flush=True)
    return records,ident(data["inherited"])


def paired(raw,draws):
    ordered = np.sort(draws)
    return dict(gain=float(raw.mean()),lower=float(ordered[249]),upper=float(ordered[9749]),
                wins=int((raw>0).sum()),losses=int((raw<0).sum()))


def group(records,chosen):
    n = len(records)
    raw = np.array([r["hits"] for r in records],dtype=np.int64)
    rates = raw/np.array(BUDGET)[None,:,None]
    scores = rates.mean(axis=1)
    deploy = rates[:,np.arange(len(BUDGET)),chosen]
    actual = deploy.mean(axis=1)
    best = max(ORDER,key=lambda j:scores[:,j].mean())
    rng = np.random.default_rng(981025)
    idx = rng.integers(0,n,size=(10000,n))
    learned = actual[idx].mean(axis=1)
    fixed = scores[idx].mean(axis=1)
    comparisons = [paired(actual-scores[:,j],learned-fixed[:,j]) for j in range(10)]
    hindsight = paired(actual-scores[:,best],learned-fixed.max(axis=1))
    series = []
    for p,(h,j) in enumerate(zip(BUDGET,chosen,strict=True)):
        means = rates[:,p].mean(axis=0)
        oracle = max(ORDER,key=lambda i:means[i])
        d = deploy[:,p]-rates[:,p,1]
        series.append(dict(h=h,key=j,oracle=oracle,rates=means.tolist(),hits=raw[:,p].sum(axis=0).tolist(),
                           regret=float(means[oracle]-means[j]),vs_inherited=paired(d,d[idx].mean(axis=1))))
    return dict(n=n,learned=float(actual.mean()),fixed=scores.mean(axis=0).tolist(),best=best,
                comparisons=comparisons,vs_best=hindsight,series=series,
                visits=sum(r["price"] for r in records)*END)


def evaluate():
    price = restore("prices.holo",PRICE,KIND)
    spec = verify_rules(price)
    chosen = [decide(price["rules"][0],h) for h in BUDGET]
    a,r0 = evaluate_rows("first",PINS[0],spec,chosen)
    b,r1 = evaluate_rows("second",PINS[1],spec,chosen)
    check(r0==r1 and len(set(x["seed"] for x in a+b))==40,"Nonindependent or different recovery")
    stable = [v for v in a+b if v["task"][2]=="steady"]
    controls = [v for v in a+b if v["task"][2]=="redraw"]
    check(len(stable)==32 and len(controls)==8,"Unexpected sample")
    groups = dict(stable=group(stable,chosen),redraw=group(controls,chosen))
    for j,key in ((0,"first"),(0,"second"),(1,"binary"),(1,"graph")):
        groups[key] = group([r for r in stable if r["task"][j]==key],chosen)
    main = groups["stable"]
    base = main["comparisons"][1]
    useful = (base["gain"]>=.02 and base["lower"]>0 and
              all(groups[s]["comparisons"][1]["gain"]>0 for s in ("first","second")))
    return dict(results=groups,choice=chosen,records=a+b,inputs=PINS,model=MODEL,prices=PRICE,
                useful=useful,vs_all=main["vs_best"]["lower"]>0,
                long_gain=main["series"][-1]["vs_inherited"]["gain"])


def run(mode):
    result = evaluate()
    save("scores.json",mode,result)
    r = result["results"]["stable"]
    print("Mean",r["learned"],"vs inherited",r["comparisons"][1])
    print("vs best",r["best"],r["vs_best"])
    print("Last",r["series"][-1]["vs_inherited"])
    return result


if __name__=="__main__":
    run(*sys.argv[1:])
