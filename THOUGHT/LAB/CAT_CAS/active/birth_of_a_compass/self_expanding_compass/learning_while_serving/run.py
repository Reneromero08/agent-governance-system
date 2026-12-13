"""Pilot ordinary price feedback with an unknown zero and no extra purchases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service
"""
from collections import Counter
from random import Random
import sys

import numpy as np

from service_stream import PARENT,ROOT,check,ident,model,predict,propose,reopen,stream,triple
from audit_extension import TreeMeter
from score_probes import observe
from geometry import digest,envelope,open_record,pack,transition

KIND = "compass.passive_placement.v1"
SEED = 941030000
MODES = ("stay","greedy","ties","known","preview")


def serve(mode,tables,actual,meter,seed):
    n = meter.n
    rng = Random(f"paid/{seed}/{mode}")
    known = mode=="known"
    reference = [meter.reference]*n if known else [None]*n
    anchor = np.zeros(n,dtype=np.int64) if known else None
    groups = [np.arange(n)]
    history,receipts,stats = [],[],[]
    for t,(table,truth) in enumerate(zip(tables,actual,strict=True)):
        next_groups = []
        row = []
        counters = Counter(regret=0,certified=0,optimal=0,complete=0,size=0)
        future = tables[t+1] if mode=="preview" and t+1<len(tables) else None
        for live in groups:
            k,deltas,cert = propose(mode,live,table,anchor,future)
            decisions = {}
            for s,z in zip(live.tolist(),deltas.tolist(),strict=True):
                raw,receipt = observe(truth[s^k],rng.getrandbits(64))
                if not t and not known:
                    reference[s] = raw
                seen = raw-reference[s]
                check(z==seen,"Unpredicted reading")
                decisions.setdefault(seen,[]).append(s)
                loss = raw-min(truth)
                check(loss>=0 and not (cert and loss),"False price certificate")
                counters.update(regret=loss,optimal=int(loss==0),certified=int(cert))
                receipts.append((t,s,k,raw,receipt))
            check(cert==all(truth[s^k]==min(truth) for s in live.tolist()),"Certificate mismatch")
            for value,cell in sorted(decisions.items()):
                # The branch is computed from the received observation
                # and the predictions. The origin stays inside the test.
                branch = live[deltas==value]
                check(cell==branch.tolist() and all(set(meter.class_for[s])<=set(cell) for s in cell),
                      "Lost a possible placement")
                next_groups.append(branch)
                counters.update(size=len(cell)**2,complete=len(cell)*int(cell==meter.class_for[cell[0]]))
            row.append([live.tolist(),k,cert,sorted(decisions)])
            if not t and not known:
                check(len(groups)==1,"Leaked a first reading")
                anchor = table[k]
        groups = next_groups
        check(sorted(j for cell in groups for j in cell)==list(range(n)),"Bad population")
        stats.append(dict(counters))
        history.append(row)
    check(len(receipts)==n*len(tables),"Extra purchase")
    return dict(stats=stats,receipts=ident(receipts),count=len(receipts),
                history=history,final=[cell.tolist() for cell in groups])


def audit_triple(tables):
    # Independent scalar enumeration of all conditional third actions.
    p,q,r = [t[0].tolist() for t in tables[:3]]
    choices = []
    n = len(p)
    for k in range(n):
        cells = {}
        for s in range(n):
            cells.setdefault(q[k^s]-p[s],[]).append(s)
        extra = sum(min(sum(r[z^s] for s in cell) for z in range(n)) for cell in cells.values())
        choices.append(sum(p)+sum(q)+extra-n*(min(p)+min(q)+min(r)))
    return min(choices),choices.index(min(choices))


def summary(runs):
    result = {}
    for mode in MODES:
        daily = [sum(x["arms"][mode]["stats"][i]["regret"] for x in runs) for i in range(12)]
        records = [x["arms"][mode]["stats"] for x in runs]
        result[mode] = dict(regret=sum(daily),daily=daily,first_three=sum(daily[:3]),
                            certified=sum(z["certified"] for day in records for z in day),
                            optimal=sum(z["optimal"] for day in records for z in day),
                            complete=[sum(z[i]["complete"] for z in records) for i in range(12)],
                            final_size=sum(z[-1]["size"] for z in records))
    return result


def case(agent,meter,seed,affine):
    jobs = stream(seed,meter.r,affine)
    tables = predict(agent,jobs)
    actual = [meter.read(f) for kind,f in jobs]
    arms = {m:serve(m,tables,actual,meter,seed) for m in MODES}
    check(all((t[0]+meter.reference).tolist()==v for t,v in zip(tables,actual,strict=True)),
          "Wrong model")
    best = triple(tables)
    check(best==audit_triple(tables),"Incorrect preview optimum")
    for m in MODES:
        stats = arms[m]["stats"]
        if m!="known":
            check(sum(z["regret"] for z in stats[:3])>=best[0],"Impossible preview gain")
        if affine:
            check(all(z["size"]==meter.n**2 and z["regret"]==0 and
                      z["certified"]==meter.n for z in stats),"False affine learning")
    return dict(arms=arms,triple=best,seed=seed,tasks=ident(jobs))


def emit(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(raw==path.read_bytes(),"Pilot mismatch")
    print(name,digest(raw),flush=True)
    return digest(raw)


def run(write):
    _,edits = reopen(PARENT)
    agent = model(3)
    meter = TreeMeter(3)
    runs = [case(agent,meter,SEED+i,False) for i in range(16)]
    control = case(agent,meter,SEED+16,True)
    totals = summary(runs)
    exact = sum(x["triple"][0] for x in runs)
    gaps = {mode:sum(sum(z["regret"] for z in x["arms"][mode]["stats"][:3])>x["triple"][0]
                for x in runs) for mode in MODES if mode!="known"}
    print("Pilot",[(k,v["regret"],v["certified"],v["complete"][-1],v["first_three"])
                    for k,v in totals.items()],flush=True)
    print("Three-job optimum",exact,gaps,flush=True)
    data = dict(parent=PARENT,edits=edits,runs=runs,control=control)
    raw = envelope(KIND,data,[transition({},data,"carry_after_service",0)],
                   "certify only a minimum shared by every possible origin")
    pin = emit("families.holo",raw,write)
    check(ident(open_record(raw,pin,KIND))==ident(data),"Family changed")
    sources = {k:digest((ROOT/k).read_bytes()) for k in (
        "PILOT.md","run.py","service_stream.py","../extending_the_probe/audit_extension.py",
        "../extending_the_probe/bind_extension.py","../discovering_a_cost_probe/score_probes.py")}
    emit("pilot.json",pack(dict(parent=PARENT,families=pin,sources=sources,summary=totals,
                                triple=exact,gaps=gaps,affine=summary([control])))+b"\n",write)


if __name__=="__main__":
    check(sys.argv[1:] in (["record"],["check"]),"Use record or check")
    run(sys.argv[1]=="record")
