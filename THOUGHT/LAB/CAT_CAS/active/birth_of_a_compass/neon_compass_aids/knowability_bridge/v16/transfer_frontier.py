"""Rebuild the no-indexed-offset solver evidence and its storage comparisons.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: validate both selection rounds, adaptive endurance, workspace, fault checks and complete packets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_frontier.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
import json
from contextlib import ExitStack

import cavity_frontier as previous
import check_live_transfer as live
import transfer_chain as chain
import transfer_time as timing
import check_transfer as tests
from check_transfer import tune,steps,stage,leaf
from transfer_build import properties,require,digest,read,HERE,z,g
from transfer_search import panel

FILES=("check_transfer_steps","transfer_search","transfer_tune","transfer_time",
       "check_transfer","transfer_guest_plan","transfer_chain")


def check_search(doc,search):
    require(doc["selected"]==search.choose(doc["training"]) and
            doc["training_summary"]==panel.stats(doc["training"]) and doc["summary"]==panel.stats(doc["held"]),
            "Search policy")
    prior=search is tune.prior
    names=set(search.KEYS)|(set() if prior else {"r2","offset"})
    require(set(doc["build"])==names,"Search methods")
    if prior:
        require(search.frontier(doc["held"])==doc["frontier"] and
                {k:properties(k) for k in search.METHODS}==doc["parameters"],"Search frontier")
    else:
        require(all(doc["build"][k+".plain"]["source"]==read("transfer_search")["build"][k]["source"]
                    for k in tune.BASE),"Changed starting source")
    seen=set()
    for label,count,seed,shapes in (("training",4,search.SEED,search.TRAIN),
                             ("held",6,search.SEED+(51 if prior else 100),search.HELD)):
        for i,(row,shape) in enumerate(zip(doc[label],shapes,strict=True)):
            n,m,a,b,_=shape
            raw=leaf.old.initial(seed+i)
            payload=panel.oracle.pack(panel.oracle.draw(seed+i,n,m,True,False),a,b)
            require(row["input"]==digest(payload+raw) and row["input"] not in seen and row["seed"]==seed+i
                    and row["answer"][1]==digest(raw) and tuple(row["shape"])==shape,"Search input")
            seen.add(row["input"])
            if label=="training" or prior:
                require(set(row["times"])==names,"Incomplete schedule")
            require(len(row["orders"])==count and all(set(o)==set(row["times"]) for o in row["orders"])
                    and all(row["orders"][k]==row["orders"][k+1][::-1] for k in range(0,count,2))
                    and all(len(v)==count and all(0<x<y for x,y in v) for v in row["times"].values()),"Orders")
    return seen


def check_panel(doc,checks):
    require(doc["mode"]==tune.selected() and doc["orders"]==timing.schedule() and
            doc["stats"]==timing.summary(doc["rows"]),"Panel")
    require(all(set(col)==set(timing.NAMES) for col in zip(*doc["orders"],strict=True)),"Position")
    old={r["packet"] for group in ("cavity_tradeoff","cavity_time","check_phase","multiplicity_time")
         for r in read(group)["rows"]}
    for i,(row,shape) in enumerate(zip(doc["rows"],timing.CASES,strict=True)):
        job,_=timing.fixture(i)
        require(row["packet"]==digest(job.pkt) and row["packet"] not in old and
                row["answers"][1]==digest(job.primary) and tuple(row["shape"])==shape and
                (not shape[-1] or row["report"]["final_unsat"]>0),"Panel input")
        require(set(row["ns"])==set(timing.NAMES) and
                all(len(v)==6 and all(x["verified"]>=x["reader"]+x["callback"] and
                    min(x["reader"],x["callback"])>0 for x in v) for v in row["ns"].values()),"Timer")
        old.add(row["packet"])
    require(all(checks["images"][k]==doc["images"][k] for k in timing.NAMES[2:]) and
            doc["images"]["r2"]==read("cavity_time")["images"]["r2"] and
            doc["images"]["offset"]==read("check_cavity")["images"]["dense"],"Reference")


def check_trace(record,checked):
    exposure=record["exposure"]
    require(len(record["rows"])==84 and record["widths"]==steps.widths() and
            exposure["initials"]==[digest(t) for t in steps.substitutions()] and
            exposure["recovered"]==165*5*7 and exposure["methods"]["offset"]["distinct"]==164,"Substitution set")
    for k in tune.prior.METHODS:
        item=exposure["methods"][k]
        require(item["distinct"]==1 and item["bytes_checked"]==165*7*(properties(k)["size"]+4),"State")
    for key,obj in checked["observed"].items():
        ref=exposure["methods"][tune.settings(key)[0]]["first"]
        require(obj["clean_state"]==ref and obj["checked"]==84,"Selected history")


def recovery(doc):
    older=read("check_cavity")
    require(doc["unchanged"]==39 and doc["rejected"]==100 and
            all(doc[k]==older[k] for k in ("bad","cubes","direct")) and
            doc["packets"]==older["packets"]+[r["packet"] for r in read("transfer_time")["rows"]],"Cases")
    negative=0
    for key,record in doc["recovery"].items():
        require(record["image"]["source"]==digest(stage.source(key).encode()),"Stage image")
        for row,parent in zip(record["rows"],older["recovery"]["rows"],strict=True):
            require(all(row[k]==parent[k] for k in ("packet","code","answer","prior")) and
                    [f["kind"] for f in row["failures"]]==[f["kind"] for f in parent["failures"]]+["transient"] and
                    all(f["flags"]==(6 if f["kind"]=="inverse" else 2) and not f["commits"] and f["reject_ns"]>0
                        for f in row["failures"]),"Rollback")
            negative+=len(row["failures"])+len(row["prior"])
    require(len(doc["recovery"])==3 and negative==147,"Recovery count")
    return negative


def memory(guest,checks):
    require(guest["plans"]==checks["plans"]=={k:list(v) for k,v in tests.candidates().items()} and
            guest["registry"]==read("cavity_guest_plan")["registry"] and guest["bad"]==checks["bad"]
            and len(guest["pairs"])==28,"Guest coverage")
    out={}
    for name,(plan,key) in checks["plans"].items():
        obj=guest["layouts"][name]
        require(obj["source"]==digest(tune.source(plan,key).encode()) and
                checks["images"][name]["source"]==digest(tune.source(plan,key,True).encode()) and
                obj["symbols"]["tr_body"]==4 and sum(obj["symbols"].values())==obj["static_bytes"] and
                read("cavity_guest_plan")["layouts"][plan]["static_bytes"]-obj["static_bytes"]==40956,"Layout")
        out[name]=dict(arena=tune.size(key),phase_bank=obj["symbols"]["v16_store"],
                       legacy=obj["static_bytes"],max_frame=max(obj["frames"].values()),
                       reduction_from_r2=1-obj["static_bytes"]/18425908)
    return out


def endurance(data):
    prior=read("cavity_chain")
    for label,key in tune.selected().items():
        item=data["variants"][label]
        require(item["key"]==key and item["image"]["source"]==digest(chain.source(key).encode()) and
                all(item[k]==prior[k] for k in ("calls","stages","sweeps","live","offsets","seed",
                    "matched_samples","changes","state","trace","tape")),"Chain")
    return prior["trace"]


def probes():
    driver=live.runner
    pins=driver.pins()
    answers=[]
    with ExitStack() as stack:
        for layout in ("packed","prefix"):
            runner=tune.Candidate(stack,*pins["plans"][layout])
            require(runner.info==pins["images"][layout],"Runner")
            out=[]
            for code in stage.cg.CODES:
                for job in (driver.cube(code),driver.job_for(b"p cnf 4 1\n1 -2 4 0\n",code)):
                    result,_=runner.invoke(job)
                    msg=json.loads(result[0].splitlines()[1])
                    raw=driver.envelope(job,msg)
                    info=driver.check(job,raw)
                    out.append([code,digest(job.pkt),digest(raw),info["violations"]])
            require(out==read("cavity_frontier")["runner"],"Changed CLI envelope")
            answers.append([layout,len(out)])
    return answers


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if not k.endswith("_ns") and
                k not in ("max_rss_kib","ns","stats")}
    if isinstance(obj,(list,tuple)):
        return [stable(v) for v in obj]
    return obj


def report(full=False,retime=False):
    require(__debug__ and previous.report()==read("cavity_frontier"),"Previous chain")
    docs=list(map(read,FILES))
    for doc in docs:
        for name,sha in doc["sources"].items():
            z.build.pin(HERE/name,sha)
    obs,raw,tuned,timing_doc,checked,guest,million=docs
    check_trace(obs,checked)
    require(not check_search(raw,tune.prior)&check_search(tuned,tune),"Reused input")
    check_panel(timing_doc,checked)
    failures=recovery(checked)
    space=memory(guest,checked)
    trace=endurance(million)
    if full:
        require(stable(steps.run())==stable(obs),"Observation replay")
        require(stable(tests.run())==stable(checked),"Packet replay")
        require(live.preflight()==guest,"Guest replay")
        require(stable(chain.run())==stable(million),"Endurance replay")
    if retime:
        for mod,reference in ((tune.prior,raw),(tune,tuned)):
            repeat=mod.run()
            for split in ("training","held"):
                rows=lambda doc:[(r["input"],r["answer"]) for r in doc[split]]
                require(rows(repeat)==rows(reference),"Timing answers")
        require(stable(timing.run())==stable(timing_doc),"Whole solver replay")
    pins=["transfer_frontier.py","cavity_frontier.json",*(n+".json" for n in FILES)]
    return dict(scope="Native solver plus 32-bit compiler checks",guest="pending",methods=tuned["selected"],
                trace=trace,leaf=tuned["summary"],solver=timing_doc["stats"],memory=space,runner=probes(),
                prior_state_recoveries=obs["exposure"]["recovered"],narrow=obs["widths"],faults=failures,
                cases=len(obs["rows"]),host_peak_kib=timing_doc["max_rss_kib"],
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--derive",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--retime",action="store_true")
    args=p.parse_args()
    data=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(data,sort_keys=True,indent=2))
    else:
        require(data==read("transfer_frontier"),"Changed frontier")
        print("PASS",data["methods"],data["faults"],"refusals",data["trace"])
