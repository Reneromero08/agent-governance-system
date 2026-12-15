"""Rebuild the basis ledger, including pruning failures and negative controls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: track space, complete numerical timings, diagnostics and the failure boundary of exact row compression
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
import json
from pathlib import Path
from statistics import median

# Resolve V16 before the older imports prepend paired_search, which
# also contains a module named frontier.
import phase_frontier as parent
import basis_answers as answers
import basis_confirm as panel
import basis_limits as limits
import basis_search as train
import basis_stage as stage
import basis_time as timing
import check_basis as cases
import check_live_basis as live
from check_basis import g,z,read,native,phase,require,digest,HERE
from basis_build import WINNER

FILES=("basis_search","basis_confirm","basis_time","basis_limits","check_basis","basis_stage",
       "basis_answers","basis_guest_plan")


def measured(doc,spec,seen):
    tuning=spec is train
    if tuning:
        names=list(train.NAMES)
        require(doc["selection"]==train.select(doc["rows"])==train.choice(),"Selection changed")
        length=2
    else:
        names,orders=panel.schedule()
        length=len(orders)
        require(doc["orders"]==orders and doc["names"]==names
                and doc["summary"]==panel.metrics(names,doc["rows"]),"Timing report")
    require(set(names)==set(doc["images"])==set(doc["build_ns"]) and min(doc["build_ns"].values())>0,"Build clocks")
    total=sum(doc["build_ns"].values())
    for i,(r,shape) in enumerate(zip(doc["rows"],spec.CASES,strict=True)):
        arbitrary=False if tuning else (i%3==0 if spec is panel else i%2==1)
        job,_=train.fixture(shape,spec.SEED+i,arbitrary)
        require(r["packet"]==digest(job.pkt) and r["packet"] not in seen and
                r["shape"]==list(shape) and r["seed"]==spec.SEED+i,"Held-out packet")
        seen.add(r["packet"])
        if tuning:
            require(r["orders"]==train.orders(i),"Training order")
        else:
            require(r["unseeded"]==arbitrary and r["generate_ns"]>0,"Job generation")
            total+=r["generate_ns"]
        wire,tape,diag=r["answers"]
        require(digest(job.primary)==tape and diag!=digest(job.diag) and
                len(bytes.fromhex(wire))==len(bytes.fromhex(diag))==32 and
                r["report"]["n_vars"]==shape[1] and int(shape[3])<=r["report"]["final_unsat"]<=shape[2],"Job")
        require(set(r["ns"])==set(names),"Methods")
        for xs in r["ns"].values():
            require(len(xs)==length and all(v["verified"]>=v["callback"]+v["reader"] and
                    min(v["callback"],v["reader"])>0 for v in xs),"Durations")
            total+=sum(v["verified"] for v in xs)
    require(total<=doc["elapsed_ns"] and doc["max_rss_kib"]>0,"Missing time")


def correctness(test,guest,stages,checks):
    reference=read("check_phase")
    require(test["unchanged"]==[[row[k] for k in ("packet","reply","primary","diag")] for row in reference["rows"]]
            and test["rejected"]==guest["invalid"]==[[c,digest(b)] for c,b in cases.malformed()],"Control digests")
    changed=[]
    for i,(spec,row) in enumerate(zip(cases.CASES,test["cubes"],strict=True)):
        job,body=cases.cube(i)
        op,k,_,_,extra=spec
        require(row["case"]==list(spec) and row["packet"]==digest(job.pkt),"Cube job")
        old,fixed=row["original"],row["corrected"]
        for item in (old,fixed):
            require(k<=item["count"]==phase.ritz.violations(op,body,item["witness"])<=k+extra
                    and item["diagnostic_changed"] and len(item["digests"])==3,"Witness oracle")
            if job.base is None:
                require(item["digests"][1]==digest(job.primary),"Direct primary")
            else:
                require(item["bus"][7]&255==item["reported"]&255,"Bus residual")
        require(fixed["reported"]==fixed["count"],"Incorrect score")
        if cases.stale(i):
            require(old["reported"]==8*k+extra and old["reported"]>old["count"] and
                    fixed["fallback"] and fixed["raw"]==old["raw"]==fixed["reported"]
                    and fixed["bethe"] is None,"Fallback semantics")
            changed.append([op,old["reported"],old["count"],fixed["count"]])
        else:
            require(old==fixed and not fixed["fallback"],"Regression")
    require(len(changed)==7,"Failure controls")
    baseline,fault=stages["unguarded"]
    require(baseline[:2]==fault[:2] and baseline[2]!=fault[2],"Silent projection control")
    calls=[*((c,20) for c in native.K2),(22,368)]
    count=0
    for (op,n),r in zip(calls,stages["rows"],strict=True):
        job=stage.packet(op,n)
        require((op,n,digest(job.pkt))==(r["op"],r["n"],r["input"]),"Stage")
        ids=(range(1,len(stage.FAULTS)) if n==20 else (1,2,3,4,6,7)) if op in z.CODES else ()
        for idx,item in zip(ids,r["faults"],strict=True):
            flag={9:4,10:4,11:8,12:8}.get(idx,2)
            require(item[:3]==[stage.FAULTS[idx],flag,2 if idx==8 else int(9<=idx<=12)],"Rollback status")
            if idx<=6:
                require(item[4]==digest(job.diag) and item[3]==digest(z.op.seal.frame(
                    {"error":"invalid_lanczos_basis"},True)),"Early refusal")
            else:
                require(item[3]==r["reply"][0],"Late refusal")
            count+=1
    require(count==58 and stages["checked"]==list(g.CHECKED),"Recovery coverage")
    for i,r in enumerate(checks["rows"]):
        u=0 if i%3 else 346
        require(r["code"]==z.CODES[i//3] and r["kind"]==i%3 and r["result"]["violations"]==u and
                r["result"]["status"]==("UNKNOWN" if u else "SAT"),"Answer")
    require(len(checks["rows"])==12,"Runner tests")
    return dict(unchanged=len(test["unchanged"]),refusals=len(test["rejected"]),cubes=len(test["cubes"]),
                changed=changed,rollbacks=count*len(g.CHECKED),reruns=count*len(g.CHECKED),
                answer_checks=len(checks["rows"]),bad_answers=sum(len(r["fields"])+3 for r in checks["rows"]))


def layout(guest,k):
    stats=guest["legacy"][k]
    bank=z.size(k)
    require(stats["symbols"]==dict(z.PRIOR[WINNER]["symbols"],v16_store=bank) and
            sum(stats["symbols"].values())==stats["static_bytes"] and
            digest(g.harden(z.source(k)).encode())==stats["source"],"Workspace")
    original=z.PRIOR["r2"]["static_bytes"]
    return dict(bank=bank,static=stats["static_bytes"],saved=original-stats["static_bytes"],
                fraction_saved=1-stats["static_bytes"]/original,max_single_frame=max(stats["frames"].values()),
                projection_frame=stats["frames"]["bk_project"])


def snapshot(doc):
    return {k:v for k,v in doc.items() if k not in ("elapsed_ns","max_rss_kib")}


def numerical(doc):
    return (doc["images"],[{k:v for k,v in row.items() if k not in ("generate_ns","ns")} for row in doc["rows"]])


def report(full=False,retime=False):
    require(__debug__,"Use Python without -O")
    require(Path(parent.frontier.__file__).samefile(HERE/"frontier.py"),"Wrong V16 frontier")
    parent.verify()
    series=list(map(read,FILES))
    for doc in series:
        for name,sha in doc["sources"].items():
            z.build.pin(HERE/name,sha)
    search,first,last,rows,test,stages,checks,guest=series
    seen={r["packet"] for r in read("check_phase")["rows"]}
    for doc,spec in zip(series[:3],(train,panel,timing),strict=True):
        measured(doc,spec,seen)
        if retime:
            require(numerical(spec.run())==numerical(doc),"Changed numerical replay")
    require(last["images"]==dict(test["images"],offsets=read("check_phase")["images"][WINNER]) and
            first["images"]==dict(r2=test["images"]["r2"],**{k:search["images"][k]
                for k in (WINNER,*g.CHECKED)}),"Changed methods")
    require(rows["signed"]==65536 and rows["bounds"]==limits.capacities() and
            [r["n"] for r in rows["cases"]]==list(limits.SHAPES) and
            all(r["wraps"]>0 for r in rows["cases"][-4:]),"Limits")
    for k in z.METHODS:
        require(rows["images"][k]["source"]==digest(limits.code(k).encode()) and
                rows["boundary"][k]==([0,1088,16640] if k.startswith("bitmap") else [17160,2176,16640]),"Codec")
    require(guest["registry"]["source"]==digest(z.core().encode()) and
            guest["registry"]["symbols"]["g_v11_stage_snapshot"]==16384 and
            guest["cubes"]==[[c,digest(p),len(items),sha] for c,p,items,sha in live.cubes()],"Guest")
    if full:
        for module,expected in zip((limits,cases,stage,answers),(rows,test,stages,checks),strict=True):
            require(snapshot(module.run())==snapshot(expected),"Replay "+module.__name__)
        require(live.preflight()==guest,"Compiler drift")
    memory={k:layout(guest,k) for k in g.CHECKED}
    tests=correctness(test,guest,stages,checks)
    results={}
    for k in last["names"]:
        values=last["summary"][k]
        verified=values["verified"]
        reader=[sum(r["ns"][k][i]["reader"] for r in last["rows"]) for i in range(len(last["orders"]))]
        results[k]=dict(ns=median(verified["total"]),reader_ns=median(reader),
                        callback_ratio=values["callback"]["vs_r2"]["median"],vs_r2=verified["vs_r2"],
                        vs_shared=verified["vs_shared"]["median"],time_overhead=median(
                            1/x for x in verified["vs_r2"]["batches"])-1)
    pins=(Path(__file__),HERE/"phase_frontier.json",*(HERE/(name+".json") for name in FILES))
    return dict(scope="Native checked calls and 32-bit freestanding compiler output. No new boots.",
                sources={p.name:digest(p.read_bytes()) for p in pins},selection=train.choice(),memory=memory,
                reference=z.PRIOR["r2"]["static_bytes"],previous=z.PRIOR[WINNER]["static_bytes"],
                original_bss=parent.BSS,registry_bytes=guest["registry"]["static_bytes"],
                stack=262144,tape=16384,diagnostic=16384,rollback=16384,host_rss_kib=last["max_rss_kib"],
                controls=tests,limits=rows["bounds"],wraps=sum(r["wraps"] for r in rows["cases"]),
                prior_ratios={k:first["summary"][k]["verified"]["vs_r2"]["median"] for k in first["names"]},
                verified=results,guest="pending",jobs=len(last["rows"]),orders=len(last["orders"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--full",action="store_true",help="Rerun all non-timing controls and the 32-bit preflight")
    parser.add_argument("--retime",action="store_true",help="Replay all three timed panels against recorded answers")
    args=parser.parse_args()
    result=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(result,sort_keys=True,indent=2))
    else:
        require(result==read("basis_frontier"),"Changed ledger")
        print("PASS",result["controls"]["rollbacks"],"stage recoveries and",result["jobs"],"held-out jobs")
