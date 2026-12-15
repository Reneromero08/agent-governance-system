"""Verify the selected cavity policy, resource limits and numerical evidence.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: retain whole packet evidence and decisive rejection controls for the shared solver
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_frontier.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
from contextlib import ExitStack
import json
from statistics import median

import multiplicity_frontier as previous
import check_cavity_steps as steps
import cavity_search as search
import cavity_tradeoff as confirm
import check_live_cavity as live
from check_live_cavity import tests,runner,panel,cg,z,require,digest,HERE,read

FILES=("check_cavity_steps","cavity_search","cavity_time","check_cavity","cavity_guest_plan","cavity_tradeoff")


def bounds():
    limit=(1<<31)-1
    q15=32767
    # Inputs to the damped recurrence are bounded by the original knot
    # extrema, independently of steps. Prior and feedback bounds use the
    # larger endpoint of each convex update.
    t,a,l=cg.cb.knots()
    u=max(a[-1],l[-1])
    rho=3072
    reinforce=26624
    start=u+(1228*u+4095)//4096+(rho*reinforce+4095)//4096
    incidence=3*4096
    total=incidence*u
    dynamic=start+2*total+u
    products=[q15*q15,32440*q15,100*u,1228*u,rho*reinforce,dynamic,total+start,4*reinforce]
    require(t[-1]==t[-2]==q15 and u<32768 and reinforce<32768 and max(products)<limit,"Signed range")
    require(22282+7864<32768 and 22938+9502==32440,"Signed table inputs")
    return dict(messages=incidence,signed_bound=u,prior_bound=u,sum_bound=total,
                start_bound=start,tanh_argument_bound=dynamic,peak_product=max(products),
                workspace=2*incidence+600*(4+4+2+2+1+1),replacement_status=4,
                old_standalone=62352,extra_tables=327680,prior_tape_prefix=2400,
                primary=16384,diagnostic=16384,registry_snapshot=16384,reserved_stack=262144)


def validate_search(a,b):
    require(len(a["rows"])==80 and a["words"]==sum(r["observed_words"] for r in a["rows"])==1002124 and
            all(r["restored"]!=r["shape"][-1] for r in a["rows"]),"Trace coverage")
    require(a["faults"]["paired"]["restored"] and a["faults"]["paired"]["changed"] and
            not a["faults"]["omit"]["restored"],"Missing negative controls")
    require(b["mode"]==search.chosen() and b["training_summary"]==search.stats(b["training"]) and
            b["extra_rodata"]==dict(zip(search.MODES,search.EXTRA,strict=True)),"Search")
    seen=set()
    for label,shapes,seed,count in (("training",search.TRAIN,search.SEED,4),("held",search.HELD,search.SEED+2000,6)):
        for i,(r,shape) in enumerate(zip(b[label],shapes,strict=True)):
            n,m,bethe,bp,_=shape
            raw=search.leaf.initial(seed+i)
            pkt=search.oracle.pack(search.oracle.draw(seed+i,n,m,True,False),bethe,bp)
            require(r["input"]==digest(pkt+raw) and r["input"] not in seen and r["answer"][1]==digest(raw)
                    and r["seed"]==seed+i and tuple(r["shape"])==shape,"Leaf input")
            seen.add(r["input"])
            require(len(r["orders"])==count and all(sorted(o)==sorted(r["times"]) for o in r["orders"])
                    and all(r["orders"][j]==r["orders"][j+1][::-1] for j in range(0,count,2))
                    and all(len(v)==count and all(0<t<c for t,c in v) for v in r["times"].values()),"Leaf clocks")


def validate_panel(doc,module,seen):
    n=len(module.NAMES)
    order=panel.orders() if module is panel else confirm.schedule()
    score=panel.stats if module is panel else confirm.summary
    require(doc["orders"]==order and doc["stats"]==score(doc["rows"]) and
            all(set(col)==set(module.NAMES) for col in zip(*order,strict=True)),"Balance or timing")
    for i,(r,shape) in enumerate(zip(doc["rows"],module.CASES,strict=True)):
        job,_=module.fixture(i)
        require(tuple(r["shape"])==shape and r["packet"]==digest(job.pkt) and r["packet"] not in seen and
                r["answers"][1]==digest(job.primary) and len(r["answers"])==3 and
                (not shape[-1] or r["report"]["final_unsat"]>0),"Reused or changed job")
        seen.add(r["packet"])
        require(set(r["ns"])==set(module.NAMES) and
                all(len(values)==n and all(0<v["callback"]<v["verified"] and
                    v["verified"]>=v["reader"]+v["callback"] and v["reader"]>0 for v in values)
                    for values in r["ns"].values()),"Panel clocks")


def validate_controls(doc,main,guest,other):
    old=read("check_basis")
    require(doc["images"][cg.DENSE]==main["images"]["checked"] and
            all(other["images"][k]==v for k,v in doc["images"].items()) and
            all(other["images"][k]==main["images"][k] for k in ("r2","compiled")),"Image chain")
    require(doc["mode"]==main["mode"]==other["mode"]==guest["mode"]==search.chosen() and
            doc["unchanged"]==39 and doc["rejected"]==100 and len(doc["direct"])==9 and
            doc["bad"]==guest["bad"]==[digest(v) for v in tests.bad4()] and len(doc["bad"])==26 and
            doc["cubes"]==[v["packet"] for v in old["cubes"]] and
            doc["packets"]==[v["packet"] for series in (read("multiplicity_time"),main) for v in series["rows"]],
            "Regression set")
    require(guest["registry"]["source"]==digest(cg.core().encode()) and
            guest["registry"]["symbols"]["g_v11_stage_snapshot"]==16384 and
            guest["pairs"]==[[j.code,digest(j.pkt),None if r["unseeded"] else r["answers"][0]]
                             for j,_,r in live.held()],"Guest manifest")
    recovery=doc["recovery"]
    require(recovery["image"]["source"]==digest(tests.stage.source(doc["mode"]).encode()),"Recovery source")
    controls=[]
    for code,r in zip(cg.CODES,recovery["rows"],strict=True):
        require(code==r["code"] and len(r["prior"])==(5 if code in z.CODES else 0) and
                [p["kind"] for p in r["failures"]]==(["paired"] if code==4 else [])+["sum","inverse","sign"]
                and all(not p["commits"] and p["flags"]==(6 if p["kind"]=="inverse" else 2)
                        and p["reject_ns"]>0 for p in r["failures"]),"Failure guard")
        controls.extend(p["reject_ns"] for p in r["failures"])
    return dict(injected=len(controls),older=sum(len(r["prior"]) for r in recovery["rows"]),
                median_rejection_ns=median(controls),max_rejection_ns=max(controls))


def memory(guest):
    out={}
    for plan,obj in guest["layouts"].items():
        symbols=obj["symbols"]
        require(obj["source"]==digest(cg.source(plan,guest["mode"]).encode()) and
                sum(symbols.values())==obj["static_bytes"] and symbols["cv_error"]==4 and
                not any("g_cav_"+k in symbols for k in ("base","H","u","hard","best","h3")),"Storage")
        prior=read("multiplicity_guest_plan")["layouts"][cg.cb.LABEL[plan]]
        require(prior["static_bytes"]-obj["static_bytes"]==62348,"Unexpected change")
        out[plan]=dict(static_bytes=obj["static_bytes"],bank=symbols["v16_store"],max_frame=max(obj["frames"].values()),
                       solver_frame=obj["frames"]["cav_run_on_dirty_tape"],vs_r2=1-obj["static_bytes"]/18425908)
    return out


def probes():
    record=runner.pins()
    rows=[]
    with ExitStack() as stack:
        engine=cg.Candidate(stack,cg.DENSE,record["mode"])
        require(engine.info==record["images"][cg.DENSE],"Native runner")
        for code in cg.CODES:
            for job in (runner.cube(code),runner.job_for(b"p cnf 4 1\n1 -2 4 0\n",code)):
                reply,_=engine.invoke(job)
                msg=json.loads(reply[0].splitlines()[1])
                raw=runner.envelope(job,msg)
                info=runner.check(job,raw)
                require(info["status"]==("SAT" if not info["violations"] else "UNKNOWN"),"Status")
                changes=[dict(final_unsat=msg["final_unsat"]+1),dict(sha_tape_before="f"*64)]
                if code==4:
                    changes.append(dict(after_bethe_unsat=msg["after_bethe_unsat"]+1))
                for change in changes:
                    try:
                        runner.envelope(job,dict(msg,**change))
                    except ValueError:
                        pass
                    else:
                        raise ValueError("Accepted changed receipt")
                rows.append([code,digest(job.pkt),digest(raw),info["violations"]])
    return rows


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()
                if k not in ("ns","stats","generation_ns","elapsed_ns","build_ns","reject_ns","max_rss_kib")}
    if isinstance(value,(tuple,list)):
        return [clean(v) for v in value]
    return value


def report(full=False,retime=False):
    require(__debug__ and previous.report()==read("multiplicity_frontier"),"Previous experiment")
    docs=list(map(read,FILES))
    for d in docs:
        for name,sha in d["sources"].items():
            z.build.pin(HERE/name,sha)
    trace,study,main,guard,guest,other=docs
    validate_search(trace,study)
    seen={r["packet"] for doc in ("multiplicity_time","check_phase") for r in read(doc)["rows"]}
    validate_panel(main,panel,seen)
    validate_panel(other,confirm,seen)
    cost=validate_controls(guard,main,guest,other)
    if full:
        require(clean(steps.run())==clean(trace),"Step replay")
        require(clean(tests.run())==clean(guard),"Callback replay")
        require(live.preflight()==guest,"Compiler replay")
    if retime:
        repeat=search.run()
        for key in ("training","held"):
            signature=lambda s:[(r["input"],r["answer"]) for r in s[key]]
            require(signature(repeat)==signature(study),"Leaf drift")
        require(clean(main)==clean(panel.run()) and clean(other)==clean(confirm.run()),"Panel drift")
    files=["cavity_frontier.py","multiplicity_frontier.json",*(k+".json" for k in FILES)]
    return dict(scope="Native callbacks and verification, 32-bit assembly only",mode=main["mode"],
                limits=bounds(),memory=memory(guest),coverage=dict(traces=len(trace["rows"]),words=trace["words"],
                old=guard["unchanged"],cubes=len(guard["cubes"]),malformed=guard["rejected"]+len(guard["bad"]),
                matched=len(guard["packets"]),direct=len(guard["direct"])),recovery=cost,runner=probes(),
                leaf=study["summary"],whole=main["stats"],confirmation=other["stats"],
                peak_host_kib=[d["max_rss_kib"] for d in (main,guard,other)],guest="pending",
                sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--retime",action="store_true")
    args=parser.parse_args()
    result=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(result,sort_keys=True,indent=2))
    else:
        require(result==read("cavity_frontier"),"Ledger drift")
        print("PASS",result["mode"],len(result["runner"]),"runner cases,",result["recovery"]["injected"],"new refusals")
