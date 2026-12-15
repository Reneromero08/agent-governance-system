"""Recheck the measured selection and rerun the solver without changing its policy.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/duplex_frontier.py --full
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import compact_frontier as previous
import check_live_duplex as live
import check_uniform24 as final
import check_duplex as first
import duplex_generator as gen
import run_duplex as runner
from check_live_duplex import bench,u,d,b,require,digest,HERE
from uniform_bench import study,tune
from research import read

FILES=("duplex_generator","duplex_search","duplex_bench","check_duplex","uniform_search",
       "uniform_bench","check_uniform24","duplex_guest_plan")


def timings(rec,keys,n):
    for k in keys:
        require(len(rec[k])==n,"Executions")
        for r in rec[k]:
            require(0<r["callback"] and 0<r["receiver"] and
                    r["verified"]>=r["callback"]+r["receiver"],"Clock scope")


def selection(duplex,narrow):
    for data,labels,choose,expected in (
            (duplex,tune.CONFIGS,tune.choose,[x["packet"] for x in tune.KNOWN["rows"]]),
            (narrow,study.LABELS,study.choose,[[digest(r),s] for r,s in study.jobs()])):
        require(data.get("cases",data.get("jobs"))==expected and data["scores"]==tune.scores(data["times"])
                and data["winner"]==choose(data["scores"]) and set(labels)==set(data["times"]),"Selection")
        for k in labels:
            require(len(data["times"][k])==2,"Tuning order")
            timings(data["times"][k],range(2),len(expected))
    require(duplex["configs"][duplex["winner"]]==[u.f.DEFAULT,u.f.WIDTH] and
            study.LABELS.index(narrow["winner"])==bench.choice()[0],"Build policy")


def comparisons(one,two,selected):
    earlier=read("compact_search")["held"]["rows"]
    seen={j["packet"] for j in d.PRIOR["cases"]+earlier+tune.KNOWN["rows"]}
    for data,source,build in ((one,bench.first,read("duplex_search")["images"]["adaptive"]),
                              (two,bench,selected)):
        require(data["images"]==dict(checked=u.f.TEST["alternating"]["images"]["main"],
                tables=d.PRIOR["images"]["main"],selected=build) and
                data["orders"]==list(map(list,bench.ORDERS)) and
                data["summary"]==bench.time_ratios(data["rows"]),"Matched trial")
        for i,(pkt,r) in enumerate(zip(source.jobs(),data["rows"],strict=True)):
            require(digest(pkt)==r["packet"] and r["packet"] not in seen and r["seed"]==source.SEED+i
                    and list(source.SHAPES[i])==r["case"],"Holdout")
            seen.add(r["packet"])
            timings(r["ns"],data["images"],len(bench.ORDERS))
            code,mag,count,pc,rows,pairs,single=r["plan"] if source==bench else [r["plan"][0],0,*r["plan"][1:]]
            used,cells,bound=r["support"]
            require(0<=code<=5 and cells==count<=used<=bound<=1500000,"Topology")
            if code==1:
                require(2*pairs+rows==count and pairs+pc==used and pc==pairs+single and
                        (3 if mag else 4)*pc+2*rows<=4399384,"Storage")
            else:
                require(not mag and pairs+single<=used,"Fallback")
    require(len(seen)==51 and len(two["rows"])==10,"Trials")


def controls(check,packed,plan):
    require(len(check["alternate"]["rows"])==len(packed["comparison"]["answers"])==39 and
            check["limits"]["ordered_io"]==packed["edge"]["ordered_io"]==first.LIMITS["ordered_io"] and
            set(packed["failures"])==set(first.FAULTS)|set(final.MUTATIONS) and
            set(check["failures"])==set(first.FAULTS),"Control coverage")
    for row,expected in zip(packed["comparison"]["answers"],first.PHASE["rows"],strict=True):
        require(row["legacy"]==expected["code"],"Interleave")
    variant=packed["layout"]
    require(variant["static_delta"]==0 and variant["registry"]["symbols"]==u.f.TEST["layout"]["registry"]["symbols"]
            and plan["registry"]==variant["registry"]["source"]==digest(u.core(packed["mode"]).encode())
            and plan["legacy"]==variant["legacy"]==digest(d.legacy().encode()),"Build layout")
    targets=[[digest(pkt),frame] for pkt,frame,_ in (*live.prior.answers(),*live.extras())]
    require(plan["answers"]==targets and len(targets)==46 and plan["replay"]==237,"Guest replay plan")
    rows=packed["traces"]["rows"]
    require(len(rows)==12 and {r["mag"] for r in rows}=={0,51,85} and
            [r["fast"] for r in rows[-3:]]==[1,1,0] and all(len(r["states"])==13 for r in rows),"Coverage")
    for x,y in zip(rows[:10],check["observed"]["rows"],strict=True):
        require(all(x[k]==y[k] for k in ("body","meta","states","weights","scores","trace","tape")),"Numerical drift")


def stable(obj):
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if k not in
                ("ns","total_ns","times","elapsed_ns","max_rss_kib","build_ns","winner","summary")
                and not (k=="scores" and "times" in obj)}
    return obj


def rerun(records,retime):
    replay=[(0,gen.run),(3,first.verify),(6,final.run),(7,live.preflight)]
    if retime:
        replay.extend(((1,tune.run),(2,bench.first.run),(4,study.run),(5,bench.run)))
    for index,fn in replay:
        require(stable(records[index])==stable(fn()),"Recomputation "+fn.__module__)
    mode,image=runner.pins()
    with ExitStack() as stack:
        engine=u.Native(stack,eager=mode)
        require(engine.image==image,"Wrong engine")
        for pkt,frame,truth in (*live.prior.answers(),*live.extras()):
            wire,_,ok=b.invoke(engine.entry,pkt)
            require(ok and digest(wire)==frame and tune.g.proof.verify(pkt,wire)==truth,"Host to guest plan")
            study.schedule(engine)
    for key,r in read("check_run_scale")["examples"].items():
        pkt=b.packet(*runner.example(key))
        payload=runner.solve(pkt)
        require(dict(input=digest(pkt),answer=digest(payload),**runner.reader.check(pkt,payload))==r,"S631 runner")


def report(full=False,retime=False):
    require(__debug__,"Checks required")
    previous.verify(False)
    records=tuple(map(read,FILES))
    for obj in records:
        for name,sha in obj["sources"].items():
            previous.prior.phase_frontier.frontier.pin(name,sha)
    rng,s1,b1,c1,s2,b2,c2,plan=records
    mode,image=runner.pins()
    require(mode==c2["mode"] and image==c2["comparison"]["image"],"Public runner")
    require(all(t["count"]==gen.MAX for t in rng["full"].values()) and
            rng["full"]["eight"]["sum"]==rng["full"]["nine"]["sum"] and
            gen.metrics(rng["rows"])==rng["summary"],"Generator")
    selection(s1,s2)
    comparisons(b1,b2,image)
    controls(c1,c2,plan)
    if full or retime:
        rerun(records,retime)
    files=(Path(__file__),HERE/"run_duplex.py",*(HERE/(name+".json") for name in FILES))
    traces=c2["traces"]["rows"]
    return dict(scope="Native arithmetic and unlinked i386 compiler preflight. Guest execution outstanding.",
                generator=dict(positions=gen.MAX,ratios=rng["summary"]["eight"]),
                winner=[s1["winner"],s2["winner"]],timing=b2["summary"],earlier=b1["summary"],
                cases=[dict(shape=r["case"],status=r["result"]["status"],violations=r["result"]["score"],
                            plan=r["plan"]) for r in b2["rows"]],
                coverage=dict(pairs_per_step=sum(r["meta"][1] for r in traces),vectors=48*sum(r["n"] for r in traces),
                              faults=len(c2["failures"]),alternating=len(c2["comparison"]["answers"]),capacity=257,
                              original_guests=plan["replay"],planned_answers=len(plan["answers"])),
                storage=dict(pool=d.POOL,active=image["bytes"],static_delta=c2["layout"]["static_delta"],
                             largest_frame=max(c2["layout"]["registry"]["frames"].values())),
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--retime",action="store_true")
    parser.add_argument("--derive",action="store_true")
    args=parser.parse_args()
    result=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(result,sort_keys=True,indent=2))
    else:
        require(result==read("duplex_frontier"),"Changed frontier")
        print("PASS earlier ledgers, two compiler selections, 18 new inputs, 29 mutations, 46 planned frames")
