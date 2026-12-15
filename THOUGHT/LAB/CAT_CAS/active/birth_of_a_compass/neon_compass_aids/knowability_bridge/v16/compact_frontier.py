"""Recheck both generations of OP63 and reconstruct the measured frontier.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/compact_frontier.py --full
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
import json
from pathlib import Path

import scale_frontier as prior
import check_live_compact as live
import check_compact as tests
import compact_bench as bench
from compact_bench import search,d,b,g,digest,require,HERE
from check_live_compact import host
from research import read

FILES=("compact_search","compact_bench","check_compact","compact_guest_plan","check_run_scale")


def validate_times(data,keys,n):
    for k in keys:
        require(len(data[k])==n,"Pair count")
        for t in data[k]:
            require(t["verified"]>=t["receiver"]+t["callback"] and min(t.values())>0,"Clock order")


def timing(study,final):
    s=study["selection"]
    require(s["jobs"]==list(search.TUNE) and s["config"]=={k:list(v) for k,v in search.CONFIGS.items()} and
            study["frozen"]==list(d.DEFAULT)==s["config"][s["winner"]],"Selection")
    require(s["scores"]==search.scores(s["times"]) and s["winner"]==min(s["scores"],key=s["scores"].get),
            "Selection clocks")
    for k in search.CONFIGS:
        require(len(s["times"][k])==2 and len(s["counters"][k])==4,"Selection coverage")
        validate_times(s["times"][k],range(2),4)
    held=study["held"]
    require(held["old"]==d.PRIOR["images"]["main"]==final["images"]["old"] and
            held["new"]==s["images"][s["winner"]]==final["images"]["compact"] and
            held["summary"]==search.results(held["rows"]) and final["summary"]==bench.summary(final["rows"])
            and final["orders"]==[list(r) for r in bench.ORDERS],"Paired timing or build")
    seen={r["packet"] for r in d.PRIOR["cases"]}
    for group,source,keys in ((held,search,("old","new")),(final,bench,("old","compact","checked"))):
        for i,(packet,row) in enumerate(zip(source.inputs(),group["rows"],strict=True)):
            require(row["packet"]==digest(packet) and row["packet"] not in seen
                    and row["shape"]==list(search.FRESH[i]) and row["seed"]==source.SEED+i,"Unseen formula")
            seen.add(row["packet"])
            validate_times(row["times"],keys,len(source.ORDERS))
    require(len(seen)==33,"Overlap")


def verify_jobs(test,final,plan):
    jobs=test["alternating"]
    layout=test["layout"]
    require(jobs["images"]["main"]==final["images"]["checked"] and len(jobs["rows"])==39
            and jobs["negative"]==d.PRIOR["negative"] and jobs["legacy_invalid"]==94,"Interleaving")
    for i,(r,s) in enumerate(zip(jobs["rows"],tests.OLD_PHASE["rows"],strict=True)):
        orig=d.PRIOR["cases"][i if i<23 else i%7]
        require(r["packet"]==orig["packet"] and r["frame"]==orig["frame"] and r["legacy"]==s["code"] and
                r["legacy_packet"]==s["packet"] and r["legacy_reply"]==s["reply"] and min(r["ns"])>0,"Replay")
    require(set(test["faults"])==set(tests.FAULTS) and len({j["frame"] for j in test["faults"].values()})==1
            and test["probe"]["faults"]==["kernel"]*4 and test["probe"]["prior_faults"]==["kernel"]*3+
            ["independent arithmetic"],"Fault coverage")
    require(plan["registry"]==layout["registry"]["source"]==digest(live.host.checked.core().encode())
            and plan["legacy"]==layout["legacy"]["source"]==digest(d.legacy().encode()) and
            plan["answers"]==[[digest(pkt),frame] for pkt,frame,_ in live.answers()] and plan["replay"]==237,
            "Guest plan")
    for r,(label,n,rows) in zip(test["probe"]["rows"],tests.probe.formulas(),strict=True):
        used,count,bound,width=r["meta"]
        require(r["label"]==label and r["body"]==digest(b.packet(n,rows,0x9911)[64:]) and
                0<=r["kept"]<=count<=used<=bound<=1500000 and count<=2*bound//3+3*len(rows) and
                width<n and r["counters"][0]==count and len(r["states"])==13 and
                all(0<=v<=32 and len(bytes.fromhex(s))==32 for s,v in r["states"]),"Arithmetic plan")


def stable(obj):
    if isinstance(obj,list):
        return [stable(x) for x in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if k not in
                ("ns","times","build_ns","elapsed_ns","uncached_ns","max_rss_kib","summary","winner") and
                not (k=="scores" and "config" in obj)}
    return obj


def full_check(study,final,test,plan,examples):
    for record,fn in ((study,search.run),(final,bench.run),(test,tests.run),(plan,live.preflight)):
        require(stable(fn())==stable(record),"Changed computation in "+fn.__module__)
    for demo,expect in examples["examples"].items():
        pkt=b.packet(*host.reader.example(demo))
        answer=host.solve(pkt)
        require(dict(input=digest(pkt),answer=digest(answer),**host.reader.check(pkt,answer))==expect,"Runner")


def derive(full=False):
    require(__debug__,"Checks disabled")
    prior.verify(full)
    study,final,test,plan,examples=records=tuple(map(read,FILES))
    for obj in records:
        for name,sha in obj["sources"].items():
            prior.phase_frontier.frontier.pin(name,sha)
    require(host.pins()==test,"Wrong build pin")
    timing(study,final)
    verify_jobs(test,final,plan)
    if full:
        full_check(*records)
    layout=test["layout"]
    symbols=layout["legacy"]["symbols"]
    original=d.PRIOR["layout"]["static"]+d.OLD["static_bytes"]
    candidate=layout["registry"]["static"]+layout["legacy"]["static"]
    require(symbols["shared"]==d.POOL and candidate+layout["saved_static"]==original and
            layout["saved_static"]==d.PRIOR["layout"]["extension"] and layout["pointer"]==4,"Space")
    probe=test["probe"]["rows"]
    files=(Path(__file__),*(HERE/(name+".json") for name in FILES))
    return dict(scope="Native arithmetic and compiler evidence. Guest link, timing and boots pending.",
                sources={f.name:digest(f.read_bytes()) for f in files},
                static_two_units=dict(before=original,after=candidate,shared=d.POOL,
                    active=final["images"]["checked"]["bytes"],pointer_rodata=layout["pointer"],
                    savings=original-candidate,fraction=1-candidate/original),
                coverage=dict(guarded=23,alternations=39,legacy_leaves=len({r["legacy"] for r in test["alternating"]["rows"]}),
                    malformed=[94,16],tampered_frames=22,recovery=len(test["faults"]),
                    pairs_per_round=sum(r["meta"][1] for r in probe),extreme_values=48*sum(r["n"] for r in probe),
                    first_row_width=probe[5]["meta"][3],probe_faults=4),
                selected=study["selection"]["winner"],paired=final["summary"],
                cases=[dict(shape=r["shape"],status=r["proof"]["status"],remaining=r["proof"]["score"],
                            counters=r["counters"]) for r in final["rows"]],planned=len(plan["answers"]))


def verify(full=False):
    require(derive(full)==read("compact_frontier"),"Ledger drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--derive",action="store_true")
    opts=parser.parse_args()
    if opts.derive:
        print(json.dumps(derive(opts.full),indent=2,sort_keys=True))
    else:
        verify(opts.full)
        print("PASS earlier ledgers, 39 shared-bank transitions, 23 answers, 10 holdouts and guarded plan")
