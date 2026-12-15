"""Verify immutable inputs, balanced schedules, capacities and measured costs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check packed plan outcomes and retain both the pilot and the balanced comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/span_frontier.py --full
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import check_live_span as live
import check_span24 as test
import duplex_frontier as earlier
from check_span24 import panel,v,require,digest,HERE,read
import run_span24 as host
import bound19

LIMIT=1099846


def balance(orders):
    require(len(orders)==len({tuple(order) for order in orders})==8,"Eight distinct orders")
    complete=Counter((x,y) for x in panel.NAMES for y in panel.NAMES if x!=y)
    flags=[]
    for group in (orders[:4],orders[4:]):
        require(all(set(row)==set(panel.NAMES) for row in group) and
                all(set(col)==set(panel.NAMES) for col in zip(*group,strict=True)),"Position balance")
        flags.append(Counter((a,b) for row in group for a,b in zip(row,row[1:]))==complete)
    return flags


def result(row):
    code,mag,count,pc,ordinary,pairs,single=row["span"]
    terms,cells,bound=row["support"]
    require(count==cells==row["single"][2] and count<=LIMIT and count<=terms<=bound<=1500000,"Support")
    if code==1:
        require(2*pairs+ordinary==count and pairs+pc==terms and pairs+single==pc,"Topology")
        space=4*LIMIT+(4*(LIMIT-count) if mag else 0)
        used=(3 if mag else 4)*pc+2*ordinary
        require(used<=space,"Space overflow")
    else:
        require(code==0 and not mag and row["span"]==row["single"],"Original program")
        space=8*(LIMIT-count)
        used=4*(pairs+single)
        require(used<=space and pairs+single<=terms,"Original capacity")
    if row["single"][0]==5:
        require(code==1 and mag==51 and used>4*LIMIT,"Missing displacement")
    else:
        require(row["single"]==row["span"],"Unexpected dispatch change")
    return dict(input=row["case"],status=row["proof"]["status"],violations=row["proof"]["score"],
                active=count,available=space,used=used,prior=row["single"][0],current=code,magnitude=mag)


def measured(pilot,trial):
    first=pilot["record"]
    require(first["images"]==trial["images"] and balance(first["orders"])==[True,False] and
            balance(trial["orders"])==[True,True] and trial["orders"]==list(map(list,panel.ORDERS)),"Controls")
    previous=(HERE/"span_bench.py").read_text()
    for part in pilot["replay"]:
        previous=v.replace(previous,part["current"],part["pilot"])
    require(digest(previous.encode())==first["sources"]["span_bench.py"],"Pilot provenance")
    for name,sha in first["sources"].items():
        if name!="span_bench.py":
            require(sha==trial["sources"][name],"Pilot source "+name)
    seen={j[0] for j in read("duplex_guest_plan")["answers"]}
    seen.update(row["packet"] for row in read("compact_search")["held"]["rows"])
    mode,image=panel.bench.choice()
    require(trial["images"]["single"]==image and trial["images"]["tables"]==v.d.PRIOR["images"]["main"]
            and trial["images"]["checked"]==v.f.TEST["alternating"]["images"]["main"],"Baselines")
    for obj,seed in ((first,0x536a3000),(trial,panel.SEED)):
        require(len(obj["rows"])==10 and panel.ratios(obj["rows"])==obj["summary"],"Timing report")
        for i,row in enumerate(obj["rows"]):
            require(row["case"]==panel.PANEL[i] and row["seed"]==seed+i and row["packet"] not in seen,
                    "Prior input or changed case")
            seen.add(row["packet"])
            earlier.timings(row["ns"],panel.NAMES,8)
            result(row)
    for pkt,r in zip(panel.jobs(),trial["rows"],strict=True):
        require(digest(pkt)==r["packet"],"Formula changed")
    return [result(row) for row in trial["rows"]]


def report(full=False,retime=False):
    require(__debug__ and earlier.report()==read("duplex_frontier"),"Earlier ledger")
    pilot=read("span_pilot")
    trial=read("span_bench")
    verify=read("check_span24")
    plan=read("span_guest_plan")
    short=read("bound19")
    for data in (trial,verify,plan,short):
        for name,sha in data["sources"].items():
            earlier.previous.prior.phase_frontier.frontier.pin(name,sha)
    cases=measured(pilot,trial)
    require(trial["images"]["span"]==verify["shared"]["image"]==host.pins(),"Public runner")
    require(plan["registry"]==verify["layout"]["registry"]["source"]==digest(v.core().encode()) and
            plan["legacy"]==verify["layout"]["legacy"]==digest(v.d.legacy().encode()) and
            verify["layout"]["static_delta"]==0,"Compiler")
    require(plan["answers"]==[[r["packet"],r["frame"]] for r in verify["shared"]["rows"]]
            and len(plan["answers"])==56 and plan["answers"][:46]==read("duplex_guest_plan")["answers"] and
            plan["replay"]==237 and plan["legacy_pairs"]==21,"Guest coverage")
    require(set(verify["errors"])==set(read("check_uniform24")["failures"])|set(test.MUTATE) and
            len(verify["errors"])==38 and verify["edges"]["ordered_io"]==test.LIMITS["ordered_io"]
            and verify["edges"]["alignment"]==[(LIMIT-i)//3+1 for i in range(3)],"Controls")
    traces=verify["traces"]["rows"]
    require(len(traces)==3 and all(len(r["states"])==13 and 4*(LIMIT-r["meta"][1])%3==i
            for i,r in enumerate(traces)),"Seams")
    comp=short["comparison"]
    require(short["proof"]==bound19.inequalities() and comp["summary"]==bound19.metrics(comp["rows"])
            and comp["images"][0]==trial["images"]["span"] and len(comp["rows"])==7 and
            short["traces"]["signed_raw"]==1<<25 and short["traces"]["signed_input"]==1<<19 and
            short["layout"]["symbols"]==verify["layout"]["registry"]["symbols"],"Short result width")
    for row,ref in zip(comp["rows"],[r for r in trial["rows"] if r["span"][1]],strict=True):
        _,_,count,pc,h,_,_=ref["span"]
        require([ref[k] for k in ("case","packet","frame")]==[row[k] for k in ("case","packet","frame")]
                and row["saved"]==h and row["peak_command_and_state"]==4*count+3*pc+h
                and row["peak_command_and_state"]<=short["proof"]["total"],"Paired capacity")
        earlier.timings(row["ns"],(0,1),4)
    if full or retime:
        require(earlier.stable(bound19.run())==earlier.stable(short),"One-byte variant")
        require(earlier.stable(test.run())==earlier.stable(verify),"Host replay")
        require(live.preflight()==plan,"Guest plan")
        pkt=v.b.packet(*host.example("displaced"))
        output=host.solve(pkt)
        require(host.reader.check(pkt,output)["violations"]==9,"Displaced demo")
    if retime:
        require(earlier.stable(panel.run())==earlier.stable(trial),"New panel")
    files=(Path(__file__),*(HERE/k for k in ("span_pilot.json","span_bench.json","check_span24.json",
                                             "span_guest_plan.json","run_span24.py","bound19.json")))
    return dict(scope="Native host on clustered inputs. Guest and linked image pending.",
                timing=trial["summary"],pilot=pilot["record"]["summary"],jobs=cases,
                alternative=dict(proof=short["proof"],timing=comp["summary"]),
                coverage=dict(boundaries=sum(verify["edges"]["alignment"]),faults=len(verify["errors"]),
                              interleaved=len(verify["shared"]["rows"]),capacity=len(test.LIMITS["cases"]),
                              planned_answers=len(plan["answers"]),prior_guests=plan["replay"]),
                storage=dict(pool=v.d.POOL,active=host.pins()["bytes"],additional_static=0,
                             largest_frame=max(verify["layout"]["registry"]["frames"].values())),
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--retime",action="store_true")
    parser.add_argument("--derive",action="store_true")
    args=parser.parse_args()
    saved=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(saved,indent=2,sort_keys=True))
    else:
        require(saved==read("span_frontier"),"Changed span ledger")
        print("PASS prior ledgers, balanced ten-formula comparison, 1099847 boundaries, 38 faults, 56 host answers")
