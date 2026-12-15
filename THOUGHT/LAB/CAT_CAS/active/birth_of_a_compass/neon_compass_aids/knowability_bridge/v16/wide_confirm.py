"""Retain full S641 witnesses and compare to a fixed always-recompute control.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: confirm the chosen S641 schedule on large unseen formulas with replayable proofs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/wide_confirm.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import wide_search as study
from wide_search import w,proof,require,digest,HERE
from wide_inputs import triples,connected
from research import read

SEED=0x51643000
PANEL=((524286,"triple"),(524286,"mixed"),(524287,"limit"),(524286,"high_cube"))
ORDERS=(("recompute","selected"),("selected","recompute"))


def choice():
    data=read("wide_search")
    for k,h in data["sources"].items():
        w.b.pin(HERE/k,h)
    require(data["selection"]==study.select(data["rows"]),"Policy decision")
    k=data["selection"]["winner"]
    return k,data["images"][k]


def formula(i):
    n,mode=PANEL[i]
    return n,triples(n,mode,SEED+i),SEED+i


def summary(rows):
    def batch(label):
        return [sum(r["ns"][label][j]["verified"] for r in rows) for j in range(2)]
    ratios=[a/b for a,b in zip(batch("recompute"),batch("selected"),strict=True)]
    return dict(per_batch=ratios,median=median(ratios),totals={k:batch(k) for k in ORDERS[0]},
                statuses=[r["result"]["status"] for r in rows])


def run():
    start=now()
    mode,image=choice()
    seen={r["packet"] for r in read("wide_search")["rows"]}
    with ExitStack() as st:
        t0=now()
        base=w.Native(st,0)
        t1=now()
        candidate=w.Native(st,mode)
        t2=now()
        require(base.image==read("wide_search")["images"][0] and candidate.image==image and mode!=0,"Host control")
        methods=dict(recompute=base,selected=candidate)
        rows=[]
        for i,(n,label) in enumerate(PANEL):
            a=now()
            _,clauses,seed=formula(i)
            pkt=w.packet(n,clauses,seed)
            formed=now()
            require(digest(pkt) not in seen,"Reused case")
            seen.add(digest(pkt))
            graph=connected(n,clauses)
            require(graph["active"]==n and graph["histogram"][:2]==[0,0],"Padded formula")
            proof.problem(pkt)
            checked=now()
            times={k:[] for k in methods}
            plans={}
            truth=None
            for order in ORDERS:
                for k in order:
                    raw,result,plan,ns=study.sample(methods[k],pkt)
                    if truth is None:
                        truth=raw,result
                    require(truth==(raw,result) and plans.setdefault(k,plan)==plan,"Replay disagreement")
                    times[k].append(ns)
            require(all(r[0]==0 for r in plans["recompute"]),"Control actually replayed")
            message=json.loads(raw.splitlines()[1])
            if label=="limit":
                require(message["shape"][2]==w.D and n==len(clauses)==w.N,"Capacity")
            rows.append(dict(n=n,label=label,packet=digest(pkt),frame=digest(raw),seed=seed,ns=times,
                result=result,graph=graph,plans=plans,receipt=message,generate_ns=formed-a,
                graph_ns=checked-formed,input_bytes=len(pkt),wire_bytes=len(raw)))
            print(label,result["status"],result["violations"],graph["components"],message["shape"],
                  [round(t["verified"]/1e9,3) for t in times["selected"]],flush=True)
    files=(Path(__file__),HERE/"wide_search.json",HERE/"wide_search.py")
    return dict(scope="Four paired host runs per input from prepared packet through public verification.",
                rows=rows,summary=summary(rows),images={k:v.image for k,v in methods.items()},
                orders=ORDERS,mode=mode,build_ns=[t1-t0,t2-t1],elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k.name:digest(k.read_bytes()) for k in files})


def replay(data):
    require(data["summary"]==summary(data["rows"]) and data["orders"]==[list(v) for v in ORDERS],"Summary")
    seen=set()
    for i,row in enumerate(data["rows"]):
        n,clauses,seed=formula(i)
        pkt=w.packet(n,clauses,seed)
        raw=w.op.seal.frame(row["receipt"])
        require(row["label"]==PANEL[i][1] and seed==row["seed"] and row["packet"] not in seen
                and row["packet"]==digest(pkt) and row["frame"]==digest(raw) and
                len(raw)==row["wire_bytes"] and row["input_bytes"]==len(pkt) and
                connected(n,clauses)==row["graph"] and row["graph"]["active"]==n and
                proof.verify(pkt,raw)==row["result"],"Public proof "+str(i))
        seen.add(row["packet"])
    require(len(seen)==4,"All inputs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    require(__debug__ and not (args.derive and args.replay),"Select one verification mode")
    if args.replay:
        record=read("wide_confirm")
    else:
        record=json.loads(json.dumps(run()))
    replay(record)
    if args.derive:
        path=HERE/"wide_confirm.json"
        text=json.dumps(record,sort_keys=False,separators=(",",":"))+"\n"
        with path.open("x",encoding="ascii") as out:
            out.write(text)
        require(read("wide_confirm")==record,"Receipt readback")
    print("PASS",record["summary"])
