"""Bind the OP56 studies and recompute paired, continuous and sensitivity results.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: quantify which costs, instance families and seeds determine the speedup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite solver readout
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words per tape, at most 1980 parity words and phase-shared workspace
TAPE-NATIVE LOOP: verify evidence for restored words, distinct adverse controls and ordered queue hashes
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/flip_frontier.py
HARDWARE DEPENDENCY: none
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median

import check_live_flip as old
import check_live_walsh as live
import check_occupied as occupied
import cnf_throughput as queues
from cnf_throughput import HERE,digest,require,WINNER
import frontier
from research import read
import walsh_search as ws
from walsh_search import CHOICE,search
import balanced_cnf as paired

FILES=("flip_search","check_flip","flip_preflight","verified_cnf","walsh_search","check_walsh",
       "balanced_cnf","cnf_throughput","walsh_preflight")
TAGS=("r2",CHOICE,WINNER)


def pin_inputs(seen,row,pkt):
    name=digest(pkt)
    require(row["packet"]==name and len(pkt)==row["input_bytes"] and name not in seen,"Packet drift")
    require(row["answer"]["status"] in ("SAT","UNSAT","UNKNOWN") and row["generate"]>0 and
            0<row["output_bytes"]<=8192 and len(bytes.fromhex(row["reply"]))==32,"Solution format")
    seen.add(name)
    for order in row["order"]:
        require(sorted(order)==sorted(row["cost"]),"Inconsistent clock schedule")
    for cost in row["cost"].values():
        require(set(cost)=={"kernel","total","prepare","verify"} and all(
                len(values)==len(row["order"]) and min(values)>0 for values in cost.values()),"Missing timing")
        for i,t in enumerate(cost["total"]):
            require(t>=sum(cost[k][i] for k in ("kernel","prepare","verify")),"Phase sum")


def prior():
    require(occupied.verify()=="rank250","Prior index selection")
    previous=read("occupied_preflight")
    for name,sha in previous["sources"].items():
        frontier.pin(name,sha)
    require(previous["selection"]=="rank250" and previous["source"]==digest(occupied.adaptive.guest(250).encode())
            and len(previous["transport"]["frames"])==13,"Routing preflight")
    old.validate()


def earlier(seen,records):
    for name in ("flip_search","verified_cnf"):
        result=records[name]
        for panel,summary,kinds in (("matched","summary",search.MAIN),("stress","extra",search.OTHER)):
            rows=result[panel]
            require([r["profile"] for r in rows]==list(kinds) and
                    search.summarize(rows,CHOICE)==result[summary],"Index ratios")
        for r in result.get("tuning",[])+result["matched"]+result["stress"]:
            pin_inputs(seen,r,ws.data.make(r["profile"],r["seed"]))
    chk=records["verified_cnf"]["checks"]
    require(chk["answers"]==records["check_flip"]["statuses"] and chk["malformed"]==18
            and list(map(len,chk["tamper"].values()))==[18,18],"Certificate tests")


def walsh(seen,w):
    require(list(ws.data.ALL)==[r["profile"] for r in w["tuning"]] and
            ws.scores(w["tuning"])==w["rates"] and ws.select(w["rates"],w["layouts"])==WINNER,"Table selection")
    for i,r in enumerate(w["tuning"]):
        require(r["seed"]==ws.TRAIN+i and r["order"]==[list(o) for o in
                ws.schedule((CHOICE,*ws.build.METHODS),i)],"Training order")
        pin_inputs(seen,r,ws.data.make(r["profile"],r["seed"]))
    for j,(key,kinds) in enumerate(ws.FAMILIES.items()):
        rows=w["panels"][key]
        require([r["profile"] for r in rows]==list(kinds) and ws.summarize(rows,WINNER)==w["summary"][key],
                "Walsh ratios")
        for i,r in enumerate(rows):
            require(r["seed"]==ws.START+0x100*j+i and r["order"]==[list(o) for o in ws.schedule(TAGS,i)]
                    and len(bytes.fromhex(r["trace"]))==32,"Trace")
            pin_inputs(seen,r,ws.data.make(r["profile"],r["seed"]))


def controls(rec,reference):
    require(rec["edges"]["aggregate"]==reference["trace_and_reply_aggregate"] and rec["edges"]["cases"]==397
            and rec["malformed"]==18 and rec["arbitrary"]==43 and set(rec["faults"])=={"switch","coefficient"},
            "Refusal trials")
    tables=rec["edges"]["tables"]
    entries=rec["edges"]["entries"]
    for i,((name,raw),r) in enumerate(zip(ws.data.boundaries(),rec["extra"],strict=True)):
        require(r["name"]==name and digest(old.packet(56,raw,0x56bafb+i,name))==r["packet"] and
                r["rank"]==r["rows"]==220 and r["k"]==(i//3 if i<42 else 12),"Boundary")
        if r["mode"]==3:
            require(0<=r["k"]<=12,"Overflow")
            tables+=1
            entries+=1<<r["k"]
    require(r["steps"]==11596 and r["status"]=="UNKNOWN" and rec["tables"]==tables and
            rec["entries"]==entries,"Exact completeness")


def sensitivity(panel):
    """Resample entire seed pairs within each clause count. Repetitions
    and the two sign conditions on one seed are not independent draws."""
    groups=[]
    for pair in zip(*(panel[k] for k in paired.KINDS),strict=True):
        require(pair[0]["seed"]==pair[1]["seed"] and pair[0]["m"]==pair[1]["m"],"Clustering")
        groups.append(tuple(sum(median(x["cost"][k]["total"]) for x in pair) for k in queues.PAIR))

    def ratio(indices):
        return sum(groups[i][0] for i in indices)/sum(groups[i][1] for i in indices)

    n=len(groups)
    rng=random.Random(0x56bc9)
    strata=[list(range(i,n,3)) for i in range(3)]
    require(n==18 and all(len(s)==6 for s in strata),"Pair count")
    draws=sorted(ratio([rng.choice(s) for s in strata for _ in s]) for _ in range(10000))
    omitted=[ratio([i for i in range(n) if i!=j]) for j in range(n)]
    return dict(ratio=ratio(range(n)),resampled_95=[draws[249],draws[9749]],draws=len(draws),
                drop_one_pair=[min(omitted),max(omitted)],seeds=n,
                per_residual={str(m):ratio(s) for s,m in zip(strata,paired.SIZES,strict=True)})


def signs(seen,p):
    pins={}
    for j,k in enumerate(paired.KINDS):
        rows=p["panels"][k]
        require(len(rows)==paired.PAIRS and paired.summarize(rows)==p["summary"][k],"Sign ratios")
        for i,r in enumerate(rows):
            require(r["seed"]==paired.START+i and r["m"]==paired.SIZES[i%3] and r["profile"]==k and
                    r["order"]==[list(o) for o in paired.order(i,j)] and r["mode"]==3,"Pair schedule")
            pin_inputs(seen,r,paired.make(r["seed"],r["m"],k))
            pins[r["packet"]]=r["reply"]
    return pins


def continuous(seen,q,pins):
    require(q["order"]==[list(o) for o in queues.ORDER] and q["winner"]==WINNER,"Queue order")
    for name in queues.NAMES:
        row=q["panels"][name]
        require(row["generation"]>0 and set(row["ns"])==set(queues.PAIR) and all(
                min(v)>0 and len(v)==4 for v in row["ns"].values()),"Queue timings")
        total=0
        chain=hashlib.sha256()
        for (pkt,status),(pin,out,answer,flips) in zip(queues.jobs(name),row["jobs"],strict=True):
            require(pin==digest(pkt) and status==answer and 0<=flips<=6000 and len(bytes.fromhex(out))==32,
                    "Wrong queue job")
            if name=="replication":
                require(pins.pop(pin)==out,"Replication changed")
            else:
                require(pin not in seen,"Overlapping controls")
                seen.add(pin)
            chain.update(bytes.fromhex(pin+out))
            total+=len(pkt)
        require(row["bytes"]==total and row["aggregate"]==chain.hexdigest() and
                queues.metrics(row,q["build_ns"])==q["summary"][name],"Queue receipt")
    require(not pins,"Missing queued inputs")


def costs(rows,layouts):
    solved=[r for r in rows if r["answer"]["status"]!="UNKNOWN"]
    points={}
    for k in TAGS:
        layout=layouts[k]
        points[k]=dict(static=layout["static_bytes"],caller=layout["frames"]["run_op_wall4_gf2_probsat"],
                       kernel_ns=sum(median(r["cost"][k]["kernel"]) for r in solved),
                       verified_ns=sum(median(r["cost"][k]["total"]) for r in solved))

    def dominates(a,b):
        return all(a[k]<=b[k] for k in a) and any(a[k]<b[k] for k in a)

    keep=[k for k,v in points.items() if not any(dominates(u,v) for u in points.values())]
    return dict(solved=len(solved),attempts=len(rows),points=points,pareto=keep)


def report():
    require(__debug__,"No -O")
    prior()
    records={name:read(name) for name in FILES}
    for rec in records.values():
        for name,sha in rec["sources"].items():
            frontier.pin(name,sha)
    source={p.name:digest(p.read_bytes()) for p in [Path(__file__),HERE/"occupied_preflight.json",
            HERE/"check_occupied.py",*(HERE/(n+".json") for n in FILES)]}
    seen=set()
    earlier(seen,records)
    w=records["walsh_search"]
    walsh(seen,w)
    controls(records["check_walsh"],records["check_flip"])
    b=records["balanced_cnf"]
    pins=signs(seen,b)
    q=records["cnf_throughput"]
    continuous(seen,q,pins)
    pre=records["walsh_preflight"]
    require(len(seen)==188 and pre["jobs"]==48 and pre["faults"]==list(live.FAULTS) and
            pre["units"]=={k:digest(v.encode()) for k,v in live.bodies().items()},"Preflight")
    layouts={**records["flip_search"]["layouts"],**w["layouts"]}
    require(all(sum(v["bss"].values())==v["static_bytes"] for v in layouts.values()),"Accounting")
    return dict(scope="Native OP56 only. No new guest boots or changes to the default image.",
                sources=source,unique_inputs=len(seen),manifest=len(old.manifest()),
                selected=WINNER,sign_sensitivity=sensitivity(b["panels"]),throughput=q["summary"],
                walsh={k:costs(v,layouts) for k,v in w["panels"].items()},
                parity_snapshot={"r2":layouts["r2"]["bss"]["g_p56_base_t"],"packed":4},
                status="32-bit preflight only. Guest wall, TSC and batched tests pending.")


def verify():
    require(report()==read("flip_frontier"),"OP56 ledger drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    if parser.parse_args().derive:
        print(json.dumps(report(),sort_keys=True,indent=2))
    else:
        verify()
        print("PASS earlier studies, 222 boot hashes, OP56 controls, 188 timed inputs and all queue ratios")
