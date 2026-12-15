"""Recompute workspace counts, schedules, controls and native timing summaries.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare phase storage with dense and in-place products at fixed dimensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: measured component costs and private arithmetic fixtures
CARRIER: catalytic_tape
GEOMETRY: two guarded 4096-word tapes and one serial 36-row basis
TAPE-NATIVE LOOP: bind primary closure, diagnostic controls and witness checks to their complete inputs
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/phase_frontier.py
HARDWARE DEPENDENCY: none for receipt validation
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import struct

import flip_frontier
import frontier
import phase_search as products
import phase_preflight as pre
from phase_search import HERE,require,digest
from research import read
import check_live_phase as live
from check_live_phase import check,WINNER,build

FILES=("phase_preflight","phase_search","check_phase","phase_guest_plan")
BSS=19503264


def oracle(n,m,seed,alias,mode):
    clauses,_,q,v,desc=products.prepare(n,m,seed,alias)
    exact=mode=="exact"
    x=[4*z[0] for z in struct.iter_unpack("<h",q)] if exact else [z[0] for z in struct.iter_unpack("<i",v)]
    return desc,digest(products.oracle(n,clauses,x,exact))


def validate_products(receipt,layouts,full):
    names=products.NAMES
    require(receipt["winner"]==WINNER and list(sorted(receipt["images"]))==sorted(names),"Product selection")
    for name in names:
        require(receipt["images"][name]["source"]==digest(products.source(name).encode()),"Product code")
    agg=hashlib.sha256()
    count=entries=0
    for n,m,seed,alias in products.controls():
        for mode in products.MODES:
            before,after=oracle(n,m,seed,alias,mode)
            agg.update(bytes.fromhex(before+after))
            count+=1
            entries+=n*(n-1)//2
    require(dict(aggregate=agg.hexdigest(),words=entries,cases=count)==receipt["controls"],"Independent controls")
    seen=set()
    for key,cases in (("tune",products.TRAIN),("held",products.FRESH)):
        require(len(receipt[key])==len(cases)*2,"Case count")
        for j,row in enumerate(receipt[key]):
            i=j//2
            n,m=cases[i]
            mode=products.MODES[j%2]
            seed=products.START+i+(200 if key=="held" else 0)
            require((row["n"],row["m"],row["mode"],row["seed"])==(n,m,mode,seed)
                    and not row["alias"] and row["oracle"] and (mode,seed) not in seen,"Inputs")
            seen.add((mode,seed))
            if full:
                require(oracle(n,m,seed,False,mode)==(row["input"],row["output"]),"Formula")
            else:
                require(products.prepare(n,m,seed,False)[-1]==row["input"] and
                        len(bytes.fromhex(row["output"]))==32,"Manifest")
            pair=names[i%5:]+names[:i%5] if key=="tune" else (("r2",WINNER) if i%2 else (WINNER,"r2"))
            schedule=[list(pair),list(pair[::-1])]*(2 if key=="tune" else 4)
            size=n*(n-1)//2
            require(row["order"]==schedule and row["values"]==size and set(row["clocks"])==set(pair)
                    and row["generation"]>0 and row["repeat"]==max(1,min(80,30000//max(m*6+size,1)))
                    and all(len(t)==len(schedule) and min(t)>0 for t in row["clocks"].values()),"Clock")
    scores=products.gains(receipt["tune"])
    require(scores==receipt["scores"] and products.choose(scores,layouts)==WINNER
            and products.stats(receipt["held"],WINNER)==receipt["summary"],"Paired rates")


def validate_calls(test,guest):
    require(test["winner"]==guest["variant"]==WINNER and test["summary"]==check.metrics(test["rows"]),"Calls")
    require(test["malformed"]==[[c,digest(b)] for c,b in check.bad_packets()]
            and len(test["malformed"])==guest["malformed"]==94,"Rejected packets")
    for k in check.PAIR:
        require(test["images"][k]["source"]==digest(check.native.source(k).encode()),"Host code")
    for i,(job,r) in enumerate(zip(check.plan(),test["rows"],strict=True)):
        key,code,seed,body,bus,arbitrary,hard=job
        packet=check.op.packet(code,body,seed,"phase"+str(seed))
        case=check.native.Job(packet,bus,arbitrary)
        require((r["category"],r["code"],r["seed"],r["bus"],r["unseeded"],r["packet"])==
                (key,code,seed,bus is not None,arbitrary,digest(packet)),"Packet manifest")
        if bus is None:
            require(r["primary"]==digest(case.primary),"Primary restoration")
        require(r["changed"] and r["diag"]!=digest(case.diag) and
                all(len(bytes.fromhex(r[k]))==32 for k in ("diag","primary","reply")),"Diagnostic")
        pair=list(check.PAIR if i%2==0 else check.PAIR[::-1])
        order=[pair,pair[::-1]]*2 if key=="paired" else [pair]
        require(r["order"]==order and set(r["ns"])==set(pair) and all(
                len(t)==len(order) and min(t)>0 for t in r["ns"].values()),"Callback clocks")
        if code in check.K2:
            n,m=struct.unpack_from("<2I",body)
            result=r["report"]
            require(result["n_vars"]==n and int(hard)<=result["final_unsat"]<=m,"Solver domain")
    direct=[[op,digest(pkt),len(steps)] for op,_,pkt,steps,_ in (*live.direct(),*live.pipelines())]
    require(direct==guest["inputs"] and guest["groups"]==list(live.GROUPS),"Guest test plan")


def tradeoffs(layouts,rows):
    # Include the exact r2 control. The other candidates have no held-out clocks.
    costs={}
    for k in products.NAMES:
        entry=layouts[k]
        ns={mode:sum(median(r["clocks"][k])/r["repeat"] for r in rows if r["mode"]==mode)
            for mode in products.MODES}
        costs[k]=dict(static=entry["static_bytes"],caller=entry["frames"]["run_op_wall4_thick_lanczos"],**ns)
    def dominates(a,b):
        return all(a[k]<=b[k] for k in a) and any(a[k]<b[k] for k in a)
    return dict(tuning_costs=costs,nondominated=[k for k,v in costs.items()
                if not any(dominates(u,v) for u in costs.values())])


def report(full=False):
    require(__debug__,"Use Python without -O")
    flip_frontier.verify()
    cc,study,test,guest=records=tuple(map(read,FILES))
    for row in records:
        for name,sha in row["sources"].items():
            frontier.pin(name,sha)
    layouts=cc["layouts"]
    pre.validate(layouts)
    for name,row in layouts.items():
        require(digest(build.source(name).encode())==row["source"],"Changed compiler input")
    validate_products(study,layouts,full)
    validate_calls(test,guest)
    sizes={k:v["static_bytes"] for k,v in layouts.items()}
    delta=sizes["r2"]-sizes[WINNER]
    pins=(Path(__file__),HERE/"flip_frontier.json",*(HERE/(s+".json") for s in FILES))
    return dict(scope="Legacy static symbols and native arithmetic. No boot or whole-kernel peak measurement.",
                sources={p.name:digest(p.read_bytes()) for p in pins},winner=WINNER,static=sizes,
                removed_bytes=delta,original_image_bss=BSS,legacy_fraction=delta/sizes["r2"],
                original_bss_fraction=delta/BSS,products=study["summary"],callbacks=test["summary"],
                controls=study["controls"],variants=tradeoffs(layouts,study["tune"]),cases=len(test["rows"]),
                malformed=len(test["malformed"]),guest_pairs=len(guest["inputs"]),guest_status="pending")


def verify(full=False):
    require(report(full)==read("phase_frontier"),"Phase ledger drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--full",action="store_true",help="Re-evaluate the independent formula on all large inputs")
    args=parser.parse_args()
    if args.derive:
        print(json.dumps(report(args.full),indent=2,sort_keys=True))
    else:
        verify(args.full)
        print("PASS earlier ledgers, compiler sources, 148 controls, 28 product timings, 39 calls and 94 rejections")
