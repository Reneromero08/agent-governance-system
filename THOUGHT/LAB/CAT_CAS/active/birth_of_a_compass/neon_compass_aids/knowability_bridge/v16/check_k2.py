"""Compare the native capacity router with forcing the wide path on fresh jobs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: control size, term count, literal width, session reuse and verified latency
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_k2.py --full
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import argparse
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import run_k2 as k2
from run_k2 import study,wide,span,w,np,digest,HERE,require
from research import read

SEED=0x51645000
PANEL=((16635,"six",63),(32769,"triple",64),(12288,"mixed",63),(7002,"nine",64),
       (32766,"triple",63),(32772,"high_cube",64),(8193,"six",63),(16644,"six",64))
METHODS=("auto","wide")
ORDERS=(METHODS,METHODS[::-1],METHODS[::-1],METHODS)


def jobs():
    for i,(n,kind,_) in enumerate(PANEL):
        seed=SEED+i
        if kind=="nine":
            rows=np.concatenate([study.triples(n,"triple",seed+100*j) for j in range(3)])
        else:
            rows=study.triples(n,kind,seed)
        yield n,rows,seed


def normalized(data):
    obj=json.loads(data)
    reply=dict(obj["receipt"])
    for key in ("opcode","initrd_sha256","holo_json_sha256","seal"):
        del reply[key]
    return digest(json.dumps(reply,sort_keys=True,separators=(",",":")).encode())


def refused(fn,*args,**kwargs):
    try:
        fn(*args,**kwargs)
    except ValueError:
        return
    raise ValueError("Missing refusal")


def controls(solve):
    tests=[]
    for label in ("sat","cube","unknown","large","displaced"):
        formula=k2.example(label)
        data,info=solve(*formula)
        code,result=k2.check(*formula,data)
        require(code==info["opcode"]==63,"Old demo")
        tests.append([label,digest(data),result["status"]])
    require([v[2] for v in tests[:3]]==["SAT","UNSAT","UNKNOWN"],"Demo status")
    small=k2.example("sat")
    auto,_=solve(*small)
    wide_data,_=solve(*small,force_wide=True)
    require(normalized(auto)==normalized(wide_data),"Small overlap")
    for bad in (auto[:-2],auto+b" ",wide_data,auto.replace(b'"status":"SAT"',b'"status":"UNSAT"')):
        refused(k2.check,*small,bad)
    one=lambda row:np.array([row],dtype="<i4")
    bad=[[65537,2,3],[-65537,2,3],[-2147483648,2,3],[2147483647,2,3],
         [0,2,3],[1,-1,3],[1,2,4]]
    for values in bad:
        refused(solve,3,one(values),SEED)
    refused(solve,32768,one([1,2,32769]),SEED)
    refused(solve,3,np.array([[1,2,3]],dtype="<i8"),SEED)
    for n,expected in ((32767,63),(32768,64)):
        formula=n,one([1,-2,n]),SEED
        data,info=solve(*formula)
        require(info["opcode"]==expected and k2.check(*formula,data)[0]==expected,"16-bit seam")
        tests.append([str(n),digest(data),expected])
    for count in (16,17,255):
        formula=3,np.tile(one([1,2,3]),(count,1)),SEED
        data,info=solve(*formula)
        require(info["opcode"]==63 and k2.check(*formula,data)[0]==63,"High degree")
        if count>16:
            refused(solve,*formula,force_wide=True)
        tests.append([str(count),digest(data),63])
    refused(solve,3,np.tile(one([1,2,3]),(256,1)),SEED)
    refused(solve,32768,np.tile(one([1,2,3]),(17,1)),SEED)
    require(solve(*small)[0]==auto,"State after refusals")
    return tests


def timing(rows):
    def schedule(records):
        totals={k:[sum(r["ns"][k][j]["verified"] for r in records) for j in range(len(ORDERS))]
                for k in METHODS}
        ratios=[b/a for a,b in zip(totals["auto"],totals["wide"],strict=True)]
        return dict(totals=totals,ratios=ratios,median=median(ratios))
    return dict(all=schedule(rows),shared=schedule([r for r in rows if r["opcode"]==63]),
                required=schedule([r for r in rows if r["opcode"]==64]))


def sample(solve,formula,method):
    start=now()
    data,info=solve(*formula,force_wide=(method=="wide"))
    end=now()
    # The canonical envelope construction in solve includes proof verification.
    # Independently run the standalone receiver too, outside the primary clock.
    if method=="auto":
        code,result=k2.check(*formula,data)
    else:
        code,result=64,wide.check(w.packet(*formula),data)
    checked=now()
    require(code==info["opcode"] and info["bank_bytes"]==k2.LARGE,"Session")
    callback=info.pop("callback_ns")
    return dict(envelope=digest(data),computation=normalized(data),result=result,**info),dict(
        verified=end-start,second_reader=checked-end,callback=callback)


def run():
    start=now()
    rows=[]
    with k2.session() as solve:
        build=now()-start
        cases=controls(solve)
        ready=now()
        # Iterate across the queue so the two programs repeatedly exchange the bank.
        formulas=list(jobs())
        generated=now()-ready
        for order in ORDERS:
            for i,formula in enumerate(formulas):
                if len(rows)==i:
                    n,clauses,seed=formula
                    rows.append(dict(n=n,m=len(clauses),seed=seed,opcode=PANEL[i][2],
                        packet=digest(w.packet(*formula)),ns={k:[] for k in METHODS},details={}))
                item=rows[i]
                for method in order:
                    actual,ns=sample(solve,formula,method)
                    require(actual==item["details"].setdefault(method,actual),"Reuse drift")
                    item["ns"][method].append(ns)
    refused(solve,*formulas[0])
    files=(Path(__file__),*(HERE/k for k in ("run_k2.py","wide_frontier.json","run_span24.py","run_scale.py",
                                            "run_wide.py","span24.py","wide_inputs.py")))
    return dict(scope="Native session, from signed int32 triples through verified envelope.",rows=rows,
                controls=cases,orders=ORDERS,summary=timing(rows),build_ns=build,generate_ns=generated,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


def replay(data):
    for name,sha in data["sources"].items():
        w.b.pin(HERE/name,sha)
    k2.pinned()
    require(__debug__ and data["orders"]==list(map(list,ORDERS)) and len(data["controls"])==10 and
            data["summary"]==timing(data["rows"]),"Receipt")
    seen={row[0] for row in read("wide_guest_plan")["answers"]}
    for i,(r,formula) in enumerate(zip(data["rows"],jobs(),strict=True)):
        n,rows,seed=formula
        op,pkt=k2.prepare(*formula)
        auto,fixed=(r["details"][k] for k in METHODS)
        require(n==r["n"] and len(rows)==r["m"] and seed==r["seed"] and
                r["packet"]==digest(w.packet(*formula)) and r["packet"] not in seen,"New inputs")
        seen.add(r["packet"])
        require(auto["opcode"]==r["opcode"]==PANEL[i][2]==op and fixed["opcode"]==64 and
                auto["packet_bytes"]==len(pkt) and auto["computation"]==fixed["computation"]
                and (op==63 or auto==fixed),"Calculation mismatch")
        for label in METHODS:
            samples=r["ns"][label]
            require(len(samples)==4 and all(0<x["callback"]<=x["verified"] and x["second_reader"]>0
                                           for x in samples),"Timing")


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if not k.endswith("_ns") and
                k not in ("summary","max_rss_kib","ns")}
    if isinstance(obj,list):
        return [stable(x) for x in obj]
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser()
    opts=p.add_mutually_exclusive_group()
    opts.add_argument("--derive",action="store_true")
    opts.add_argument("--full",action="store_true")
    arg=p.parse_args()
    saved=json.loads(json.dumps(run())) if arg.derive else read("check_k2")
    replay(saved)
    if arg.full:
        recent=json.loads(json.dumps(run()))
        replay(recent)
        require(stable(saved)==stable(recent),"Fresh results")
        print("New timing",recent["summary"])
    if arg.derive:
        print(json.dumps(saved,sort_keys=True,separators=(",",":")))
    else:
        print("PASS",saved["summary"])
