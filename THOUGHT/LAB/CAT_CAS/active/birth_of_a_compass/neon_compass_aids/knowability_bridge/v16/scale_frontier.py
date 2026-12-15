"""Audit structural scale, retained assignments, contradictions and guest plans.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: recheck the numerical extension against the original solver and fresh formulas
BRANCH_STATUS: OPEN
OFF_MOONSHOT: restricted family of sparse signed triples
CARRIER: catalytic_tape
GEOMETRY: 4000 working words per physical buffer plus separate charged arrays for high variables
TAPE-NATIVE LOOP: check primary and diagnostic recoveries, adversarial failures and proof outcomes
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/scale_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for full recomputation
"""

import argparse
import json
from pathlib import Path
import struct

import check_power as power
import check_sparse_solver as solver
import check_repair as search
import check_scale_guest as tests
from check_scale_guest import p,b,require,digest,HERE
from check_repair import repair
import phase_frontier
import scale_archive
from research import read

FILES=("check_power","check_sparse_solver","check_repair","check_scale_guest","scale_guest_plan","scale_archive")


def scale(a):
    rows=a["rows"]
    for i,((n,m,kind),r) in enumerate(zip(power.SMALL+power.LARGE,rows,strict=True)):
        seed=power.SEED+i
        data=p.fixture(n,m,seed,kind)
        require((r["n"],r["m"],r["kind"],r["seed"])==(n,m,kind,seed)
                and r["input"]==digest(struct.pack("<3I",n,m,seed)+data.tobytes())
                and r["tape"]==digest(power.tape_for(seed)),"Power data")
        bound=r["capacity"]
        require(r["dimension"]==n*(n-1)//2 and r["active"]<=r["used"]<=bound<=2400000 and
                r["dense"]==(n<=520) and r["buffers"]==dict(input=6*m,pivot=4*(2*n+1+9*m),
                terms=12*bound,cells=12*bound,tape=16384,meta=24,guards=320),"Power buffers")
        time=r["ns"]
        require(len(r["states"])==13 and all(len(bytes.fromhex(s))==32 for s in r["states"])
                and len(r["stats"])==len(time["step"])==len(time["verification"])==12
                and min(time["step"])>0 and min(time["verification"])>0 and
                all(0<=v<2**64 and 0<=w<=r["active"] for v,w in r["stats"]),"Power transcript")
    require(a["summary"]==power.summary(rows) and len(a["faults"])==8 and
            all(r["rc"]==power.BAD[r["fault"]] and r["restored"]==(r["fault"]!=4)
                and r["rejected_by"]==("oracle" if r["fault"]==2 else "callback") for r in a["faults"]),
            "Power summary")


def proof(row,final,depth,claimed):
    n,m,seed=row["n"],row["m"],row["seed"]
    data=solver.problem(n,m,seed,row["kind"])
    before=bytes.fromhex(row["witness"])
    after=bytes.fromhex(final["witness"])
    out=final["out"]
    require(row["input"]==digest(struct.pack("<3I",n,m,seed)+data.tobytes())==final["input"] and
            row["score"]==row["outputs"][4]==out[0] and row["dimension"]==n*(n-1)//2 and
            row["status"]==("SAT" if row["score"]==0 else "UNKNOWN"),"Old witness")
    tag=repair.STATUS.index(final["status"])
    status=repair.verify(n,data,before,after,tag,out,depth,repair.LIMIT)
    require(status==claimed["status"] and claimed["witness"]==digest(after) and out[1]==claimed["score"]
            and claimed["dimension"]==n*(n-1)//2,"New witness")
    require(row["diag_after"]!=row["diag_before"] and row["other"][1]!=row["other"][2]
            and row["buffers"]["primary"]==row["buffers"]["diagnostic"]==4*max(4096,n+96)
            and row["buffers"]["trace"]==192*n,"Trace geometry")
    return (status,out[1],out[3])


def validate(rows,tune,guest):
    require(solver.summary(rows["rows"],rows["layout"])==rows["summary"] and
            rows["controls"]["refusals"]==[-20,-20,-20,-5],"Solver tests")
    require(tune["depth"]==repair.choose(tune["tune"])==8 and tune["limit"]==repair.LIMIT
            and set(tune["tune"])==set(map(str,repair.LEVELS)) and
            tune["levels"]=={d:search.distribution(v) for d,v in tune["tune"].items()},"Depth")
    for values,old,new in ((list(zip(rows["rows"],tune["combined"],strict=True)),"prior","selected"),
                          ([(x["ref"],x["complete"]) for x in tune["held"]],"before","after")):
        require(search.distribution([v for v,_ in values])==tune[old] and
                search.distribution([v for _,v in values])==tune[new],"Solver rates")
    require(tune["challenge"]["tables"]=={"SAT":2040,"UNSAT":8,"UNKNOWN":0}
            and tune["challenge"]["invalid_certificates"]==7,"Proof controls")
    shapes=solver.SMALL+solver.FRESH+search.HELD
    seen=set()
    big=[]
    direct=len(rows["rows"])
    for i,((r,t),meta,shape) in enumerate(zip(tests.samples(),guest["cases"],shapes,strict=True)):
        n,m,kind=shape
        seed=solver.SEED+i if i<direct else search.START+i-direct
        require((r["n"],r["m"],r["kind"],r["seed"])==(n,m,kind,seed) and
                r["input"] not in seen and meta["packet"]==digest(tests.packet(r)) and
                meta["input"]==80+6*m and meta["ns"]["total"]>=meta["ns"]["callback"]+meta["ns"]["verify"]
                and len(bytes.fromhex(meta["frame"]))==32,"Held data")
        seen.add(r["input"])
        status,remaining,flips=proof(r,t,tune["depth"],meta["result"])
        if i<direct:
            selected=tune["tune"][str(tune["depth"])][i]
            require(selected["sha"]==meta["result"]["witness"] and selected["score"]==remaining,"Selected path")
        if r["dimension"]>=1000*power.BASE:
            big.append(dict(n=n,m=m,kind=kind,seed=seed,held=i>=direct,dimension=r["dimension"],
                            pair_ratio=r["dimension"]/power.BASE,variable_ratio=n/520,clause_ratio=m/3200,
                            active=r["meta"][1],original_score=r["score"],flips=flips,score=remaining,
                            status=status,bytes=meta["output"],host_ns=meta["ns"]))
    require(len(seen)==23 and len(guest["negative"]["malformed"])==16
            and len(guest["negative"]["corrupt"])==22 and set(guest["faults"])==set(tests.FAULTS),"Proof gate")
    return big


def stable(obj):
    if isinstance(obj,list):
        return [stable(x) for x in obj]
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items() if k not in
                ("ns","post_ns","elapsed_ns","build_ns","max_rss_kib","summary")}
    return obj


def recompute(records):
    for rec,run in zip(records[:5],(power.run,solver.run,search.run,tests.preflight,
                                   scale_archive.live.preflight),strict=True):
        new=run()
        require(stable(new)==stable(rec),"Reproduction changed in "+run.__module__)


def report(full=False):
    require(__debug__,"Do not optimize out checks")
    phase_frontier.verify(full)
    records=tuple(map(read,FILES))
    powers,rows,tune,guest,plan,reference=records
    for obj in records:
        for name,sha in obj["sources"].items():
            phase_frontier.frontier.pin(name,sha)
    require(scale_archive.verify()==reference["summary"] and plan["core"]==guest["layout"]["source"]
            and plan["core"]==digest(b.core().encode()) and plan["direct"]==len(guest["cases"])
            and plan["reference_count"]==len(reference["rows"]),"Plan")
    scale(powers)
    big=validate(rows,tune,guest)
    if full:
        recompute(records)
    files=(Path(__file__),HERE/"phase_frontier.json",*(HERE/(k+".json") for k in FILES))
    return dict(scope="x86-64 host and unlinked 32-bit compiler outputs. OP63 live verification pending.",
                sources={f.name:digest(f.read_bytes()) for f in files},power=powers["summary"],
                solved=tune["selected"],fresh=tune["after"],prior=tune["prior"],fresh_prior=tune["before"],
                large=big,guest_extension_static=guest["layout"]["extension"],
                planned=reference["summary"],full_arithmetic_trace_values=rows["summary"]["trace_values"]+
                sum(q["ref"]["n"]*48 for q in tune["held"]),
                verified_input_packets=len(guest["cases"]),status="opt-in, no guest measurements")


def verify(full=False):
    require(report(full)==read("scale_frontier"),"Scale ledger drift")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    if args.derive:
        print(json.dumps(report(args.full),indent=2,sort_keys=True))
    else:
        verify(args.full)
        print("PASS previous ledgers, 23 full solver jobs and certificates, 237 original stream hashes, OP63 preflight")
