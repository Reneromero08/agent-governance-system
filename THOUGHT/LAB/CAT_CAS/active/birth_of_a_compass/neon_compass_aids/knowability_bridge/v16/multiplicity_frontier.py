"""Replay the pivot compiler's cost bounds, input controls and matched answers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: account for signed product compilation and the complete solver on both repeated and sparse formulas
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_frontier.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
import json
from pathlib import Path
from statistics import median
import struct

import basis_frontier as previous
import check_live_multiplicity as live
import multiplicity_limits as limits
import multiplicity_search as search
from check_live_multiplicity import runner,tests,panel,b,g,z,require,HERE,digest,read
from basis_build import WINNER

FILES=("multiplicity_search","multiplicity_limits","multiplicity_time","check_multiplicity","multiplicity_guest_plan")


def bounds(route):
    minimum,num,den=b.ROUTES[route]
    require((minimum,num,den)==(8,1,2),"Revisit fallback proof")
    degree=3*3200
    cells=520*519//2
    # A header plus two counts occupies two old records for repeated
    # pairs. Bound every position and the largest product before its shift.
    require(3*degree<=cells and degree<32768 and 520<=1024,"Record widths")
    weight=1024//4
    peak=degree*(4*32768)
    require(peak+4*32768<2**31 and 2*peak*weight<2**63 and 2*degree**2<2**32,"Arithmetic")
    # If not compressed, d<8 or g>d/2. Either way d<=7g for nonempty pivots.
    require(max(d//max(1,1 if d<minimum else d//2+1) for d in range(1,degree+1))==7,"Dispatch")
    # A same-axis self group has two ordered contributions per unordered pair.
    # Verify every sign split through 128 and both capacity extremes.
    for m in (*range(1,129),3199,3200,9599,9600):
        for a in range(m+1):
            c=m-a
            require(a*(a-1)+c*(c-1)+2*a*c==m*(m-1),"Pair accounting")
    # Opposite signed products must be shifted before multiplying by counts.
    require(1//4+(-1)//4==-1 and (1-1)//4==0,"Rounding witness")
    return dict(max_degree=degree,temporary_words=3*degree,matrix_words=520**2,
                max_abs_pivot_sum=peak,extra_static_bytes=0,uncompressed_degree_bound=7,
                family={str(t):dict(raw_pairs=(2*t)*(2*t-1)//2+4*t*(t-1)//2,distinct_cross_pairs=1,
                                    clauses=2*t) for t in (8,16,64,256,900,1600)})


def check_products(study,control):
    winner=panel.choice()
    require(study["scores"]==search.score(study["training"],b.ROUTES) and
            study["prior_controls"]==read("phase_search")["controls"]["aggregate"] and
            study["setup_and_products"]==search.REPEAT==4,"Search")
    for route in b.ROUTES:
        text=b.vectors(route)
        require(digest(text.encode())==study["images"][route]["source"] and
                digest((text+limits.OBSERVE).encode())==control["images"][route]["source"],"Product code")
    for (n,rows),row in zip(limits.cases(),control["rows"],strict=True):
        require(row[:2]==[n,len(rows)] and all(len(bytes.fromhex(x))==32 for x in row[2:]),"Limits")
    seen=set()
    for held,shapes in enumerate((search.TRAIN,search.HOLD)):
        rows=study["held" if held else "training"]
        keys=("r2",WINNER,winner) if held else search.NAMES
        for i,(shape,row) in enumerate(zip(shapes,rows,strict=True)):
            seed=search.SEED+100*held+i
            packet=search.data_for(shape,seed)[-1]
            idx=0 if held and i==len(shapes)-1 else i
            require(row["packet"]==packet and packet not in seen and row["shape"]==list(shape) and
                    row["seed"]==seed and row["orders"]==search.orders(keys,idx),"Product plan")
            seen.add(packet)
            for t,mode in zip(row["tests"],search.p.MODES,strict=True):
                require(t["mode"]==mode and t["oracle"] is (not (held and i==len(shapes)-1))
                        and len(bytes.fromhex(t["answer"]))==32 and set(t["ns"])==set(keys) and
                        all(len(v)==4 and all(0<prep<total for prep,total in v) for v in t["ns"].values()),"Clock")
    return winner


def check_solver(study,control,guest):
    require(study["stats"]==panel.stats(study["rows"]) and study["orders"]==panel.orders() and
            study["route"]==control["route"]==guest["route"]==panel.choice(),"Panel summary")
    require(study["images"]["r2"]==read("check_phase")["images"]["r2"] and
            all(control["images"][k]==study["images"][k] for k in tests.NAMES[:-1]),"Native control")
    seen={r["packet"] for f in ("basis_search","basis_time","basis_confirm","check_phase") for r in read(f)["rows"]}
    totals=sum(study["build_ns"].values())
    for i,(row,shape) in enumerate(zip(study["rows"],panel.SHAPES,strict=True)):
        job,_=panel.fixture(i)
        wire,tape,diag=row["answers"]
        require(digest(job.pkt)==row["packet"] and row["packet"] not in seen and row["seed"]==panel.SEED+i
                and row["shape"]==list(shape) and row["unseeded"]==(i%3==1) and tape==digest(job.primary)
                and diag!=digest(job.diag) and len(bytes.fromhex(wire))==len(bytes.fromhex(diag))==32,
                "Whole solver inputs")
        seen.add(row["packet"])
        require(set(row["ns"])==set(panel.NAMES) and all(len(v)==4 and all(
                x["verified"]>=x["callback"]+x["reader"] and min(x["callback"],x["reader"])>0 for x in v)
                for v in row["ns"].values()),"Clock")
        require(row["report"]["n_vars"]==shape[1] and int(shape[-1])<=row["report"]["final_unsat"]<=shape[2],
                "Solver result")
        totals+=row["generation"]+sum(x["verified"] for v in row["ns"].values() for x in v)
    require(totals<study["elapsed_ns"] and control["extra"]==[r["packet"] for r in study["rows"]] and
            control["unchanged"]==39 and control["rejected"]==100 and
            control["cubes"]==[r["packet"] for r in read("check_basis")["cubes"]],"Solver controls")
    for r,c in zip(control["recovery"]["rows"],z.CODES,strict=True):
        require(r["op"]==c and [row[1:3] for row in r["negative"]]==
                [[2,0],[2,0],[2,0],[2,2],[4,1],[8,1]],"Stage recovery")
    require(guest["pairs"]==[[c,digest(p),answer] for c,_,p,_,answer in live.extra()] and
            guest["registry"]==digest(z.core().encode()),"Guest cases")
    for k in tests.NAMES:
        obj=guest["layouts"][k]
        plan,route=tests.method(k,study["route"])
        expected=dict(z.PRIOR[WINNER]["symbols"])
        if k in g.CHECKED:
            expected["v16_store"]=z.size(k)
        require(obj["symbols"]==expected and sum(expected.values())==obj["static_bytes"] and
                digest(b.source(plan,route).encode())==obj["source"],"Changed layout")


def probe():
    from contextlib import ExitStack
    record=runner.pins()
    rows=[]
    with ExitStack() as stack:
        e=b.Candidate(stack,b.DENSE,record["route"])
        require(e.info==record["images"]["compiled"],"Driver image")
        for code in b.native.K2:
            for job in (runner.fan(code),runner.dimacs(b"p cnf 4 1\n1 -2 4 0\n",code)):
                reply,_=e.invoke(job)
                msg=json.loads(reply[0].splitlines()[1])
                answer=runner.envelope(job,msg)
                info=runner.check(job,answer)
                require(info["violations"]==0,"Planted answer")
                try:
                    runner.envelope(job,dict(msg,final_unsat=1))
                except ValueError:
                    pass
                else:
                    raise ValueError("Wrong count accepted")
                rows.append([code,digest(job.pkt),digest(answer)])
    return rows


def report(full=False,retime=False):
    require(__debug__,"Use Python without -O")
    require(previous.report()==read("basis_frontier"),"Previous ledger")
    docs=list(map(read,FILES))
    for doc in docs:
        for name,sha in doc["sources"].items():
            z.build.pin(HERE/name,sha)
    product,control,solver,checked,guest=docs
    route=check_products(product,control)
    check_solver(solver,checked,guest)
    if full:
        require(limits.run()==control and live.preflight()==guest and
                previous.snapshot(tests.run())==previous.snapshot(checked),"Replayed controls")
    if retime:
        rerun=search.run()
        for name in ("training","held"):
            strip=lambda doc:[(r["packet"],[x["answer"] for x in r["tests"]]) for r in doc[name]]
            require(strip(product)==strip(rerun),"Product drift")
        def results(doc):
            rows=[{k:v for k,v in row.items() if k not in ("ns","generation")} for row in doc["rows"]]
            return doc["images"],doc["orders"],doc["route"],rows
        require(results(solver)==results(panel.run()),"Full job drift")
    storage={k:dict(bytes=row["static_bytes"],frame=max(row["frames"].values()))
             for k,row in guest["layouts"].items()}
    aggregate={k:median(sum(r["ns"][k][i]["verified"] for r in solver["rows"]) for i in range(4))
               for k in panel.NAMES}
    pins=(Path(__file__),HERE/"basis_frontier.json",*(HERE/(name+".json") for name in FILES))
    return dict(scope="Native callbacks plus receiver, no guest speed measurement",route=route,
                bounds=bounds(route),product=product["stats"][route],cases=len(control["rows"]),runner=probe(),
                verified_total_ns=aggregate,solver=solver["stats"],recovery=24,legacy=storage,
                host_rss_kib=solver["max_rss_kib"],guest="pending",pairs=len(guest["pairs"]),
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--derive",action="store_true")
    parser.add_argument("--retime",action="store_true")
    args=parser.parse_args()
    out=report(args.full,args.retime)
    if args.derive:
        print(json.dumps(out,sort_keys=True,indent=2))
    else:
        require(out==read("multiplicity_frontier"),"Ledger drift")
        print("PASS",out["route"],out["cases"],"product cases,",out["recovery"],"recoveries")
