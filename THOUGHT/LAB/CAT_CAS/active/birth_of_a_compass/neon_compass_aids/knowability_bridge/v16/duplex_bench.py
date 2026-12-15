"""Compare the fixed policy with both prior checked host paths on new inputs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/duplex_bench.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import duplex_search as tune
from duplex_search import f,d,b,search,g,require,digest,HERE

SHAPES=(*tune.prior.SHAPES,(16641,33282,"group3"),(19998,33282,"random"),(16641,33282,"group8"))
SEED=0x44550000
ORDERS=tuple(itertools.permutations(("tables","checked","selected")))


def selection():
    receipt=json.loads((HERE/"duplex_search.json").read_bytes())
    require(receipt["scores"]==tune.scores(receipt["times"]) and
            receipt["winner"]==tune.choose(receipt["scores"]),"Unconfirmed selection")
    config=receipt["configs"][receipt["winner"]]
    require(config==list(tune.CONFIGS[receipt["winner"]]),"Plan")
    return receipt,config


def jobs():
    for i,(n,m,kind) in enumerate(SHAPES):
        seed=SEED+i
        rows=(tune.grouped(int(kind[-1]),seed) if kind.startswith("group") else g.solver.problem(n,m,seed,kind))
        yield b.packet(n,rows,seed)


def time_ratios(rows):
    out={}
    for k in ("tables","checked"):
        metrics={}
        for name in ("callback","verified"):
            def rate(subset):
                return [sum(v["ns"][k][r][name] for v in subset)/
                        sum(v["ns"]["selected"][r][name] for v in subset) for r in range(len(ORDERS))]
            totals=rate(rows)
            metrics[name]=dict(batch=totals,median=median(totals),
                original_families=median(rate(rows[:5])),per_job=[median(rate([v])) for v in rows],
                median_times_ns={z:median(sum(v["ns"][z][r][name] for v in rows)
                                          for r in range(len(ORDERS))) for z in (k,"selected")})
        out[k]=metrics
    return out


def run():
    start=now()
    receipt,config=selection()
    earlier=json.loads((HERE/"compact_search.json").read_bytes())
    seen={r["packet"] for r in d.PRIOR["cases"]+earlier["held"]["rows"]+tune.KNOWN["rows"]}
    with ExitStack() as stack:
        t0=now()
        tables,image=b.native(stack)
        t1=now()
        old=f.old.Native(stack)
        t2=now()
        new=f.Native(stack,policy=config[0],width=config[1])
        t3=now()
        require(image==d.PRIOR["images"]["main"] and old.image==tune.KNOWN["images"]["checked"] and
                new.image==receipt["images"][receipt["winner"]],"Build control")
        methods=dict(tables=tables,checked=old.entry,selected=new.entry)
        rows=[]
        for j,pkt in enumerate(jobs()):
            require(digest(pkt) not in seen,"Holdout overlap")
            seen.add(digest(pkt))
            times={k:[] for k in methods}
            truth=None
            expected=None
            for order in ORDERS:
                for k in order:
                    wire,cert,ns=search.sample(methods[k],pkt)
                    if truth is None:
                        truth=wire,cert
                    require(truth==(wire,cert),"Different output")
                    times[k].append(ns)
                plans=(old.stats(),tune.schedule(new))
                if expected is None:
                    expected=plans
                require(expected==plans,"Unstable plan")
            rows.append(dict(case=list(SHAPES[j]),seed=SEED+j,packet=digest(pkt),frame=digest(wire),result=cert,
                             old=plans[0],plan=plans[1],support=json.loads(wire.splitlines()[1])["shape"],ns=times))
        files=(Path(__file__),HERE/"duplex_search.json",HERE/"compact_search.json",HERE/"check_compact.json")
        return dict(scope="Native OP63, six orders per input. Same packet and independent verifier for all three builds.",
                    images=dict(tables=image,checked=old.image,selected=new.image),build_ns=[t1-t0,t2-t1,t3-t2],
                    choice=config,orders=list(map(list,ORDERS)),summary=time_ratios(rows),rows=rows,
                    elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
