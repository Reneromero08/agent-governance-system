"""Confirm the frozen solver against full tables and the checked two-bank baseline.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/uniform_bench.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from time import perf_counter_ns as now

import uniform_search as study
from uniform_search import u,f,d,b,tune,first,require,HERE,digest
from duplex_bench import ORDERS,time_ratios

SHAPES=(*first.SHAPES[:6],(20256,33282,"random"),first.SHAPES[7],
        (16641,33282,"group32"),(16641,33282,"group48"))
SEED=0x44562000


def choice():
    receipt=json.loads((HERE/"uniform_search.json").read_bytes())
    require(receipt["scores"]==tune.scores(receipt["times"]) and
            receipt["winner"]==study.choose(receipt["scores"]),"Timing decision")
    k=receipt["winner"]
    return study.LABELS.index(k),receipt["images"][k]


def jobs():
    for i,(n,m,kind) in enumerate(SHAPES):
        seed=SEED+i
        rows=tune.grouped(int(kind[5:]),seed) if kind.startswith("group") else tune.g.solver.problem(n,m,seed,kind)
        yield b.packet(n,rows,seed)


def run():
    start=now()
    selection,expect=choice()
    past=json.loads((HERE/"compact_search.json").read_bytes())["held"]["rows"]
    seen={j["packet"] for j in d.PRIOR["cases"]+past+tune.KNOWN["rows"]+study.REFERENCE["rows"]}
    with ExitStack() as stack:
        t0=now()
        tables,image=b.native(stack)
        t1=now()
        old=f.old.Native(stack)
        t2=now()
        model=u.Native(stack,eager=selection)
        t3=now()
        require(model.image==expect and image==d.PRIOR["images"]["main"] and
                old.image==f.TEST["alternating"]["images"]["main"],"Build drift")
        methods=dict(tables=tables,checked=old.entry,selected=model.entry)
        rows=[]
        for i,pkt in enumerate(jobs()):
            require(digest(pkt) not in seen,"Seen input")
            seen.add(digest(pkt))
            result=None
            history=None
            clocks={k:[] for k in methods}
            for order in ORDERS:
                for k in order:
                    wire,cert,ns=tune.search.sample(methods[k],pkt)
                    if result is None:
                        result=wire,cert
                    require((wire,cert)==result,"Unmatched computation")
                    clocks[k].append(ns)
                plans=old.stats(),study.schedule(model)
                if history is None:
                    history=plans
                require(plans==history,"Changed schedule")
            rows.append(dict(case=list(SHAPES[i]),seed=SEED+i,packet=digest(pkt),frame=digest(wire),result=cert,
                             old=plans[0],plan=plans[1],support=json.loads(wire.splitlines()[1])["shape"],ns=clocks))
    files=(Path(__file__),HERE/"uniform_search.json",HERE/"duplex_bench.py")
    return dict(scope="Fresh host trials, three solvers in all six orders for each formula.",
                images=dict(tables=image,checked=old.image,selected=model.image),build_ns=[t1-t0,t2-t1,t3-t2],
                choice=selection,orders=list(map(list,ORDERS)),summary=time_ratios(rows),rows=rows,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={v.name:digest(v.read_bytes()) for v in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
