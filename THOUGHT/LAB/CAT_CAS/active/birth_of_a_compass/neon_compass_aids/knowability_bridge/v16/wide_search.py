"""Select a raw stream policy on small, separate inputs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test work versus replay and row hints under the same capacity bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/wide_search.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

import wide_build as w
from wide_build import require,digest,HERE
import wide_verify as proof
from wide_inputs import triples

CASES=((12288,"six"),(32766,"triple"),(49152,"mixed"))
SEED=0x51642000
ORDERS=((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1))


def jobs():
    for i,(n,mode) in enumerate(CASES):
        yield w.packet(n,triples(n,mode,SEED+i),SEED+i)


def sample(engine,pkt):
    start=now()
    raw,ns,admit,plan=engine.invoke(pkt)
    end=now()
    result=proof.verify(pkt,raw)
    finish=now()
    require(admit and end-start>=ns,"Callback clock")
    return raw,result,plan,dict(callback=ns,receiver=finish-end,verified=finish-start)


def select(rows):
    scores=[median(sum(r["ns"][k][j]["verified"] for r in rows) for j in range(len(ORDERS))) for k in range(3)]
    best=min(scores)
    return dict(scores=scores,winner=next(k for k in (1,2,0) if scores[k]<=best*1.02))


def run():
    start=now()
    with ExitStack() as stack:
        builds=[w.Native(stack,k) for k in range(3)]
        ready=now()
        rows=[]
        for pkt in jobs():
            truth=None
            schedules=[None]*3
            times=[[],[],[]]
            for order in ORDERS:
                for k in order:
                    raw,result,plan,t=sample(builds[k],pkt)
                    if truth is None:
                        truth=raw,result
                    require((raw,result)==truth,"Search result changed")
                    if schedules[k] is None:
                        schedules[k]=plan
                    require(schedules[k]==plan and (k!=0 or all(p[0]==0 for p in plan)),"Changed program")
                    times[k].append(t)
            rows.append(dict(packet=digest(pkt),frame=digest(raw),result=result,plans=schedules,ns=times))
        files=(Path(__file__),*(HERE/name for name in ("wide_inputs.py","wide_build.py","wide_power.h",
            "wide_arena.h","wide_solver.h","wide_verify.py","scale_guest.h","scale_build.py","compact_build.py",
            "sparse_repair.h","sparse_solver.h","scale_verify.py","span_frontier.json")))
        return dict(scope="Native S641 policy calibration on three known formulas",orders=ORDERS,
                    images=[k.image for k in builds],rows=rows,selection=select(rows),build_ns=ready-start,
                    elapsed_ns=now()-start,sources={x.name:digest(x.read_bytes()) for x in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
