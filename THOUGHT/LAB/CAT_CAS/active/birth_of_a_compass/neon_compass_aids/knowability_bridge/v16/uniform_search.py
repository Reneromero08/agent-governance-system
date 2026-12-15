"""Benchmark three timing policies for the same lossless instruction formats.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/uniform_search.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns as now

import uniform24 as u
from uniform24 import f,b,d,p,HERE,digest,require
import duplex_search as tune
import duplex_bench as first

LABELS=("retry","always","predict")
REFERENCE=json.loads((HERE/"duplex_bench.json").read_bytes())
CROSS=json.loads((HERE/"check_duplex.json").read_bytes())


def jobs():
    for i,pkt in enumerate(first.jobs()):
        if i in (2,5,7):
            yield pkt,REFERENCE["rows"][i]["frame"]
    yield b.packet(16641,tune.grouped(32,0x44559900),0x4455aa02),CROSS["branch"][2]["frame"]


def schedule(entry):
    kind,mag=entry.reason(),entry.mag()
    count,pc,ordinary,pairs,single=entry.stats()
    require(kind in range(6) and entry.path()==int(kind==1) and mag<=85 and (kind==1 or not mag),"Policy")
    if kind==1:
        require(2*pairs+ordinary==count and pairs+single==pc and
                (3 if mag else 4)*pc+2*ordinary<=4399384,"Capacity")
    return [kind,mag,count,pc,ordinary,pairs,single]


def choose(scores):
    best=min(scores.values())
    return next(k for k in ("predict","retry","always") if scores[k]<=best*1.015)


def run():
    samples=list(jobs())
    timings={k:[] for k in LABELS}
    build={k:[] for k in LABELS}
    images,schedules={},{}
    for order in (LABELS,LABELS[::-1]):
        for k in order:
            with ExitStack() as st:
                begin=now()
                target=u.Native(st,eager=LABELS.index(k))
                build[k].append(now()-begin)
                require(images.setdefault(k,target.image)==target.image,"Changed host code")
                clocks=[]
                plans=[]
                for pkt,expected in samples:
                    wire,_,ns=tune.search.sample(target.entry,pkt)
                    require(digest(wire)==expected,"Tuning frame")
                    plans.append(schedule(target))
                    clocks.append(ns)
                require(plans==schedules.setdefault(k,plans),"Unstable dispatch")
                timings[k].append(clocks)
    metrics=tune.scores(timings)
    files=(Path(__file__),HERE/"uniform24.py",HERE/"uniform24.h",HERE/"duplex_bench.json",HERE/"check_duplex.json")
    return dict(scope="Verified host timing. Same uniform inputs in opposite orders.",
                jobs=[[digest(pkt),frame] for pkt,frame in samples],images=images,schedules=schedules,
                times=timings,scores=metrics,build_ns=build,winner=choose(metrics),
                sources={x.name:digest(x.read_bytes()) for x in files})


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
