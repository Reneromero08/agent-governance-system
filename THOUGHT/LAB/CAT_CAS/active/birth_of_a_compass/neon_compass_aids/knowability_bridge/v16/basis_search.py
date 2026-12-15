"""Time complete signed-triple solver callbacks, including the public check.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: select a computation order for each exact basis representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_search.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import basis_build as z
from basis_build import METHODS,phase,native,read,digest,require,HERE,op,WINNER,build

# Tune computation order separately in each space class. Larger space is
# admissible when it beats the smaller bank by at least five percent.
CASES=((22,132,484,True),(29,368,980,False),(24,414,1644,True),(40,487,2558,True),(22,520,3100,True))
SEED=0x4b431000
NAMES=(WINNER,*METHODS)


def orders(i):
    m=(i*3)%len(NAMES)
    a=NAMES[m:]+NAMES[:m]
    return [list(a),list(a[::-1])]


def fixture(shape,seed,arbitrary=False):
    code,n,m,hard=shape
    data=phase.problem(code,n,m,seed,hard)
    packet=op.packet(code,data,seed,"basis"+str(seed))
    return native.Job(packet,None,arbitrary),data


def sample(engine,case,data,hard):
    start=now()
    reply,callback=case.invoke(engine) if isinstance(engine,tuple) else engine.invoke(case)
    solved=now()
    report=phase.verify(case.code,data,reply[0],hard)
    end=now()
    require(solved-start>=callback>0 and end>solved,"Timer")
    return reply,report,dict(callback=callback,verified=end-start,reader=end-solved)


def compile_all(stack,names):
    engines,images,clocks={},{},{}
    for k in names:
        start=now()
        if k in ("r2",WINNER):
            engines[k],images[k]=native.compile_host(stack,k)
            require(images[k]==read("check_phase")["images"][k],"Changed parent")
        else:
            engines[k]=z.Candidate(stack,k)
            images[k]=engines[k].info
        clocks[k]=now()-start
    return engines,images,clocks


def select(rows):
    # Median full-panel totals in the two directions.
    costs={k:median(sum(r["ns"][k][j]["verified"] for r in rows) for j in range(2)) for k in NAMES}
    best={p:min((k for k in METHODS if k.startswith(p)),key=costs.get) for p in ("prefix","bitmap")}
    small,fast=best.values()
    choice=fast if costs[fast]*100<=95*costs[small] else small
    return dict(scores=costs,by_format=best,method=choice)


def run():
    start=now()
    with ExitStack() as stack:
        engines,images,build_ns=compile_all(stack,NAMES)
        rows=[]
        for i,shape in enumerate(CASES):
            seed=SEED+i
            case,data=fixture(shape,seed)
            reference=None
            times={k:[] for k in NAMES}
            for order in orders(i):
                for k in order:
                    result,report,ns=sample(engines[k],case,data,shape[3])
                    if reference is None:
                        reference=result
                    require(reference==result,"Training mismatch "+str((k,i)))
                    times[k].append(ns)
            rows.append(dict(shape=list(shape),seed=seed,packet=digest(case.pkt),orders=orders(i),ns=times,
                             answers=[digest(r) for r in reference],report=report))
    files=(Path(__file__),*(HERE/k for k in ("basis_build.py","basis_store.h","basis_codec.h","basis_pair.h",
        "phase_build.py","phase_store.h","phase_product.h","phase_preflight.json","check_phase.py","check_phase.json",
        "native_phase.py","native_math.py","phase_frontier.json")))
    return dict(scope="Native full calls on prepared packets, including independent public checks",
                rows=rows,selection=select(rows),images=images,build_ns=build_ns,elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


def choice():
    doc=read("basis_search")
    for k,h in doc["sources"].items():
        build.pin(HERE/k,h)
    require(doc["selection"]==select(doc["rows"]),"Changed choice")
    return doc["selection"]


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
