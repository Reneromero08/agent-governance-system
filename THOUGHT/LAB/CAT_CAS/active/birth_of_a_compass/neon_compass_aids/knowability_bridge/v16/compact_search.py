"""Select a memory-bounded schedule, then compare unseen paired jobs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/compact_search.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import compact_build as d
from compact_build import b,require,digest,HERE,PRIOR,DEFAULT
import check_scale_guest as g

CONFIGS={
    "revisit":(2,8,1,0,0),
    "stacked":(2,8,1,1,0),
    "linear":(2,32,1,1,0),
    "hints":(2,32,1,1,1),
    "uncached":(0,0,1,1,2),
    "first":(1,0,1,1,2),
    "zeros":(2,0,0,1,2),
    "both":(2,0,1,1,2),
}
TUNE=(7,12,13,22)
FRESH=((520,3200,"random"),(16641,16641,"cube"),(16641,33282,"regular"),
       (32766,32766,"regular"),(32767,32767,"random"))
SEED=0x434d0000
ORDERS=(("old","new"),("new","old"),("new","old"),("old","new"))


def inputs():
    for i,(n,m,kind) in enumerate(FRESH):
        seed=SEED+i
        yield b.packet(n,g.solver.problem(n,m,seed,kind),seed)


def sample(entry,pkt):
    start=now()
    wire,ns,allowed=b.invoke(entry,pkt)
    recv=now()
    proof=g.proof.verify(pkt,wire)
    finish=now()
    require(allowed and finish-start>=ns+finish-recv,"Timing")
    return wire,proof,dict(callback=ns,receiver=finish-recv,verified=finish-start)


def scores(times):
    return {k:median(sum(t["verified"] for t in v) for v in r) for k,r in times.items()}


def tune():
    jobs=[(i,g.packet(r)) for i,(r,_) in enumerate(g.samples()) if i in TUNE]
    times={k:[] for k in CONFIGS}
    images,build,counters={},{},{}
    for order in (list(CONFIGS),list(reversed(CONFIGS))):
        for k in order:
            with ExitStack() as stack:
                start=now()
                a=d.Native(stack,CONFIGS[k])
                build.setdefault(k,[]).append(now()-start)
                require(images.setdefault(k,a.image)==a.image,"Compiler drift")
                round_times=[]
                count=[]
                for i,pkt in jobs:
                    wire,proof,t=sample(a.entry,pkt)
                    require(PRIOR["cases"][i]["result"]==proof and digest(wire)==PRIOR["cases"][i]["frame"],k)
                    round_times.append(t)
                    count.append(a.stats())
                times[k].append(round_times)
                require(counters.setdefault(k,count)==count,"Changed schedule")
    summary=scores(times)
    winner=min(summary,key=summary.get)
    return dict(jobs=list(TUNE),config={k:list(v) for k,v in CONFIGS.items()},times=times,images=images,
                counters=counters,build_ns=build,scores=summary,winner=winner)


def ratios(times,metric):
    return [a[metric]/b[metric] for a,b in zip(times["old"],times["new"],strict=True)]


def results(rows):
    ans={}
    for name in ("callback","verified"):
        total=[sum(r["times"]["old"][i][name] for r in rows)/
               sum(r["times"]["new"][i][name] for r in rows) for i in range(len(ORDERS))]
        ans[name]=dict(batch=total,median=median(total),shapes=[median(ratios(r["times"],name)) for r in rows])
    return ans


def confirm():
    with ExitStack() as stack:
        start=now()
        old,orig=b.native(stack)
        ready=now()
        new=d.Native(stack)
        end=now()
        require(orig==PRIOR["images"]["main"],"Original callback")
        rows=[]
        for j,pkt in enumerate(inputs()):
            require(digest(pkt) not in {c["packet"] for c in PRIOR["cases"]},"Holdout overlap")
            expected=None
            times={"old":[],"new":[]}
            for order in ORDERS:
                for k in order:
                    wire,proof,t=sample(old if k=="old" else new.entry,pkt)
                    if expected is None:
                        expected=wire,proof
                    require((wire,proof)==expected,"Unseen disagreement")
                    times[k].append(t)
            rows.append(dict(packet=digest(pkt),frame=digest(wire),proof=proof,seed=SEED+j,shape=list(FRESH[j]),
                             counters=new.stats(),times=times))
        return dict(old=orig,new=new.image,build_ns=[ready-start,end-ready],rows=rows,summary=results(rows))


def run():
    start=now()
    study=tune()
    # Freeze the predeclared production choice even if another plan wins on
    # a repeat. The original selection is checked in the retained receipt.
    held=confirm()
    files=(Path(__file__),*(HERE/n for n in ("compact_build.py","compact_arena.h","compact_power.h",
          "compact_solver.h","check_scale_guest.py","check_scale_guest.json","phase_preflight.json","scale_frontier.json")))
    return dict(scope="Native host callbacks. Identical OP63 packet, compiler options, host checks and proof code.",
                selection=study,held=held,frozen=list(DEFAULT),sources={p.name:digest(p.read_bytes()) for p in files},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
