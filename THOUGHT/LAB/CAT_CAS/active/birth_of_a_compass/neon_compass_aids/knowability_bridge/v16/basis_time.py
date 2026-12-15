"""Compare both fully guarded builds and both controls on new seeds.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure the complete protected solver and its receiver under balanced execution order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_time.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from time import perf_counter_ns as now

import basis_confirm as panel
from basis_confirm import search,require,digest,z,HERE,read,WINNER,native
import basis_guard as g

CASES=((24,173,680,True),(29,356,1356,True),(22,369,1430,True),(40,399,1799,True),
       (24,453,112,False),(29,478,2233,True),(22,520,3200,True))
SEED=0x4b436000


def run():
    start=now()
    names,orders=panel.schedule()
    pins=read("check_basis")["images"]
    require(set(names)=={"r2",WINNER,*g.CHECKED},"Changed finalists")
    seen={r["packet"] for k in ("basis_search","basis_confirm","check_phase") for r in read(k)["rows"]}
    engines,images,build_ns={},{},{}
    rows=[]
    with ExitStack() as stack:
        for k in names:
            t=now()
            if k in g.CHECKED:
                engines[k]=z.Candidate(stack,k,change=g.harden)
                images[k]=engines[k].info
            else:
                engines[k],images[k]=native.compile_host(stack,k)
            build_ns[k]=now()-t
            require(images[k]==(pins[k] if k in pins else read("check_phase")["images"][k]),"Changed build")
        cases=[]
        for i,shape in enumerate(CASES):
            t=now()
            job,data=search.fixture(shape,SEED+i,i%2==1)
            gen=now()-t
            require(digest(job.pkt) not in seen,"Reused packet")
            cases.append((job,data))
            rows.append(dict(shape=list(shape),packet=digest(job.pkt),seed=SEED+i,generate_ns=gen,
                             unseeded=i%2==1,ns={k:[] for k in names}))
        for order in orders:
            for row,(job,data) in zip(rows,cases,strict=True):
                reference=None
                for k in order:
                    e=engines[k]
                    begin=now()
                    reply,callback=job.invoke(e) if k not in g.CHECKED else e.invoke(job)
                    end=now()
                    public=g.check(job.code,data,reply[0],row["shape"][-1])
                    stop=now()
                    require(stop>end and end-begin>=callback>0,"Clock")
                    row["ns"][k].append(dict(callback=callback,verified=stop-begin,reader=stop-end))
                    ids=list(map(digest,reply))
                    if reference is None:
                        reference=reply
                    require(reference==reply and ids==row.setdefault("answers",ids)
                            and public==row.setdefault("report",public),"Mismatch")
    files=(Path(__file__),HERE/"check_basis.json",HERE/"basis_guard.py",HERE/"basis_confirm.py")
    return dict(names=names,orders=orders,images=images,build_ns=build_ns,rows=rows,summary=panel.metrics(names,rows),
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
