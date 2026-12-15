"""Check all selected paths against historical and corrected solver outputs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve prior stage, tape and witness behavior under the selected incidence grouping
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_multiplicity.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
import resource
import time

import basis_stage as stage
import check_basis as base
import multiplicity_time as panel
from multiplicity_time import b,z,g,require,HERE,digest,read,native,DENSE
from basis_build import PTR,U32
from basis_search import WINNER

NAMES=(DENSE,"compiled",g.FAST,g.SMALL)


def method(key,route):
    require(key in NAMES,"Unknown implementation")
    return (DENSE if key=="compiled" else key,None if key==DENSE else route)


def stage_test(stack,route):
    # Apply the same product substitution to the existing test-only stage
    # adapter. Its dispatch, snapshots, bus checks and side effects are retained.
    def inject(s):
        result=stage.adapter(s)
        require(result.count(b.P3)==6,"Stage pivot builders")
        return b.replace(result,(HERE/"phase_product.h").read_text(),
                         b.product(route)).replace(b.P3,b.P3+"\n    mp_prepare(n_vars);")
    class Stage(stage.Stage):
        def __init__(self):
            self.impl=z.Candidate(stack,g.FAST,change=inject)
            u=self.impl.unit
            self.entry=(u.function("host_stage",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),*self.impl.entry[1:])
            self.set=u.function("host_set_fault",None,U32)
            self.flags=u.function("host_flags",U32)
            self.done=self.impl.done
    checked=Stage()
    records=[]
    for i in (2,3,4,5):
        orig,data=panel.fixture(i)
        # The recovery adapter expects unsolved fixtures. Require a complete
        # contradiction cube and two full cycles without changing dimensions.
        n,m=panel.SHAPES[i][1:3]
        off=248 if orig.code==40 else 24
        head=z.phase.problem(orig.code,3,8,panel.SEED+i,True)
        body=data[:off]+head[off:]+data[off+48:]
        pkt=b.op.packet(orig.code,body,panel.SEED+i,"recovery"+str(i))
        job=native.Job(pkt,z.phase.BUS,True)
        good=checked.positive(job)
        failed=[]
        for fault in (3,6,7,8,9,11):
            failed.append(checked.refuse(job,fault))
            require(checked.positive(job)==good,"Failed retry")
        records.append(dict(packet=digest(pkt),op=job.code,n=n,m=m,clean=base.hashes(good),negative=failed))
    return dict(rows=records,image=checked.impl.info)


def run():
    start=time.perf_counter_ns()
    route=panel.choice()
    old=read("check_basis")
    timing=read("multiplicity_time")
    with ExitStack() as stack:
        engines={k:b.Candidate(stack,*method(k,route)) for k in NAMES}
        images={k:e.info for k,e in engines.items()}
        require(all(timing["images"][k]==images[k] for k in NAMES[:-1]),"Build mismatch")
        same,rejected=base.unchanged(engines)
        require(same==old["unchanged"] and rejected==old["rejected"],"Regression")
        cubes=[]
        for i,case in enumerate(old["cubes"]):
            job,data=base.cube(i)
            for k,e in engines.items():
                answer,_=e.invoke(job)
                g.check(job.code,data,answer[0],True)
                require(base.details(job,data,answer)==case["corrected"],"Changed corrected count "+str((i,k)))
            cubes.append(case["packet"])
        packets=[]
        for i,row in enumerate(timing["rows"]):
            job,data=panel.fixture(i)
            reply,_=engines[g.SMALL].invoke(job)
            require(base.hashes(reply)==row["answers"] and
                    g.check(job.code,data,reply[0],row["shape"][-1])==row["report"],"Final prefix answer")
            packets.append(row["packet"])
        recovery=stage_test(stack,route)
    pins=(Path(__file__),*(HERE/k for k in ("basis_stage.py","check_basis.json","multiplicity_time.json",
            "multiplicity_limits.json","multiplicity_search.json","multiplicity_time.py")))
    return dict(images=images,unchanged=len(same),rejected=len(rejected),cubes=cubes,extra=packets,
                recovery=recovery,route=route,elapsed_ns=time.perf_counter_ns()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
