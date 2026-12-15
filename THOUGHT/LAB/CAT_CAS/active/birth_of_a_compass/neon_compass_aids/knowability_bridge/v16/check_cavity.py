"""Guarded solver regressions, native OP4 packet oracles and full rollback.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: retain the former full solver controls, guard direct OP4 and reject inconsistent intermediate states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import resource
import struct
from time import perf_counter_ns as now

import check_basis as base
import cavity_stage as stage
import cavity_time as panel
import multiplicity_time as previous
from cavity_time import cg,chosen,oracle,Direct,op,z,require,digest,read,HERE,g,DENSE
from cavity_build import PLANS

SEED=0x75234500


def bad4():
    data=oracle.pack(oracle.draw(SEED,7,29),8,13)
    off=16+2*8
    for length in (0,15,16,30,len(data)-1):
        yield data[:length]
    yield data+b"\0"
    for j in (off,off+2,len(data)-2):
        for v in (0,8,-8,-32768,32767):
            yield data[:j]+struct.pack("<h",v)+data[j+2:]
    for a,b in ((601,1),(600,4097),(0xffffffff,1),(0,1),(1,0xffffffff)):
        yield struct.pack("<2I",a,b)+data[8:]


def stock4():
    yield ([-32768,32767,0],oracle.CUBE),0,0
    yield ([1345],[(1,1,1),(-1,-1,-1)]),6,9
    yield ([0,0,0],[(1,2,3)]),0,9
    yield ([0,32767,-32768,1],[]),8,7
    for j,(n,m,a,b) in enumerate(((5,19,1,1),(10,56,7,8),(18,89,17,16),(29,123,23,21),(32,49,8,6))):
        yield oracle.draw(SEED+300+j,n,m,j<4),a,b


def packets4(engines):
    records=[]
    for i,(problem,a,b) in enumerate(stock4()):
        data=oracle.pack(problem,a,b)
        job=Direct(op.packet(4,data,SEED+i,"cv_oracle"),i%2==0)
        clean,_=oracle.solve(problem,job.primary,a,b,4)
        corrupted,restored=oracle.solve(problem,job.diag,a,b,4,True)
        _,skipped=oracle.solve(problem,restored,8,0,4,False,True)
        require(restored==job.diag and restored!=skipped,"Oracle diagnostic")
        for e in engines.values():
            e.entry[2](0xa5 if i%2 else 0x5a)
            (wire,primary,diag),_=e.invoke(job)
            msg=json.loads(wire.splitlines()[1])
            panel.verify4(job,problem,wire)
            expected=(msg["initial_unsat"],msg["after_bethe_unsat"],msg["final_unsat"],
                      *(1 if x=="1" else -1 for x in msg["witness"]))
            require(clean==expected and msg["corrupt_tape_unsat"]==corrupted[2] and
                    primary==job.primary and diag==skipped,"OP4 model")
            value=[digest(job.pkt),digest(wire),digest(diag)]
            if len(records)==i:
                records.append(value)
            require(records[i]==value,"OP4 layout drift")
    return records


def run():
    start=now()
    mode=chosen()
    old=read("check_basis")
    timed=read("cavity_time")
    require(timed["mode"]==mode,"Winner")
    with ExitStack() as stack:
        engines={plan:cg.Candidate(stack,plan,mode) for plan in PLANS}
        images={k:e.info for k,e in engines.items()}
        require(images[DENSE]==timed["images"]["checked"],"Changed image")
        direct=packets4(engines)
        bad=[]
        for data in bad4():
            for e in engines.values():
                require(e.entry[1](4,data,len(data))==0,"Malformed OP4 accepted")
            bad.append(digest(data))
        require(len(set(bad))==26,"Rejection count")
        recovery=stage.run(stack)
        same,rejected=base.unchanged(engines)
        require(same==old["unchanged"] and rejected==old["rejected"],"Previous suite")
        cubes=[]
        for i,case in enumerate(old["cubes"]):
            job,data=base.cube(i)
            for e in engines.values():
                answer,_=e.invoke(job)
                g.check(job.code,data,answer[0],True)
                require(base.details(job,data,answer)==case["corrected"],"Cube drift")
            cubes.append(case["packet"])
        packets=[]
        for i,row in enumerate(read("multiplicity_time")["rows"]):
            job,data=previous.fixture(i)
            for e in engines.values():
                answer,_=e.invoke(job)
                require(base.hashes(answer)==row["answers"] and
                        g.check(job.code,data,answer[0],row["shape"][-1])==row["report"],"Prior panel")
            packets.append(row["packet"])
        for i,row in enumerate(timed["rows"]):
            job,problem=panel.fixture(i)
            require(row["packet"]==digest(job.pkt),"Changed fixture")
            for e in engines.values():
                answer,_=e.invoke(job)
                require(base.hashes(answer)==row["answers"] and
                        panel.verify(job,problem,answer[0],row["shape"][-1])==row["report"],"Fresh panel")
            packets.append(row["packet"])
    pins=("check_cavity.py","cavity_stage.py","basis_stage.py","check_basis.json","check_basis.py",
          "check_cavity_steps.json","cavity_time.json","multiplicity_time.json","multiplicity_time.py")
    return dict(mode=mode,images=images,direct=direct,bad=bad,recovery=recovery,unchanged=len(same),
                rejected=len(rejected),cubes=cubes,packets=packets,elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
