"""Require transcript and both tape digests or reproduce the stale score.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: correct skipped refinement under steering and independently count every clause
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_basis.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import random
import resource
import struct
import time

import basis_guard as g
from basis_guard import z,phase,require,digest,HERE
from basis_build import native,op,read

# op, complete cubes, adaptive flag, bus mode (-1 standalone), extra clauses.
# A complete cube forces one violation, regardless of the proposal.
CASES=((22,346,0,-1,0),(24,346,0,-1,0),(29,346,1,-1,0),(29,346,0,-1,0),
       (40,346,0,-1,0),(22,345,0,-1,0),(24,345,0,-1,0),
       (22,400,0,2,0),(24,370,1,0,46),(24,372,1,2,57),(29,355,1,0,190),
       (29,355,1,2,0))
SEED=0x4b434000


def cube(i):
    code,count,adaptive,mode,extra=CASES[i]
    seed=SEED+i
    n=96
    r=random.Random(seed)
    clauses=[]
    for _ in range(count):
        triple=r.sample(range(1,n+1),3)
        clauses.extend(tuple(s*x for s,x in zip(signs,triple,strict=True))
                       for signs in itertools.product((-1,1),repeat=3))
    clauses.extend(tuple(x*r.choice((-1,1)) for x in r.sample(range(1,n+1),3)) for _ in range(extra))
    r.shuffle(clauses)
    size=248 if code==40 else 24
    head=phase.problem(code,n,len(clauses),seed,True,adaptive)[:size]
    data=head+b"".join(struct.pack("<3h",*row) for row in clauses)
    pkt=op.packet(code,data,seed,"cube"+str(seed))
    bus=None if mode<0 else (*phase.BUS[:3],mode,*phase.BUS[4:])
    return native.Job(pkt,bus,bus is not None),data


def stale(i):
    code,count,adaptive,mode,_=CASES[i]
    return count>345 and (code in (22,24) or (code==29 and adaptive and mode<2))


def hashes(values):
    return list(map(digest,values))


def details(job,body,result):
    wire,p,d=result
    msg=json.loads(wire.splitlines()[1])
    u=phase.ritz.violations(job.code,body,msg["witness"])
    info=dict(digests=hashes(result),count=u,reported=msg["final_unsat"],raw=msg["k2_best_raw_unsat"],
              bethe=msg["after_bethe_unsat"],fallback=msg.get("raw_fallback",False),
              witness=msg["witness"],diagnostic_changed=d!=job.diag)
    if job.base is not None:
        bus=[v^b for v,b in zip(struct.unpack_from("<8I",p,16000),job.base,strict=True)]
        info.update(bus=bus)
        if job.code in (22,24,29):
            require(bus[7]==(msg["cycles_used"]<<8)|(msg["final_unsat"]&255),"Routed residual")
    return info


def malformed():
    yield from phase.bad_packets()
    for code in native.K2:
        yield code,phase.problem(code,18,80,23,True)+b"\0"


def unchanged(engines):
    parent=read("check_phase")
    bad=[]
    for code,body in malformed():
        for engine in engines.values():
            require(engine.entry[1](code,body,len(body))==0,"Admitted a malformed job")
        bad.append([code,digest(body)])
    rows=[]
    for spec,old in zip(phase.plan(),parent["rows"],strict=True):
        cat,code,seed,body,bus,arb,hard=spec
        job=native.Job(op.packet(code,body,seed,"phase"+str(seed)),bus,arb)
        require(digest(job.pkt)==old["packet"],"Changed input")
        expected=[old[k] for k in ("reply","primary","diag")]
        for engine in engines.values():
            if arb:
                engine.entry[2](0x55 if hard else 0xaa)
            reply,_=engine.invoke(job)
            require(hashes(reply)==expected and g.check(code,body,reply[0],hard)==old["report"],"Changed "+cat)
        rows.append([old["packet"],*expected])
    return rows,bad


def verify_cube(i,job,body,original,new):
    code,count,_,_,extra=CASES[i]
    m=8*count+extra
    old=details(job,body,original)
    fixed=details(job,body,new)
    g.check(code,body,new[0],True)
    require(fixed["fallback"]==bool(stale(i)) and count<=fixed["count"]<=count+extra,"Cube oracle")
    if stale(i):
        require(old["reported"]==old["bethe"]==m and old["count"]<m and old["witness"]=="1"*96 and
                old["raw"]==fixed["raw"]==fixed["count"] and fixed["bethe"] is None,"Stale residual")
        try:
            phase.verify(code,body,original[0],False)
        except ValueError as exc:
            require(str(exc)=="Bad residual count","Unexpected refusal")
        else:
            raise ValueError("Stale witness escaped")
    else:
        require(original==new and old["count"]==count,"Unnecessary drift")
    return dict(case=list(CASES[i]),packet=digest(job.pkt),original=old,corrected=fixed)


def run():
    start=time.perf_counter_ns()
    with ExitStack() as stack:
        ref,im=native.compile_host(stack,"r2")
        require(im==read("check_phase")["images"]["r2"],"Reference changed")
        engines={k:z.Candidate(stack,k,change=g.harden) for k in g.CHECKED}
        same,bad=unchanged(engines)
        rows=[]
        for i in range(len(CASES)):
            job,data=cube(i)
            old,_=job.invoke(ref)
            results=[e.invoke(job)[0] for e in engines.values()]
            require(results[0]==results[1],"Formats disagree")
            rows.append(verify_cube(i,job,data,old,results[0]))
        # Reverse the order so the diagnostic tape cannot rely on the
        # previous job leaving the same candidate in the global soft array.
        for i in reversed(range(len(CASES))):
            if stale(i):
                job,data=cube(i)
                reply,_=engines[g.FAST].invoke(job)
                require(details(job,data,reply)==rows[i]["corrected"],"State leaked between jobs")
    files=(Path(__file__),*(HERE/k for k in ("basis_guard.py","basis_confirm.json","basis_limits.json",
                                             "basis_search.json","check_phase.json")))
    return dict(unchanged=same,rejected=bad,cubes=rows,images=dict(r2=im,**{k:v.info for k,v in engines.items()}),
                elapsed_ns=time.perf_counter_ns()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
