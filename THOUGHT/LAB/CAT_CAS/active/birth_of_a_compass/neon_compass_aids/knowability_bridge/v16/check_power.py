"""Verify every normalized and raw OP11 stage A coordinate on multiple input families.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test problem size, dirty accumulation and adverse schedules against two independent controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured pair dimension in a single numerical component
CARRIER: catalytic_tape
GEOMETRY: 4000 working words and 96 reserved words on an arbitrary host tape
TAPE-NATIVE LOOP: read, accumulate, extract, undo and check bytes and numerical values after every iteration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_power.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
from time import perf_counter_ns as now

import power_pairs as p
from power_pairs import HERE,digest,require,U32,np

SEED=0x504f5700
ROUNDS=12
BASE=520*519//2
SMALL=((3,0,"random"),(16,12,"overlap"),(23,122,"random"),(45,45,"regular"),
       (96,192,"regular"),(337,611,"random"),(519,519,"regular"),(520,3200,"random"))
LARGE=((2049,2049,"regular"),(8193,8193,"regular"),(16641,16641,"regular"),
       (16641,16641,"random"),(16641,33282,"regular"),(32766,32766,"regular"))
BAD={1:-10,2:1,3:-10,4:-11}


def preflight():
    src=p.source()
    p.ritz.compile_unit(src)
    opts=[x for x in p.ritz.flags() if x!="-Werror"]
    out=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=src,
                       text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=60)
    frames={}
    for part in out.stderr.split("In function ")[1:]:
        name=part.splitlines()[0].split("'")[1]
        size=re.search(r"stack usage (?:is|might be) (\d+) bytes",part)
        if size:
            frames[name]=int(size[1])
    require("pp_step" in frames and "pp_plan" in frames and ".comm" not in out.stdout,"32-bit standalone storage")
    return dict(frames=frames,assembly=digest(out.stdout.encode()),source=digest(src.encode()))


def tape_for(seed):
    return hashlib.shake_256(b"op11 power"+struct.pack("<I",seed)).digest(16384)


def case(entries,n,m,seed,kind):
    clock=now()
    rows=p.fixture(n,m,seed,kind)
    tape=tape_for(seed)
    input_hash=digest(struct.pack("<3I",n,m,seed)+rows.tobytes())
    init=now()
    job=p.Compact(entries[0],n,rows,tape)
    sized=now()
    require(job.plan()==1,"Plan")
    plan=now()
    mat=job.state()
    used,count,capacity=job.meta
    timings={"inputs":init-clock,"admit_allocate":sized-init,"plan":plan-sized,"step":[],"verification":[]}
    prep=now()
    control=None
    if n<=520 and m<=3200:
        control=p.Original(entries["r2"],n,rows)
        control.plan()
        timings["dense_setup"]=now()-prep
        timings["dense_step"]=[]
    start=now()
    oracle=p.Oracle(entries["stream"],n,rows)
    require(used==2*len(oracle.p),"Directed term count")
    job.verify(rows,tape)
    hashes=[oracle.check(mat,control,True)]
    terms=job.terms.sha()
    timings["independent_setup"]=now()-start
    stats=[]
    for i in range(ROUNDS):
        def dense_step():
            before=now()
            control.step()
            timings["dense_step"].append(now()-before)
        if control and i%2==0:
            dense_step()
        stamp=now()
        status=job.step(i)
        timings["step"].append(now()-stamp)
        require(status==1,"Invalid round "+str(status))
        if control and i%2==1:
            dense_step()
        stamp=now()
        total,changed=oracle.step()
        job.verify(rows,tape)
        hashes.append(oracle.check(mat,control))
        require(tuple(job.stats)==(total&0xffffffff,total>>32,changed),"Norm")
        stats.append([total,changed])
        timings["verification"].append(now()-stamp)
    require(terms==job.terms.sha(),"Term mutation")
    timings["all"]=now()-clock
    return dict(n=n,m=m,kind=kind,seed=seed,input=input_hash,tape=digest(tape),terms=terms,
                dimension=oracle.size,used=used,active=count,capacity=capacity,states=hashes,stats=stats,
                peak_y=oracle.largest,dense=control is not None,buffers=job.costs(),
                oracle_arrays=oracle.allocated(),ns=timings)


def malformed(entry):
    size,_,_=entry
    n=19
    head=(U32*4096)()
    cases=[]
    def test(n,m,buf,words,expected):
        result=size(n,m,buf,len(buf),head,words)
        require(result==expected,"Preflight error "+str((result,expected)))
        cases.append([n,m,digest(buf),words,result])
    b=struct.pack("<3h",1,2,-3)
    for vars_,m,buf,w in ((2,1,b,20),(32768,1,b,20),(n,65537,b,20),(n,1,b[:-1],20),(n,1,b,19)):
        test(vars_,m,buf,w,-1)
    for value in (0,20,-20,-32768,-2,3):
        test(n,1,struct.pack("<3h",value,2,-3),20,-2)
    test(n,256,b*256,20,-3)
    test(300,10000,b"".join(struct.pack("<3h",i,i+1,i+2)*100 for i in range(1,301,3)),301,-4)
    rows=p.fixture(20,100,SEED,"random")
    job=p.Compact(entry,20,rows,tape_for(SEED))
    job.cap-=1
    require(job.plan()==-5 and not any(job.meta),"Short capacity")
    job.verify(rows,tape_for(SEED))
    return dict(shape=cases,short_capacity=True)


def faults(entries):
    rows=p.fixture(31,103,SEED+69,"random")
    answer=p.Oracle(entries["stream"],31,rows)
    answer.step()
    cases=[]
    for tape in (tape_for(SEED+69),b"\xff"*16384):
        for name,expected in BAD.items():
            job=p.Compact(entries[name],31,rows,tape)
            require(job.plan()==1,"Fault setup")
            start=now()
            rc=job.step(0)
            ns=now()-start
            restored=c.string_at(job.tape.addr,16384)==tape
            require(rc==expected and restored==(name!=4),"Recovery or closure")
            for g in job.buffers:
                g.verify()
            if name==2:
                require(not np.array_equal(job.state()[:,2],answer.y),"No adverse value")
                try:
                    answer.check(job.state())
                except ValueError as er:
                    require(str(er)=="Independent formula","Wrong rejection")
                else:
                    raise ValueError("Masked omission passed verification")
            cases.append(dict(fault=name,tape=digest(tape),restored=restored,rc=rc,
                              rejected_by="oracle" if name==2 else "callback",ns=ns))
    return cases


def summary(rows):
    large=[]
    matched=[]
    for row in rows:
        ts=row["ns"]
        ns=sum(ts["step"])
        ready=ts["admit_allocate"]+ts["plan"]
        v=ts["independent_setup"]+sum(ts["verification"])
        if row["dense"]:
            d=sum(ts["dense_step"])
            matched.append(dict(n=row["n"],m=row["m"],kernel_ratio=d/ns,
                                setup_and_rounds_ratio=(d+ts["dense_setup"])/(ns+ready)))
        else:
            large.append(dict(n=row["n"],m=row["m"],kind=row["kind"],dimension=row["dimension"],
                              factor=row["dimension"]/BASE,capacity=row["capacity"],active=row["active"],
                              compact_arrays=sum(row["buffers"].values())-row["buffers"]["guards"]-16384,
                              expanded_xy_only=8*row["dimension"],prepare_ns=ready,rounds_ns=ns,
                              verification_ns=v,all_ns=ts["all"]))
    return dict(matched=matched,scaled=large,rounds=len(rows)*ROUNDS,
                coordinates=sum(r["dimension"] for r in rows)*ROUNDS,
                active_rows=sum(r["active"] for r in rows)*ROUNDS,
                forward_terms=sum(r["used"] for r in rows)*ROUNDS)


def run():
    start=now()
    compiler=preflight()
    files=(Path(__file__),HERE/"power_pairs.py",HERE/"power_pairs.h",HERE/"phase_frontier.json",
           HERE/"native_math.py",HERE/"phase_search.py",p.ritz.LEGACY)
    with ExitStack() as stack:
        entries,images,build={},{},{}
        for name in ("r2","stream",0,*BAD):
            t=now()
            entries[name],images[str(name)]=p.build(stack,name)
            build[str(name)]=now()-t
        refused=malformed(entries[0])
        controls=faults(entries)
        records=[case(entries,n,m,SEED+index,kind) for index,(n,m,kind) in enumerate(SMALL+LARGE)]
    return dict(scope="Native OP11 stage A. No guest, witness search or claim about arbitrary input density.",
                sources={f.name:digest(f.read_bytes()) for f in files},numpy=np.__version__,compiler=compiler,
                images=images,build_ns=build,refused=refused,faults=controls,rows=records,summary=summary(records),
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
