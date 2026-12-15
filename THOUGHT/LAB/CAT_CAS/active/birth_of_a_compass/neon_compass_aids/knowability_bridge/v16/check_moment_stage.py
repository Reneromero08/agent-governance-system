"""Check completion, failure, in-place retries and native stage costs on three policies.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: replay routed callbacks and inspect every primary byte after accepted and rejected stages
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: encode moments, disturb the occupied tape, solve for errors and check full restoration
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_moment_stage.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import itertools
import json
import resource
import statistics
from time import perf_counter_ns

import moment_policy as policy
import moment_trials as oracle
import moment_cases as cases
from moment_policy import POLICIES,KEY,stage,HERE,read,digest,require

SOURCES=("check_moment_stage.py","moment_cases.py","moment_policy.py","moment_build.py","moment_restore.h",
         "moment_trials.py","moment_trials.json","moment_layout.json","seed_restore.h","transfer_stage.py",
         "cavity_stage.py","basis_stage.py","check_transfer.json","transfer_guest_plan.json")


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items() if k!="reject_ns"}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return x


def fixture(code,kind):
    job,problem=stage.cs.direct() if code==4 else (stage.cs.stage.packet(code,20),None)
    if kind!="arbitrary":
        raw,_=stage.cb.op.tapes(0x779e0000+code)
        raw=cases.begin(raw,kind)
        # The actual mutable bus is already different from the generator.
        job.primary=raw[:16000]+job.primary[16000:16032]+raw[16032:]
        job.bind=hashlib.sha256(job.primary[:16000]).digest()+job.bind[32:]
        job.args=(*job.args[:4],job.bind,*job.args[5:])
    return job,problem


def invoke(e,job,case,primary=None):
    e.set(case)
    for target,raw in ((job.t,job.primary),(job.d,job.diag),(job.out,bytes(16384))):
        if target is job.t and primary is not None:
            require(bytes(target)==job.left+primary+job.right,"Unexpected retry preimage")
            continue
        c.memmove(target,job.left+raw+job.right,16448)
    start=perf_counter_ns()
    n=e.entry[0](*job.args)
    ns=perf_counter_ns()-start
    require(0<n<=16384 and bytes(job.data)==job.left+job.pkt+job.right,"Packet")
    t,d,out=map(bytes,(job.t,job.d,job.out))
    require(all(v[:32]==job.left and v[-32:]==job.right for v in (t,d,out)) and
            out[32+n:-32]==bytes(16384-n),"Red zone or output length")
    return (out[32:32+n],t[32:-32],d[32:-32]),ns


def challenge(engines):
    records=[]
    for code in stage.cg.CODES:
        for kind in ("arbitrary",*cases.PARTS):
            job,problem=fixture(code,kind)
            before=job.primary
            good=engines["snapshot"].good(job,problem)
            require(all(e.good(job,problem)==good for e in engines.values()),"Positive disagreement")
            data=[]
            for case in cases.CASES:
                row={}
                for name,e in engines.items():
                    target,flags=cases.expected(before,case,name,kind)
                    reply,_=invoke(e,job,case)
                    require(e.flags()==flags and e.done()==1 and reply[0]==good[0] and reply[2]==good[2]
                            and reply[1]==target,"Fault "+str((code,kind,case,name,e.flags(),flags)))
                    # Only the dispatcher can commit a stage. A valid tentative
                    # answer must be discarded and must not reach a successor.
                    row[name]=[flags,digest(reply[1])]
                    if target==before:
                        retry,_=invoke(e,job,0,primary=before)
                        require(e.flags()==e.done()==1 and retry==good,"In-place retry")
                data.append(dict(case=case,outcome=row))
            records.append(dict(code=code,kind=kind,initial=digest(before),packet=digest(job.pkt),
                                normal=list(map(digest,good)),faults=data))
    return records


def timed(engines):
    # Time only the native stage including entry validation, callback,
    # serialization and rollback. Check every result outside that timer.
    orders=list(itertools.permutations(POLICIES))
    rows=[]
    for code in (4,11,22):
        for kind in ("generator","arbitrary"):
            job,problem=fixture(code,kind)
            expected=engines["snapshot"].good(job,problem)
            for case in (0,16):
                values={k:[] for k in POLICIES}
                for order in orders*3:
                    for name in order:
                        e=engines[name]
                        if case:
                            dt=e.reject(job,case)["reject_ns"]
                        else:
                            answer,dt=invoke(e,job,0)
                            require(e.flags()==e.done()==1 and answer==expected,"Timed success")
                        require(dt>0,"Clock")
                        values[name].append(dt)
                rows.append(dict(code=code,kind=kind,fault=case,ns=values,
                                 median_ns={k:statistics.median(v) for k,v in values.items()}))
    return dict(orders=orders,repeats=3,rows=rows)


def run():
    require(__debug__,"No optimization")
    old=read("check_transfer")
    for rec in (old,read("transfer_guest_plan")):
        for name,pin in rec["sources"].items():
            require(digest((HERE/name).read_bytes())==pin,"Changed "+name)
    require(policy.m.layout()==read("moment_layout"),"Layout")
    with ExitStack() as stack:
        require(oracle.run(stack)==read("moment_trials"),"Standalone replay")
    previous={}
    for key,record in old["recovery"].items():
        with ExitStack() as stack:
            base=stage.source(key)
            out={}
            for name in POLICIES:
                e=stage.Checked(stack,key,image=policy.policy(base,name))
                now=stage.exercise(e)
                require(clean(now["rows"])==clean(record["rows"]) and
                        (name!="snapshot" or now["image"]==record["image"]),"Earlier fault panel "+name)
                out[name]=now["image"]
            previous[key]=dict(build=out,cases=sum(len(t["prior"])+len(t["failures"]) for t in record["rows"]))
        print("Matched",key,previous[key]["cases"],flush=True)
    require(sum(v["cases"] for v in previous.values())==147,"Coverage")
    with ExitStack() as stack:
        src=stage.source(KEY)
        engines={name:stage.Checked(stack,KEY,image=cases.inject(policy.policy(src,name),name,"fault","fault>=19U"))
                 for name in POLICIES}
        injected={k:e.info for k,e in engines.items()}
        rows=challenge(engines)
    with ExitStack() as stack:
        engines={name:stage.Checked(stack,KEY,image=policy.policy(src,name)) for name in POLICIES}
        times=timed(engines)
    failed={name:sum(bool(t["outcome"][name][0]&2) for row in rows for t in row["faults"]) for name in POLICIES}
    require(failed==dict(snapshot=0,bounded=196,hybrid=154),"Incomplete damage matrix")
    return dict(sources={k:digest((HERE/k).read_bytes()) for k in SOURCES},prior=previous,
                trials=rows,images=injected,cases=cases.CASES,unrestored=failed,timing=times,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    from moment_reference import scratch
    dest=scratch()/"moment_stage.json"
    data=run()
    with dest.open("x") as f:
        json.dump(data,f,sort_keys=True,separators=(",",":"))
        f.write("\n")
    print("PASS",dest,data["unrestored"])
