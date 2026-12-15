"""Verify both widths, the checked fallback and shared memory transitions.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_uniform24.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from collections import Counter
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import resource
import struct
from time import perf_counter_ns as now

import uniform_bench as bench
from uniform_bench import study,u,f,d,b,tune,require,digest,HERE
import check_duplex as earlier
from check_duplex import phase,probe,limits,g,np,PHASE,LIMITS

MUTATIONS=("source","sign","kind","end","scale","too_large","length")


def compare(stack,mode):
    old,addr,old_image=d.host_legacy(stack)
    new=u.Native(stack,addr=addr,eager=mode)
    require(old_image==f.TEST["alternating"]["images"]["legacy"],"Bank owner")
    old[2](0xd3)
    jobs=list(g.samples())
    chosen={}
    answers=[]
    for i,(job,ref) in enumerate(zip(phase.plan(),PHASE["rows"],strict=True)):
        _,code,seed,body,bus,unseeded,hard=job
        if i<23:
            r=jobs[i][0]
            pkt=g.packet(r)
            expected=d.PRIOR["cases"][i]
        elif i in (23,31):
            j=7 if i==23 else 5
            pkt=list(study.first.jobs())[j]
            expected=study.REFERENCE["rows"][j]
        else:
            pkt=g.packet(jobs[i%7][0])
            expected=d.PRIOR["cases"][i%7]
        raw,_,ok=b.invoke(new.entry,pkt)
        result=g.proof.verify(pkt,raw)
        require(ok and digest(pkt)==expected["packet"] and digest(raw)==expected["frame"]
                and result==expected["result"],"Changed OP63 receipt")
        if i<23 and r["n"]==16641:
            chosen[json.loads(raw.splitlines()[1])["status"]]=(pkt,raw)
        plan=study.schedule(new)
        other=d.op.packet(code,body,seed,"phase"+str(seed))
        outcome,_=d.phase.Job(other,bus,unseeded).invoke(old)
        require([digest(z) for z in (other,*outcome)]==[ref[k] for k in ("packet","reply","primary","diag")]
                and phase.verify(code,body,outcome[0],hard)==ref["report"],"Shared bank failure")
        answers.append(dict(packet=digest(pkt),frame=digest(raw),plan=plan,legacy=code))
    bad=[]
    for code,data in phase.bad_packets():
        require(old[1](code,data,len(data))==0,"Legacy rejection")
        bad.append([code,digest(data)])
    require(bad==PHASE["malformed"] and g.check_negative(new.entry,chosen)==f.TEST["alternating"]["negative"]
            and any(r["plan"][1] for r in answers),"Receiver coverage")
    return dict(image=new.image,answers=answers,malformed=len(bad),invalid=16,changed=22)


def capacity(stack,mode):
    model=u.Native(stack,eager=mode)
    narrow=u.Native(stack,policy=f.FORCE,eager=1)
    sha=hashlib.sha256()
    kinds=Counter()
    for i,(sha_in,sha_out) in enumerate(LIMITS["cases"]):
        n,data=limits.stars(limits.DEGREES) if i==256 else limits.random_case(i)
        pkt=b.packet(n,data,limits.SEED+i)
        require(digest(pkt)==sha_in,"Changed packet")
        for call in (model,narrow):
            out,_,allowed=b.invoke(call.entry,pkt)
            require(allowed and digest(out)==sha_out,"Unequal answer")
            kind,mag,*_=study.schedule(call)
            kinds["packed" if mag else str(kind)]+=1
        g.proof.verify(pkt,out)
        sha.update(struct.pack("<II",len(pkt),len(out))+pkt+out)
    require(sha.hexdigest()==LIMITS["ordered_io"],"Transcript")
    for title,deg in (("terms",(*limits.DEGREES,2)),("degree",(256,))):
        n,data=limits.stars(deg)
        pkt=b.packet(n,data,limits.SEED+350)
        out,_,ok=b.invoke(model.entry,pkt,False)
        require(not ok and digest(pkt)==LIMITS["limits"][title]["packet"] and
                digest(out)==LIMITS["limits"][title]["frame"],"Limit")
        model.guard.verify()
    return dict(ordered_io=sha.hexdigest(),outcomes=LIMITS["summary"],paths=dict(kinds))


def telemetry(mode):
    out=[]
    with ExitStack() as stack:
        stream,image=f.p.build(stack,"stream")
        model=probe.Probe(stack,d.DEFAULT,partial(u.Native,eager=mode))
        always=probe.Probe(stack,d.DEFAULT,partial(u.Native,policy=f.FORCE,eager=1))
        saved=study.CROSS["observed"]["rows"]
        for i,(label,n,rows) in enumerate(probe.formulas()):
            test=always if i<6 else model
            job=probe.formula(test,stream,label,n,rows)
            for k in ("meta","tape","weights","states","kept","scores","trace","body"):
                require(job[k]==saved[i][k],"Initial trace "+label)
            job["mag"]=test.job.unit.function("u24_test_mag",f.U32)()
            job["fast"]=test.job.unit.function("du_selected",f.U32)()
            out.append(job)
        for groups in (3,8,32,48):
            rows=tune.grouped(groups,0x44559900)
            job=probe.formula(model,stream,"cluster"+str(groups),16641,rows)
            job["mag"]=model.job.unit.function("u24_test_mag",f.U32)()
            job["fast"]=model.job.unit.function("du_selected",f.U32)()
            if groups in (3,8):
                earlier_row=saved[8 if groups==3 else 9]
                require(all(job[k]==earlier_row[k] for k in ("body","meta","states","trace","weights")),"Trace")
            out.append(job)
        require(any(x["mag"] for x in out) and out[-1]["fast"]==0 and out[-2]["mag"]==51,"Branches")
        return dict(rows=out,images=dict(stream=image,model=model.job.image,always=always.job.image))


def faults(mode):
    small=b.packet(8,np.asarray([(1,2,3),(1,4,5)],dtype="<i2"),431)
    multi=b.packet(13,np.array([[1,-2,3],[3,1,-2],[-1,-4,5],[-1,4,5],[5,3,8]],dtype="<i2"),431)
    large=b.packet(4001,f.p.fixture(4001,4001,123,"random"),123)
    failures={}
    for k in (*earlier.FAULTS,*MUTATIONS):
        with ExitStack() as stack:
            mutation=k in MUTATIONS
            opt=dict(eager=1,policy=f.FORCE,mutation=k) if mutation else dict(
                eager=mode,policy=f.DEFAULT if k=="old_stamp" else f.FORCE,fault=k)
            test=u.Native(stack,**opt)
            pkt=large if k in ("jump",*g.FAULTS) else multi if k.startswith("row_") else small
            out,_,ok=b.invoke(test.entry,pkt,False)
            require(ok and json.loads(out.splitlines()[1])["error"]=="computation_refused",k)
            test.guard.verify()
            failures[k]=dict(image=test.image,reply=digest(out),packet=digest(pkt))
    return failures


def run():
    start=now()
    mode,expected=bench.choice()
    layout=u.compiler(mode)
    with ExitStack() as stack:
        result=compare(stack,mode)
        require(result["image"]==expected,"Wrong selected image")
        edge=capacity(stack,mode)
    observations=telemetry(mode)
    failures=faults(mode)
    files=(Path(__file__),HERE/"uniform_bench.py",HERE/"uniform_search.json",HERE/"check_duplex.py",
           HERE/"compact_probe.h",HERE/"check_phase.json")
    return dict(scope="x86-64 host and freestanding i386 compiler. No new guest boots.",
                mode=mode,layout=layout,comparison=result,edge=edge,traces=observations,failures=failures,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={j.name:digest(j.read_bytes()) for j in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
