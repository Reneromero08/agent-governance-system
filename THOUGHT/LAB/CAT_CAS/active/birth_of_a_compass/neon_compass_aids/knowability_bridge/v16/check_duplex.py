"""Reproduce the selected arithmetic, fallback decisions, and failure handling.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_duplex.py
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

import duplex_bench as bench
from duplex_bench import f,d,b,tune,g,digest,require,HERE
import compact_limits as limits
import compact_probe as probe
import check_phase as phase
from power_pairs import np

FAULTS=("program","stamp","role","bounds","input","input_end","pair_target","row_edge","pair_undo",
        "raw","delta","bad_column","unmatched","forward","row_undo","jump","paired_skip","old_stamp",
        "work","diagnostic","extra","suffix")
PHASE=json.loads((HERE/"check_phase.json").read_bytes())
LIMITS=json.loads((HERE/"compact_limits.json").read_bytes())


def transitions(config):
    with ExitStack() as stack:
        legacy,addr,legacy_image=d.host_legacy(stack)
        require(legacy_image==f.TEST["alternating"]["images"]["legacy"],"Shared bank owner")
        call=f.Native(stack,addr=addr,policy=config[0],width=config[1])
        expected=f.TEST["alternating"]
        legacy[2](0x47)
        specs=list(g.samples())
        rows=[]
        chosen={}
        for job,known in zip(phase.plan(),expected["rows"],strict=True):
            ix=known["case"]
            r=specs[ix][0]
            pkt=g.packet(r)
            raw,ns,ok=b.invoke(call.entry,pkt)
            require(ok and digest(pkt)==known["packet"] and digest(raw)==known["frame"] and
                    g.proof.verify(pkt,raw)==d.PRIOR["cases"][ix]["result"],"Reference mismatch")
            if r["n"]==16641:
                chosen[json.loads(raw.splitlines()[1])["status"]]=(pkt,raw)
            plan=tune.schedule(call)
            _,code,seed,body,bus,unseeded,hard=job
            data=d.op.packet(code,body,seed,"phase"+str(seed))
            output,other=d.phase.Job(data,bus,unseeded).invoke(legacy)
            prior=PHASE["rows"][len(rows)]
            require(phase.verify(code,body,output[0],hard)==prior["report"] and
                    [digest(v) for v in (data,*output)]==[prior[k] for k in ("packet","reply","primary","diag")],
                    "Alternating state")
            rows.append(dict(case=ix,reply=digest(raw),legacy=code,plan=plan,ns=[ns,other]))
        bad=[]
        for code,data in phase.bad_packets():
            require(legacy[1](code,data,len(data))==0,"Malformed legacy request")
            bad.append([code,digest(data)])
        require(bad==PHASE["malformed"] and g.check_negative(call.entry,chosen)==expected["negative"],
                "Changed refusal")
        return dict(image=call.image,rows=rows,legacy_invalid=len(bad),
                    invalid=len(expected["negative"]["malformed"]),tampered=len(expected["negative"]["corrupt"]))


def capacity(config):
    with ExitStack() as stack:
        selected=f.Native(stack,policy=config[0],width=config[1])
        eager=f.Native(stack,policy=f.FORCE,width=config[1])
        seen=Counter()
        summary=Counter()
        signature=hashlib.sha256()
        for i,(pkt_sha,wire_sha) in enumerate(LIMITS["cases"]):
            n,rows=limits.stars(limits.DEGREES) if i==256 else limits.random_case(i)
            pkt=b.packet(n,rows,limits.SEED+i)
            require(digest(pkt)==pkt_sha,"Capacity input")
            for job in (selected,eager):
                raw,_,ok=b.invoke(job.entry,pkt)
                require(ok and digest(raw)==wire_sha,"Capacity frame")
                seen[str(tune.schedule(job)[0])]+=1
            cert=g.proof.verify(pkt,raw)
            summary[cert["status"]]+=1
            signature.update(struct.pack("<II",len(pkt),len(raw))+pkt+raw)
        require(dict(summary)==LIMITS["summary"] and signature.hexdigest()==LIMITS["ordered_io"],
                "Full capacity transcript")
        for name,degrees in (("terms",(*limits.DEGREES,2)),("degree",(256,))):
            n,rows=limits.stars(degrees)
            pkt=b.packet(n,rows,limits.SEED+350)
            raw,_,ok=b.invoke(selected.entry,pkt,False)
            require(not ok and digest(pkt)==LIMITS["limits"][name]["packet"] and
                    digest(raw)==LIMITS["limits"][name]["frame"],"Boundary refusal")
            selected.guard.verify()
        return dict(cases=len(LIMITS["cases"]),ordered_io=signature.hexdigest(),summary=dict(summary),paths=dict(seen))


def boundaries(config):
    # Exercise both ways to exhaust the instruction area, and force the
    # original route on excessive dimension or multiplicity within a row.
    with ExitStack() as stack:
        old=f.old.Native(stack)
        eager=f.Native(stack,policy=f.FORCE,width=config[1])
        ctrl=[]
        for j,(n,rows,why) in enumerate((
                (4401,probe.wide(),2),(520,g.p.fixture(520,3200,0x9912,"random"),3),
                (16641,tune.grouped(32,0x44559900),4),(16641,tune.grouped(8,0x44559900),5),
                (16641,tune.grouped(3,0x44559900),1))):
            pkt=b.packet(n,rows,0x4455aa00+j)
            expected,_,_=b.invoke(old.entry,pkt)
            actual,_,ok=b.invoke(eager.entry,pkt)
            plan=tune.schedule(eager)
            require(ok and actual==expected and plan[0]==why,"Dispatch branch "+str((j,why,plan)))
            old.guard.verify()
            ctrl.append(dict(packet=digest(pkt),frame=digest(actual),plan=plan,proof=g.proof.verify(pkt,actual)))
        return ctrl


def traces(config):
    with ExitStack() as stack:
        stream,image=f.p.build(stack,"stream")
        a=probe.Probe(stack,d.DEFAULT,partial(f.Native,policy=config[0],width=config[1]))
        e=probe.Probe(stack,d.DEFAULT,partial(f.Native,policy=f.FORCE,width=config[1]))
        result=[]
        for (label,n,rows),saved in zip(probe.formulas(),f.TEST["probe"]["rows"],strict=True):
            job=a if label in ("fallback","two_banks") else e
            test=probe.formula(job,stream,label,n,rows)
            for name in ("meta","tape","weights","states","kept","scores","trace","body"):
                require(test[name]==saved[name],"Changed trace "+label)
            test["fast"]=job.job.unit.function("du_selected",f.U32)()
            result.append(test)
        for groups in (3,8):
            test=probe.formula(a,stream,"groups"+str(groups),16641,tune.grouped(groups,0x44559900))
            test["fast"]=a.job.unit.function("du_selected",f.U32)()
            require(test["fast"]==int(groups==3),"Cluster path")
            result.append(test)
        require(result[0]["fast"]==result[3]["fast"]==result[6]["fast"]==1,"Missing trace")
        return dict(images=dict(stream=image,policy=a.job.image,eager=e.job.image),rows=result)


def recovery(config):
    small=b.packet(8,np.array([[1,2,3],[1,4,5]],dtype="<i2"),431)
    multi=b.packet(13,np.array([[1,-2,3],[3,1,-2],[-1,-4,5],[-1,4,5],[5,3,8]],dtype="<i2"),431)
    large=b.packet(4001,f.p.fixture(4001,4001,123,"random"),123)
    out={}
    for fault in FAULTS:
        with ExitStack() as stack:
            policy=config[0] if fault=="old_stamp" else f.FORCE
            obj=f.Native(stack,fault=fault,policy=policy,width=config[1])
            pkt=large if fault in ("jump",*g.FAULTS) else multi if fault.startswith("row_") else small
            raw,_,ok=b.invoke(obj.entry,pkt,False)
            require(ok and json.loads(raw.splitlines()[1])["error"]=="computation_refused",fault)
            obj.guard.verify()
            out[fault]=dict(packet=digest(pkt),reply=digest(raw),image=obj.image)
    return out


def verify():
    start=now()
    rec,config=bench.selection()
    layout=f.compiler(*config)
    alternate=transitions(config)
    require(alternate["image"]==rec["images"][rec["winner"]],"Different callback")
    edge=capacity(config)
    failures=recovery(config)
    extra=boundaries(config)
    observed=traces(config)
    files=(Path(__file__),*(HERE/n for n in ("duplex_search.json","duplex_bench.py","compact_probe.py",
            "compact_probe.h","compact_limits.py","check_phase.json","check_compact.json")))
    return dict(scope="Native arithmetic and unlinked 32-bit code. No new guest execution.",
                layout=layout,alternate=alternate,limits=edge,failures=failures,branch=extra,observed=observed,
                sources={x.name:digest(x.read_bytes()) for x in files},elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(verify(),sort_keys=True,separators=(",",":")))
