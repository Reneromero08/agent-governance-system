"""Gate the packed OP56 solver against the entire guarded suite and exact revision 2.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: separate guest computation, direct wall time and batch throughput
BRANCH_STATUS: OPEN
OFF_MOONSHOT: W561 solver
CARRIER: catalytic_tape
GEOMETRY: existing guest tape and diagnostic buffers, full router rollback, one parity snapshot
TAPE-NATIVE LOOP: check the two SHA commitments and every answer against native and guest controls
REPRO: repository Python -B -W error v16/check_live_walsh.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM for --live only
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
from statistics import median

import check_live_flip as old
import cnf_throughput as queues
from cnf_throughput import WINNER,clock,HERE,host,require,build,digest
import check_flip

EXPECT=json.loads((HERE/"cnf_throughput.json").read_bytes())
PANELS=("original","fresh")
FAULTS=(*old.FAULTS,"coefficient","switch")
STAGES=("r2","selected","timed_r2","timed_selected")


def bodies():
    index=build.METHODS[WINNER]
    require(index==old.CHOICE,"Index changed")
    sources=dict(selected=build.plugin(WINNER),timed_selected=build.generate(old.meter(index),WINNER),
                 timed_r2=old.meter("r2"))
    for name in FAULTS:
        sources[name]=build.generate(old.plugin(index,name),WINNER) if name in old.FAULTS else (
                      build.plugin(WINNER,defect=name))
    return sources


def failure_input(name):
    if name=="coefficient":
        return queues.b.data.regular(0x56d001,31,12)
    if name=="switch":
        return dict(check_flip.edges())["forced4"]
    return old.fixture(0x56faca,"parity")


def preflight():
    require(__debug__,"Do not run under -O")
    require(old.preflight()==json.loads((HERE/"flip_preflight.json").read_bytes()),"Parent")
    require(build.preflight(WINNER)==queues.b.RESULT["layouts"][WINNER],"Release changed")
    images=bodies()
    for source in images.values():
        old.build.compile_unit(source)
    # Reuse the parser on high/low pairs, including a 32-bit carry.
    sample=b"F56_TSC 0 51 1 1 1 52\nraw"
    require(old.extract(sample)==(b"raw",dict(pure=51,hybrid=2**32+1,computation=2**32+52)),"Meter parser")
    with ExitStack() as stack:
        fn,_,image=build.compile_host(stack,WINNER)
        require(image["assembly"]==queues.b.RESULT["images"][WINNER]["assembly"],"Native image")
        checker=host.Checker(stack)
        for label in PANELS:
            row=EXPECT["panels"][label]
            actual=queues.execute(list(queues.jobs(label)),fn,checker)
            require(actual[:2]==(row["aggregate"],len(row["jobs"])),"Guest input manifest")
        for name in FAULTS:
            code=build.generate(old.search.build.source(old.CHOICE,fault=name),WINNER) if name in old.FAULTS else (
                build.generate(old.search.build.source(old.CHOICE),WINNER,defect=name))
            unit=stack.enter_context(host.MathUnit(code))
            pkt=old.packet(56,failure_input(name),151,name)
            for job in (host.op.Call(pkt),check_flip.arbitrary(pkt)):
                wire=job.invoke(host.op.function(unit),False)[0]
                msg=json.loads(wire.splitlines()[1])
                require(msg["rejected"] and msg["reject_reason"]=="transition_check_failed"
                        and msg["tape_restored_exact"] is True,"Fault not rejected")
    pins=[Path(__file__),HERE/"check_walsh.json",HERE/"cnf_throughput.json",HERE/"check_live_flip.py"]
    return dict(scope="Compiler preflight and native controls only",panels=list(PANELS),
                jobs=sum(EXPECT["summary"][k]["jobs"] for k in PANELS),faults=list(FAULTS),
                units={k:digest(v.encode()) for k,v in images.items()},
                sources={p.name:digest(p.read_bytes()) for p in pins})


def direct(h,images,label):
    rows=[]
    for i,((pkt,expected),record) in enumerate(zip(queues.jobs(label),EXPECT["panels"][label]["jobs"],strict=True)):
        seed,=struct.unpack_from("<I",pkt,56)
        require(digest(pkt)==record[0] and expected==record[2],"Unexpected packet")
        cases={}
        sequence=STAGES[i%4:]+STAGES[:i%4]
        if (i//4)%2:
            sequence=sequence[::-1]
        for name in sequence:
            tag=f"{label}_{i}_{name}"
            start=clock()
            result=h.run_kvm_raw_pkt(images[name],pkt,tag)
            wire=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
            received=clock()
            ticks=None
            if name.startswith("timed_"):
                wire,ticks=old.extract(wire)
            h.verify_receipt(result,pkt,56,seed,pkt[24:56].hex())
            status=old.verify(pkt,wire)["status"]
            require(status==expected and digest(wire)==record[1],"Mismatched guest result")
            end=clock()
            cases[name]=dict(ticks=ticks,wall=end-start,verification=end-received)
        rows.append(dict(packet=record[0],reply=record[1],order=sequence,cases=cases))
    def gains(a,b,metric):
        x=[metric(row["cases"][a]) for row in rows]
        y=[metric(row["cases"][b]) for row in rows]
        return dict(median=median(u/v for u,v in zip(x,y,strict=True)),aggregate=sum(x)/sum(y))
    summary=dict(wall=gains("r2","selected",lambda v:v["wall"]))
    for interval in ("pure","hybrid","computation"):
        summary[interval]=gains("timed_r2","timed_selected",lambda v:v["ticks"][interval])
    return dict(summary=summary,rows=rows)


def batch(h,r,images,label):
    jobs=list(queues.jobs(label))
    rows=[]
    for j in range(0,len(jobs),12):
        group=jobs[j:j+12]
        expected=EXPECT["panels"][label]["jobs"][j:j+12]
        seed=0x56ba0000+j
        cases={}
        pair=STAGES[:2]
        if (j//12)%2:
            pair=pair[::-1]
        for name in pair:
            tag=f"{label}_batch{j}_{name}"
            start=clock()
            packet,pin,holo=h.pack_holo_pkt(18,r.pipeline([(56,p[64:]) for p,_ in group]),seed,f"{label}_{j}")
            raw=h.run_kvm_raw_pkt(images[name],packet,tag)
            h.verify_receipt(raw,packet,18,seed,holo)
            require(all(bus==[0]*8 for bus in raw["data"]["stage_bus_snapshots"]),"Bus change")
            for leaf,(pkt,status),record in zip(raw["stages"],group,expected,strict=True):
                require(leaf["hybrid_gf2_probsat"]["verdict"]==status and leaf["initrd_sha256"]==pin
                        and leaf["holo_json_sha256"]==holo and leaf["initrd_bytes"]==len(packet)
                        and leaf["tape_bytes"]==16000,"Leaf binding")
                # Normalize only the envelope after checking the outer
                # receipt, work extent and every original leaf proof.
                d=dict(leaf)
                single,=struct.unpack_from("<I",pkt,56)
                full=h.expected_tape_sha(single)
                d.update(initrd_bytes=len(pkt),initrd_sha256=record[0],holo_json_sha256=pkt[24:56].hex(),
                         tape_bytes=16384,sha_tape_before=full,sha_tape_after=full)
                wire=host.seal.frame(d)
                require(old.verify(pkt,wire)["status"]==status and digest(wire)==record[1],"Stage changed")
            transcript=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
            cases[name]=dict(packet=pin,reply=digest(transcript),wall=clock()-start)
        require(all(cases["r2"][k]==cases["selected"][k] for k in ("packet","reply")),"Batch drift")
        rows.append(dict(cases=cases,jobs=len(group),order=pair))
    totals={k:sum(row["cases"][k]["wall"] for row in rows) for k in pair}
    return dict(rows=rows,verified_per_s={k:len(jobs)*1e9/v for k,v in totals.items()},
                speed=totals["r2"]/totals["selected"])


def live():
    import check_stage as regression
    import compare_revision
    from stage_search import bs,h,link
    r=bs.gf.r
    run,base,_=r.run_suite()
    regression.manifest(run)
    print("Guest regression workspace",run,flush=True)
    for name,sha in old.build.CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Baseline drift "+name)
    _,r2=compare_revision.ancestor(run,base)
    folder=run/"walsh"
    folder.mkdir()
    core=run/"v11_core_registry.o"

    def make(tag,body):
        dest=folder/tag
        dest.mkdir()
        if tag=="timed_r2":
            obj=Path(old.build.PLUGIN).with_suffix(".o")
            os.link(r2.parent/obj,dest/obj)
        old.build.compile_unit(body,dest/Path(build.base.NAME).with_suffix(".o"))
        return link(run,base["source_sha256"],core,dest/"guest.elf",overrides=dest)

    images={k:make(k,v) for k,v in bodies().items()}
    images["r2"]=r2
    images["mixed"]=link(run,base["source_sha256"],core,folder/"mixed.elf",
                         overrides=images["selected"].parent,mixed=True)
    reference={"native":images["selected"],"ne15":images["mixed"],"compat":run/"v11_4tu_backcompat.elf"}
    for variant in ("inverse","suppress","contract"):
        reference[variant]=run/variant/"control.elf"
    matched=regression.replay(run,folder/"replay",reference)
    require(matched["matched"]==222,"Missing regression")
    h.SCRATCH=folder/"guard"
    result=bs.gf.exercise(images["selected"])
    wanted=json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_bytes())
    require(all(wanted[k]==v for k,v in result.items()) and len(wanted["packet_serial"])==15,"OP57")
    for name,target in wanted["packet_serial"].items():
        require([digest((h.SCRATCH/"boots"/(name+ext)).read_bytes()) for ext in
                 (".holo.bin",".serial.txt")]==target,"OP57 bytes")
    print("PASS 222 regressions and 15 guarded boots",flush=True)
    h.SCRATCH=folder/"proofs"
    for name in FAULTS:
        elf=images[name]
        payload=failure_input(name)
        msg,_=r.refused(elf,56,payload,name)
        require(msg["rejected"] is True and msg["reject_reason"]=="transition_check_failed","Recovery")
        for code,encode in ((18,r.pipeline),(44,r.route)):
            msg,leaves=r.refused(elf,code,encode([(56,payload),(42,b"")]),f"{name}_{code}")
            require(msg["failed_opcode"]==56 and msg["leaf_refused"] and not msg["completed"]
                    and len(leaves)==1 and leaves[0]["reject_reason"]=="transition_check_failed","Late commit")
    bounds=json.loads((HERE/"check_walsh.json").read_bytes())["extra"]
    for i,((name,body),row) in enumerate(zip(queues.b.data.boundaries(),bounds,strict=True)):
        pkt,pin,tag=h.pack_holo_pkt(56,body,0x56bafb+i,name)
        result=h.run_kvm_raw_pkt(images["selected"],pkt,name)
        h.verify_receipt(result,pkt,56,0x56bafb+i,tag)
        raw=(h.SCRATCH/"boots"/(name+".serial.txt")).read_bytes()
        require(pin==row["packet"] and digest(raw)==row["reply"] and
                old.verify(pkt,raw)["status"]==row["status"],"Guest boundary drift")
    panels={}
    for label in PANELS:
        panels[label]=dict(direct=direct(h,images,label),batch=batch(h,r,images,label))
        print(label,panels[label]["direct"]["summary"],panels[label]["batch"]["speed"],flush=True)
    report=dict(images={k:digest(p.read_bytes()) for k,p in images.items()},matched=matched,
                faults=list(FAULTS),boundaries=len(bounds),guarded=15,panels=panels)
    with (folder/"verified.json").open("x") as stream:
        json.dump(report,stream,sort_keys=True,indent=2)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    mode=args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    options=args.parse_args()
    if options.preflight:
        print(json.dumps(preflight(),indent=2,sort_keys=True))
    else:
        import flip_frontier
        flip_frontier.verify()
        require(preflight()==json.loads((HERE/"walsh_preflight.json").read_bytes()),"Rebuild mismatch")
        live()
