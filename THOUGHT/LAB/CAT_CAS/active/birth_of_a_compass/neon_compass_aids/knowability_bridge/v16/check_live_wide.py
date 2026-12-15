"""Pin and replay the S641 guest candidate independently of prior extensions.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check the S641 guest plan against all original and focused streams
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_live_wide.py --preflight
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for preflight, QEMU/KVM for --live
"""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from time import perf_counter_ns as now
import zlib

import check_wide as tests
from check_wide import study,w,proof,digest,require,read,HERE,op
import check_live_scale as live
from check_live_scale import phase,h,gate,bs,link,CONTROL
import scale_archive

REGISTRATION=dict(op=64,name="S641_WIDE_K2",lo=0,hi=3999,sc=4000,br=0,bw=0,cp=0)


def reference(raw):
    out=[]
    for line in raw.splitlines(keepends=True):
        if b'"n_registered_modules":' in line:
            msg=json.loads(line)
            enc=lambda d:json.dumps(d,separators=(",",":")).encode()+b"\n"
            require(msg["opcode"]==42 and line==enc(msg) and
                    msg["n_registered_modules"]==len(msg["modules"])<64 and
                    all(v["op"]!=64 for v in msg["modules"]),"Registry")
            msg["modules"].append(REGISTRATION)
            msg["n_registered_modules"]+=1
            line=enc(msg)
        out.append(line)
    return b"".join(out)


def archive_plan(records,streams):
    require(len(records)==237 and records[:222]==sorted(records[:222])
            and len({r[0] for r in records})==237,"Control count")
    require(digest(json.dumps(records[:222],separators=(",",":")).encode())==CONTROL["packet_serial_sha256"],
            "Original manifest")
    require(records[222:]==[["focused/"+name,*pins] for name,pins in op.FOCUS["packet_serial"].items()],
            "Guarded manifest")
    expected=[]
    names=[]
    for name,pkt,serial in records:
        if name in streams:
            raw=base64.b64decode(streams[name],validate=True)
            require(len(raw)<=100000,"Compressed record bound")
            decoder=zlib.decompressobj()
            data=decoder.decompress(raw,200000)
            require(decoder.eof and not decoder.unused_data and digest(data)==serial,"Archived stream")
            require(not name.startswith("ne15/") and name!="regression/boots/compat","Wrong extension image")
            modified=reference(data)
            require(modified!=data and modified.count(b'"op":64,')==1,"Expected one new module")
            serial=digest(modified)
            names.append(name)
        expected.append([name,pkt,serial])
    require(len(names)==len(streams)==12 and sum(n.startswith("focused/") for n in names)==2,"Exceptions")
    return dict(registry=names,unchanged=225,expected=digest(json.dumps(expected,separators=(",",":")).encode()))


def extras():
    common=[pkt for _,pkt in tests.matched()]+list(tests.extra())
    jobs=(common,study.study.jobs(),(w.packet(*study.formula(i)) for i in range(len(study.PANEL))))
    records=(read("check_wide")["shared"]["answers"],read("wide_search")["rows"],read("wide_confirm")["rows"])
    for packets,rows in zip(jobs,records,strict=True):
        for pkt,r in zip(packets,rows,strict=True):
            require(digest(pkt)==r["packet"],"Wide packet")
            proof.problem(pkt)
            yield pkt,r["frame"],r["result"]


def invalid_packets():
    valid=next(tests.extra())
    yield from tests.malformed()
    yield "flags",valid[:16]+bytes(4)+valid[20:]
    yield "seed",valid[:56]+bytes(4)+valid[60:]


def preflight():
    ownership_controls()
    require(__debug__ and phase.preflight()==read("phase_guest_plan"),"Original controls")
    scale_archive.verify()
    archive=read("scale_archive")
    streams=archive_plan(archive["rows"],archive["streams"])
    require(streams["registry"]==archive["summary"]["registry"],"Registry locations")
    mode,image=study.choice()
    record=read("check_wide")
    for doc in (record,read("wide_confirm")):
        for name,sha in doc["sources"].items():
            w.b.pin(HERE/name,sha)
    layout=tests.compiler(mode)
    require(layout==record["layout"] and image==record["shared"]["image"],"Compiler")
    require('{64U,"S641_WIDE_K2",0U,3999U,4000U,0U,0U,' in w.core(mode),"Registration")
    answers=[[digest(pkt),frame] for pkt,frame,_ in extras()]
    invalid=[[name,digest(pkt)] for name,pkt in invalid_packets()]
    require(len(answers)==len({p[0] for p in answers})==23 and len(invalid)==19 and
            dict(invalid[:-2])=={k:v[0] for k,v in record["refusals"]["invalid"].items()},"Coverage")
    files=(Path(__file__),*(HERE/k for k in ("check_wide.json","scale_archive.json","check_live_scale.py",
        "phase_guest_plan.json","wide_confirm.json","wide_search.json","check_live_phase.py")))
    return dict(registry=layout["registry"]["source"],legacy=layout["legacy"]["source"],mode=mode,
                replay=237,archive=streams,answers=answers,legacy_pairs=21,invalid=invalid,
                legacy_invalid=record["shared"]["legacy_invalid"],nested=2,
                sources={j.name:digest(j.read_bytes()) for j in files})


def measure(elf):
    info=live.bounds(elf)
    nm=subprocess.check_output(["nm","-S","--defined-only",elf],text=True)
    shared=re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [Bb] shared$",nm,re.M)
    require(len(shared)==1 and int(shared[0],16)==52548796 and
            re.search(r"^[0-9a-f]+ 0*4 R wide_store$",nm,re.M) and
            not re.search(r"\b(?:s63_terms|s63_cells|v16_store)$",nm,re.M),"Linked storage")
    require(info["to_tape"]>1048576+80+12*w.M,"Insufficient space before tape")
    return info


def images(run,base,folder,plan):
    reg=folder/"v11_core_registry.o"
    other=folder/"v11_legacy_ops.o"
    for name,src,obj in (("registry",w.core(plan["mode"]),reg),("legacy",w.legacy(),other)):
        require(digest(src.encode())==plan[name],"Changed link input")
        w.b.build.compile_unit(src,obj)
    paths=dict(compat=run/"v11_4tu_backcompat.elf",ne15=run/"mixed.elf")
    for name in ("native",*live.MODES):
        override=folder
        if name in live.MODES:
            override=folder/name
            override.mkdir()
            for original in (run/name).glob("*.o"):
                os.link(original,override/original.name)
            os.link(other,override/other.name)
        paths[name]=link(run,base["source_sha256"],reg,folder/(name+".elf"),overrides=override)
    sizes={k:(live.bounds(v) if k in ("ne15","compat") else measure(v)) for k,v in paths.items()}
    sizes["original"]=live.bounds(base["elf_path"])
    return paths,sizes


def replay(run,folder,original,variants):
    rows,_=gate.manifest(run)
    h.SCRATCH=folder/"guarded"
    bs.gf.exercise(original)
    focus=h.SCRATCH/"boots"
    rows.extend(("focused/"+name,*pins) for name,pins in op.FOCUS["packet_serial"].items())
    h.SCRATCH=folder/"replay"
    registry=[]
    replies=[]
    for i,(name,pin,serial) in enumerate(rows):
        stem=focus/name.removeprefix("focused/") if name.startswith("focused/") else run/name
        pkt=Path(str(stem)+".holo.bin").read_bytes()
        raw=Path(str(stem)+".serial.txt").read_bytes()
        require(digest(pkt)==pin and digest(raw)==serial,"Reference changed")
        part=name.split("/")[0]
        key="compat" if name=="regression/boots/compat" else (part if part in variants else "native")
        expected=raw if key in ("compat","ne15") else reference(raw)
        tag=f"baseline_{i}"
        result=h.run_kvm_raw_pkt(variants[key],pkt,tag,expect_exit_ok=False)
        actual=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        require(result["rc"]==(3 if b'"tape_initialized":false' in raw else 1) and actual==expected,
                "Regression "+name)
        if raw!=expected:
            registry.append(name)
        replies.append([name,pin,digest(actual)])
    require(len(rows)==237 and len(registry)==12,"Original coverage")
    return dict(matched=len(rows),registry=registry,other_byte_exact=len(rows)-len(registry),
                manifest=digest(json.dumps(replies,separators=(",",":")).encode()))


def additional(elf):
    cases=[]
    for i,(pkt,frame,expected) in enumerate(extras()):
        tag=f"wide_{i}"
        seed=struct.unpack_from("<I",pkt,56)[0]
        start=now()
        msg=h.run_kvm_raw_pkt(elf,pkt,tag,timeout_s=240)
        raw=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        read=now()
        h.verify_receipt(msg,pkt,64,seed,pkt[24:56].hex())
        actual=proof.verify(pkt,raw)
        require(actual==expected and digest(raw)==frame,"Guest result "+tag)
        cases.append(dict(packet=digest(pkt),frame=frame,result=actual,read_ns=read-start,check_ns=now()-read))
    return cases


def negative(elf):
    valid=next(tests.extra())
    refused=[]
    for name,pkt in invalid_packets():
        res=h.run_kvm_raw_pkt(elf,pkt,"bad_"+name,expect_exit_ok=False)
        require(res["rc"]==3 and res["data"].get("tape_initialized") is False and not res["stages"],name)
        refused.append([name,digest(pkt),res["data"]["error"]])
    for outer,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        body=encode([(64,valid[64:]),(42,b"")])
        msg,stages=gate.r.refused(elf,outer,body,"nested_"+str(outer))
        require(msg["leaf_refused"] and len(stages)==1 and stages[0]["error"]=="standalone_only","Nested OP64")
    bad=[]
    for i,(code,body) in enumerate(phase.check.bad_packets()):
        msg,stages=gate.r.refused(elf,code,body,f"legacy_{i}",preinit=True)
        require(not stages,"Malformed legacy job")
        bad.append([code,digest(body),msg["error"]])
    return refused,bad


def managed(status,target,env):
    # current-dir may allocate a different payload. Only inspect the supplied one.
    thread=env.get("CODEX_THREAD_ID")
    launch=env.get("CODEX_SCRATCH_INSTANCE_ID")
    active=status["active_turns"]
    owners=[r for r in active if thread and r["session_id"]==thread]
    if not owners:
        owners=[r for r in active if launch and r["launch_id"]==launch and
                (not thread or r["session_id"]==thread)]
    if len(owners)!=1:
        return False
    rows=[r for r in status["managed_entries"] if r["payload_path"]==target]
    return (len(rows)==1 and rows[0]["ownership"]=="controller-allocated" and
            rows[0]["external"] is False and rows[0]["kind"]=="temp" and rows[0]["effective_action"]=="TEMP"
            and all(rows[0][k]==owners[0][k] for k in ("session_id","turn_id")))


def ownership_controls():
    owner=dict(session_id="session",turn_id="turn",launch_id="launch")
    record=dict(**owner,payload_path="requested",ownership="controller-allocated",external=False,
                kind="temp",effective_action="TEMP")
    def check(owners,entries,env=None):
        return managed(dict(active_turns=owners,managed_entries=entries),"requested",
                       dict(CODEX_THREAD_ID="session") if env is None else env)
    require(check([owner],[record]) and check([owner],[record],dict(CODEX_SCRATCH_INSTANCE_ID="launch"))
            and not check([],[record]) and not check([owner,owner],[record]) and not check([owner],[record,record])
            and not check([owner],[record],{}) and not check([owner],[record],dict(CODEX_THREAD_ID="other",
                    CODEX_SCRATCH_INSTANCE_ID="launch")),"Allocation attribution")
    for k,v in (("external",True),("kind","keep"),("effective_action","RELEASE"),("turn_id","previous"),
                ("session_id","other"),("payload_path","different"),("ownership","external")):
        require(not check([owner],[dict(record,**{k:v})]),"Wrong managed entry "+k)


def execute(plan):
    require(plan==json.loads((HERE/"wide_guest_plan.json").read_bytes()),"Guest plan")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    target=Path(os.environ["TMPDIR"])
    require(target.is_absolute() and target.resolve(strict=True)==target and
            managed(status,str(target),os.environ),"Use this turn's managed temporary allocation")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Original image "+name)
    folder=run/"wide"
    folder.mkdir()
    paths,sizes=images(run,base,folder,plan)
    replayed=replay(run,folder,base["elf_path"],paths)
    h.SCRATCH=folder/"paired"
    pair=(base["elf_path"],paths["native"])
    compared=[phase.pair(pair,j) for j in (*phase.direct(),*phase.pipelines())]
    h.SCRATCH=folder/"solver"
    cases=additional(pair[1])
    invalid,legacy=negative(pair[1])
    require([r[:2] for r in invalid]==plan["invalid"] and len(legacy)==plan["legacy_invalid"]
            and len(compared)==plan["legacy_pairs"] and replayed["matched"]==plan["replay"] and
            replayed["manifest"]==plan["archive"]["expected"] and
            replayed["registry"]==plan["archive"]["registry"] and
            [[r["packet"],r["frame"]] for r in cases]==plan["answers"],"Live coverage")
    report=dict(images={k:digest(v.read_bytes()) for k,v in paths.items()},sizes=sizes,regression=replayed,
                paired=compared,cases=cases,invalid=invalid,legacy_invalid=legacy,nested=2,
                plan=digest((HERE/"wide_guest_plan.json").read_bytes()))
    with (run/"wide_live.json").open("x") as fp:
        json.dump(report,fp,sort_keys=True,indent=2)
        fp.write("\n")
    print("PASS",run/"wide_live.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    opt=parser.parse_args()
    result=preflight()
    if opt.live:
        execute(result)
    else:
        print(json.dumps(result,indent=2,sort_keys=True))
