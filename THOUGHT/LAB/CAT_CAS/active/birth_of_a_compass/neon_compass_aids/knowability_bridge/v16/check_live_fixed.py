"""Build and challenge the experimental direct F611 image with the pinned launcher.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify the 32-bit path, registry extension, refusals and fixed-model queue at scale
BRANCH_STATUS: OPEN
OFF_MOONSHOT: seeded tapes and one model per packet only
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words per tape with full original snapshot for ordinary routed leaves
TAPE-NATIVE LOOP: execute, uncompute, compare and seal each exact result in packet order
REPRO: repository Python -B -W error v16/check_live_fixed.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM for --live only
"""

import argparse
import collections
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

import fixed_build
import fixed_oracle
import fixed_wire
from check_fixed import patterned,malformed,pivoted,expect_refusal
from check_live_seal import FOCUSED,byte_launcher
from check_oracle import raw_overflow
from native_math import digest
import native_op57 as op
from reversible import HERE,require
import seal_build as build

SERIAL=build.SERIAL
REGISTRATION=dict(op=61,name="F611_FIXED_MODEL",lo=0,hi=3999,sc=4000,br=0,bw=0,cp=0)
SEARCH=json.loads((HERE/"fixed_search.json").read_bytes())
ORACLE=json.loads((HERE/"check_oracle.json").read_bytes())


def core():
    # The legacy header also permits flags=0. F611 specifies flags=1.
    return build.replace(build.work_check(),"hdr.version != 1U || hdr.flags > 1U",
                         "hdr.version != 1U || (hdr.opcode == 61U && hdr.flags != 1U) || hdr.flags > 1U")


def guest(method):
    require(method in ("both","control"),"Only guarded builds in guest")
    body=fixed_build.source(method)
    require(digest(body.encode())==SEARCH["images"][method]["guest_input_sha256"],"Guest source drift")
    return body


def preflight():
    # Validate all source pins used by the guest transport and registry.
    build.units()
    build.compile_unit(core())
    source=guest("both")
    build.compile_unit(source)
    flags=[f for f in build.flags() if f!="-Werror"]
    proc=subprocess.run(["gcc","-pipe",*flags,"-Wstack-usage=1","-x","c","-S","-o","-","-"],
                        input=source,text=True,capture_output=True,check=True,cwd=HERE,
                        env={**os.environ,"LC_ALL":"C"})
    asm=proc.stdout
    require("f61_leaf:" in asm and "v11_register_external_modules:" in asm,"Missing OP61")
    require(not re.search(r"\b(?:call|jmp)\s+__\w+",asm),"Freestanding compiler helper")
    require(not re.search(r"%(?:[xyz]mm|mm)\d",asm),"Vector register")
    objects={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",asm)
             if k.startswith(("g_p57_","f61","seal"))}
    require(objects["f61"]==196 and objects["seal"]==104,"Persistent state drift")
    frames={}
    for section in proc.stderr.split("In function ")[1:]:
        match=re.search(r"stack usage (?:is|might be) (\d+) bytes",section)
        name=re.search(r"(f61_\w+|run_op_factored_neural_patch|p57_\w+|seal_\w+|sha256_\w+)",section.splitlines()[0])
        if name and match:
            frames[name[1]]=int(match[1])
    require({"f61_queue","f61_leaf"}<=frames.keys(),"Missing stack estimates")
    return dict(scope="32-bit GCC assembly only",core=digest(core().encode()),guest=digest(source.encode()),
                assembly=digest(asm.encode()),frames=frames,objects=objects,object_bytes=sum(objects.values()),
                sources={f.name:digest(f.read_bytes()) for f in (Path(__file__),HERE/"check_oracle.json",
                         HERE/"check_live_seal.py",HERE/"stage_search.py",HERE/"serial_search.py")})


def reference_reply(raw):
    """The only expected byte change for existing calls is the OP42 extension."""
    out=[]
    for line in raw.splitlines(keepends=True):
        if b'"n_registered_modules":' in line:
            row=json.loads(line)
            require(row["opcode"]==42 and row["n_registered_modules"]==len(row["modules"])<64 and
                    all(m["op"]!=61 for m in row["modules"]),"Unexpected registry")
            encode=lambda x:json.dumps(x,separators=(",",":")).encode()+b"\n"
            require(line==encode(row),"OP42 framing changed")
            row["modules"].append(REGISTRATION)
            row["n_registered_modules"]+=1
            line=encode(row)
        out.append(line)
    return b"".join(out)


def make_images(run,base,parent):
    import stage_search as st
    require(base["elf_sha256"]==build.CONTROL["build"] and digest(parent.read_bytes())==SERIAL["images"]["native"]
            and st.registry(SERIAL["stage"],False)==build.work_check(),"Wrong serial parent")
    images={}
    for method in ("both","control"):
        folder=run/("fixed_"+method)
        folder.mkdir()
        obj=folder/"v11_core_registry.o"
        build.compile_unit(core(),obj)
        legacy=folder/"v11_legacy_ops.o"
        build.compile_unit(guest(method),legacy)
        images[method]=st.link(run,base["source_sha256"],obj,folder/"guest.elf",overrides=folder)
        if method=="both":
            for mode in ("inverse","suppress","contract"):
                overrides=folder/mode
                overrides.mkdir()
                for old in (run/mode).glob("*.o"):
                    os.link(old,overrides/old.name)
                os.link(legacy,overrides/legacy.name)
                images[mode]=st.link(run,base["source_sha256"],obj,folder/(mode+".elf"),overrides=overrides)
    # NE15 has its own external module provider, and compatibility has only
    # four translation units. Keep those two independent images unchanged.
    obj=run/("stage_"+SERIAL["stage"])/"v11_core_registry.o"
    for kind in ("compat","ne15"):
        images[kind]=st.link(run,base["source_sha256"],obj,parent.parent/(kind+".elf"),
                             overrides=parent.parent,compat=kind=="compat",mixed=kind=="ne15")
        require(digest(images[kind].read_bytes())==SERIAL["images"][kind],"Variant hash changed")
    return images


def regression(rows,ref,focused,images,launch):
    counts=collections.Counter()
    replies=[]
    for i,(name,pin,answer) in enumerate(rows):
        key="compat" if name=="regression/boots/compat" else name.split("/")[0]
        if key not in images:
            key="both"
        base=focused/name.removeprefix("focused/") if name.startswith("focused/") else ref/name
        packet=Path(str(base)+".holo.bin").read_bytes()
        raw=Path(str(base)+".serial.txt").read_bytes()
        require(digest(packet)==pin and digest(raw)==answer,"Old reference drift")
        expected=raw if key in ("ne15","compat") else reference_reply(raw)
        rc,wire=launch(images[key],packet,f"reg_{i}")
        require(rc==(3 if b'"tape_initialized":false' in raw else 1) and wire==expected,name)
        counts[(key if expected==raw else key+"_registry")]+=1
        replies.append((name,pin,digest(wire)))
    require(len(replies)==237 and sum(v for k,v in counts.items() if k.endswith("_registry"))==12,
            "Regression or registration count")
    return dict(counts=dict(counts),sha256=digest(json.dumps(replies,separators=(",",":")).encode()))


def live(ref):
    from stage_search import bs,h
    import check_stage as gate
    import serial_search as uart
    r=bs.gf.r
    if ref:
        ref=ref.resolve(strict=True)
        require(ref.parent==Path(os.environ["TMPDIR"]).resolve(strict=True),"Wrong managed allocation")
        gate.manifest(ref)
        run=h.prepare_run()
        base=h.compile_vm_v151(run)
        r.neo.build(h,base)
        for mode in ("inverse","suppress","contract"):
            r.control_image(run,base,mode)
    else:
        run,base,_=r.run_suite()
        ref=run
    print("Fixed-model workspace",run,flush=True)
    rows,_=gate.manifest(ref)
    for name,d in build.CONTROL["images"].items():
        require(digest((run/name).read_bytes())==d,"Baseline changed")
    parent=uart.build(run,base,SERIAL["burst"])
    images=make_images(run,base,parent)
    launch=byte_launcher(h,images["both"].parent/"tested")
    result=dict(elf={k:digest(v.read_bytes()) for k,v in images.items()})
    # Compute the 15 independent control replies outside the reference manifest.
    h.SCRATCH=images["both"].parent/"guard"
    bs.gf.exercise(parent)
    rows.extend(("focused/"+name,*pins) for name,pins in FOCUSED["packet_serial"].items())
    result["regressions"]=regression(rows,ref,h.SCRATCH/"boots",images,launch)
    trials=[]

    def boot(key,pkt,name):
        start=time.perf_counter_ns()
        rc,response=launch(images[key],pkt,name)
        called=time.perf_counter_ns()
        require(rc==1,"Guest exit at "+name)
        report=fixed_oracle.verify(pkt,response,ORACLE["block"])
        end=time.perf_counter_ns()
        trials.append(dict(name=name,build=key,packet=digest(pkt),frame=digest(response),
                           launch_ns=called-start,verify_ns=end-called,total_ns=end-start,**report))
        return response

    for i in range(16):
        p=patterned(i,0xffff0000+i)
        frame=boot("both",p,f"mask_{i}")
        require(trials[-1]["masks"][i]==8,"Guard mask")
        require(digest(frame)==json.loads((HERE/"check_fixed.json").read_bytes())["positive"][f"mask_{i}"]["frame"],
                "Guest/host disagreement")
    boot("both",raw_overflow(),"mixed_range")
    main=pivoted(0x618bc,4)
    rejects={}
    for name,bad,done in malformed(main):
        if len(bad)!=len(main):
            bad=bad[:20]+struct.pack("<I",len(bad)-64)+bad[24:]
        rc,answer=launch(images["both"],bad,"bad_"+name)
        require(rc==1 and len(answer)==8+49*done and answer[:4]==b"C611" and answer[-4:]==b"FAIL",name)
        rejects[name]=expect_refusal(fixed_oracle.verify,bad,answer)
    rc,answer=launch(images["both"],main[:16]+bytes(4)+main[20:],"flags0")
    require(rc==3 and b'"tape_initialized":false' in answer,"Unguarded header")
    for outer,encode in ((18,r.pipeline),(44,r.route)):
        pkt=op.packet(outer,encode([(61,main[64:]),(42,b"")]),0x618bc,"nested")
        rc,raw=launch(images["both"],pkt,f"nested_{outer}")
        require(rc==1 and b"standalone_only" in raw and b'"leaf_refused":true' in raw
                and b'"opcode":42,' not in raw and b"C611" not in raw,"Nested OP61")
    for i in range(6):
        pkt=pivoted(0x61aa00+i,256)
        order=("both","control") if i%2 else ("control","both")
        a,b=(boot(k,pkt,f"pair_{i}_{k}") for k in order)
        require(a==b,"Different guest frames")
    big=fixed_wire.fixture(SEARCH["scale"]["seed"],fixed_wire.MAX_JOBS)
    require(digest(boot("both",big,"scale"))==SEARCH["scale"]["wire"],"Scale transcript")
    result.update(trials=trials,refusals=rejects)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    p.add_argument("--reference",type=Path)
    args=p.parse_args()
    report=preflight()
    if args.live:
        require(report==json.loads((HERE/"fixed_preflight.json").read_bytes()),"Recheck preflight")
        live(args.reference)
    else:
        print(json.dumps(report,indent=2,sort_keys=True))
