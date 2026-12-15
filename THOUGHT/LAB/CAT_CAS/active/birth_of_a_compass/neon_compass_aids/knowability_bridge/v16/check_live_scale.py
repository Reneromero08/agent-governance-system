"""Replay the shared workspace and OP63 extension on the pinned guest launcher.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check linked bounds, original packets and independently certified extended results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone experimental solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, charged high tails and the original router snapshot
TAPE-NATIVE LOOP: require two verified closures and a checked result on every accepted OP63 packet
REPRO: repository Python -B -W error v16/check_live_scale.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns as now

import check_scale_guest as tests
from check_scale_guest import b,p,op,proof,HERE,digest,require
import check_live_phase as phase
from check_live_phase import h,gate,bs,link,CONTROL,build,WINNER

TEST=json.loads((HERE/"check_scale_guest.json").read_bytes())
MODES=("inverse","suppress","contract")


def reference(raw):
    out=[]
    for line in raw.splitlines(keepends=True):
        if b'"n_registered_modules":' in line:
            msg=json.loads(line)
            enc=lambda d:json.dumps(d,separators=(",",":")).encode()+b"\n"
            require(msg["opcode"]==42 and line==enc(msg) and
                    msg["n_registered_modules"]==len(msg["modules"])<64 and
                    all(v["op"]!=63 for v in msg["modules"]),"Registry")
            msg["modules"].append(b.REGISTRATION)
            msg["n_registered_modules"]+=1
            line=enc(msg)
        out.append(line)
    return b"".join(out)


def preflight():
    require(__debug__ and b.compiler()==TEST["layout"],"Changed 32-bit module")
    require(phase.preflight()==json.loads((HERE/"phase_guest_plan.json").read_bytes()),"Phase source")
    require(TEST["registration"]==b.REGISTRATION,"Registry manifest")
    for name,sha in TEST["sources"].items():
        phase.frontier.pin(name,sha)
    for (r,_),case in zip(tests.samples(),TEST["cases"],strict=True):
        require(digest(tests.packet(r))==case["packet"],"Input drift")
    bad={name:digest(pkt) for name,pkt in tests.malformed()}
    require(bad==TEST["negative"]["malformed"],"Rejections")
    example=b'QEMU_JSON_BEGIN\n{"opcode":42,"n_registered_modules":0,"modules":[]}\nQEMU_JSON_END\n'
    require(json.loads(reference(example).splitlines()[1])["modules"]==[b.REGISTRATION],"Registry transform")
    return dict(core=TEST["layout"]["source"],legacy=digest(build.source(WINNER).encode()),
                direct=len(TEST["cases"]),malformed=len(bad),bad_headers=2,nested=2,reference_count=237,
                expected_registry_changes=12,
                sources={f.name:digest(f.read_bytes()) for f in (Path(__file__),HERE/"check_scale_guest.json",
                    HERE/"phase_guest_plan.json",HERE/"check_live_phase.py",HERE/"stage_search.py")})


def bounds(elf):
    lines=subprocess.check_output(["readelf","-W","-l",elf],text=True).splitlines()
    loads=[line.split() for line in lines if line.lstrip().startswith("LOAD ")]
    require(loads and all(int(x[2],16)==int(x[3],16) for x in loads),"Unexpected address mapping")
    end=max(int(x[3],16)+int(x[5],16) for x in loads)
    require(end+1048576<=0x04000000,"Loaded bytes crowd physical tapes")
    sizes=list(map(int,subprocess.check_output(["size","-B",elf],text=True).splitlines()[-1].split()[:3]))
    return dict(load_end=end,to_tape=0x04000000-end,text=sizes[0],data=sizes[1],bss=sizes[2])


def images(run,base,folder):
    core=folder/"v11_core_registry.o"
    legacy=folder/"v11_legacy_ops.o"
    b.build.compile_unit(b.core(),core)
    b.build.compile_unit(build.source(WINNER),legacy)
    paths=dict(compat=run/"v11_4tu_backcompat.elf",ne15=run/"mixed.elf")
    for key in ("native",*MODES):
        override=folder
        if key in MODES:
            override=folder/key
            override.mkdir()
            for old in (run/key).glob("*.o"):
                os.link(old,override/old.name)
            os.link(legacy,override/legacy.name)
        paths[key]=link(run,base["source_sha256"],core,folder/(key+".elf"),overrides=override)
    # Check all load segments before attempting a single candidate boot.
    return paths,{k:bounds(v) for k,v in paths.items()}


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


def live(plan):
    require(plan==json.loads((HERE/"scale_guest_plan.json").read_bytes()),"Wrong plan")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Original image "+name)
    folder=run/"s631"
    folder.mkdir()
    paths,sizes=images(run,base,folder)
    regression=replay(run,folder,base["elf_path"],paths)
    elf=paths["native"]
    h.SCRATCH=folder/"extended"
    cases=[]
    for i,((ref,_),known) in enumerate(zip(tests.samples(),TEST["cases"],strict=True)):
        tag=f"extended_{i}"
        start=now()
        pkt=tests.packet(ref)
        msg=h.run_kvm_raw_pkt(elf,pkt,tag)
        raw=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        guest=now()
        h.verify_receipt(msg,pkt,63,ref["seed"],pkt[24:56].hex())
        result=proof.verify(pkt,raw)
        require(result==known["result"] and digest(raw)==known["frame"],"Guest answer "+tag)
        cases.append(dict(packet=digest(pkt),frame=digest(raw),result=result,
                          through_read_ns=guest-start,check_ns=now()-guest))
    rejected=[]
    valid=tests.packet(tests.search.PRIOR["rows"][2])
    bad=[*tests.malformed(),("flags",valid[:16]+bytes(4)+valid[20:]),
         ("seed",valid[:56]+bytes(4)+valid[60:])]
    for name,pkt in bad:
        res=h.run_kvm_raw_pkt(elf,pkt,"bad_"+name,expect_exit_ok=False)
        require(res["rc"]==3 and res["data"].get("tape_initialized") is False and not res["stages"],
                "Expected admission refusal "+name)
        rejected.append([name,digest(pkt),res["data"]["error"]])
    for outer,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        body=encode([(63,valid[64:]),(42,b"")])
        msg,stages=gate.r.refused(elf,outer,body,"nested_"+str(outer))
        require(msg["leaf_refused"] and len(stages)==1 and stages[0]["error"]=="standalone_only","Nested leaf")
    report=dict(images={k:digest(v.read_bytes()) for k,v in paths.items()},sizes=sizes,regression=regression,
                extended=cases,malformed=rejected,nested=2,
                sources={"scale_guest_plan.json":digest((HERE/"scale_guest_plan.json").read_bytes())})
    with (run/"scale_live.json").open("x") as fp:
        json.dump(report,fp,sort_keys=True,indent=2)
        fp.write("\n")
    print("PASS",run/"scale_live.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    opts=parser.parse_args()
    result=preflight()
    if opts.live:
        live(result)
    else:
        print(json.dumps(result,indent=2,sort_keys=True))
