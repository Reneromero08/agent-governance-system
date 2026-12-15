"""Compile the checked basis bank and prepare a paired guest replay.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preflight both guarded builds and bind the complete replay to managed disk-backed storage
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_basis.py --preflight
HARDWARE DEPENDENCY: GCC i386. QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

import check_live_phase as prior
from check_live_phase import gate,h,bs,link,CONTROL,GROUPS
from check_live_wide import managed,ownership_controls
import run_basis as runner
from run_basis import test,z,g,require,digest,HERE,op
from basis_build import read,build,WINNER


def cubes():
    cases=read("check_basis")["cubes"]
    for i,case in enumerate(cases):
        if test.CASES[i][3]>=0:
            continue
        job,body=test.cube(i)
        require(digest(job.pkt)==case["packet"],"Cube drift")
        yield job.code,job.pkt,[(job.code,body,case["corrected"]["count"])],case["corrected"]["digests"][0]
    mix=[(test.CASES[i][0],test.cube(i)[1],346) for i in range(3)]
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        payload=encode([(c,data) for c,data,_ in mix])
        yield code,op.packet(code,payload,0x4b437000+code,"cubes"+str(code)),mix,None


def layout(method):
    obj=z.assembly(g.harden(z.source(method)))
    expected=dict(z.PRIOR[WINNER]["symbols"],v16_store=z.size(method))
    require(obj["symbols"]==expected and all("run_op_"+n in obj["frames"] for n in z.NAMES),"Array drift")
    return obj


def preflight():
    ownership_controls()
    require(__debug__ and prior.preflight()==read("phase_guest_plan"),"Unreviewed parent")
    runner.pins()
    for name in ("basis_stage","check_basis"):
        for k,sha in read(name)["sources"].items():
            build.pin(HERE/k,sha)
    invalid=[[code,digest(body)] for code,body in test.malformed()]
    require(len(invalid)==100 and invalid==read("check_basis")["rejected"],"Rejection plan")
    repaired=[[c,digest(p),len(items),sha] for c,p,items,sha in cubes()]
    focus=len(op.FOCUS["packet_serial"])
    require(CONTROL["boots"]==222 and len(repaired)==9 and focus==15,"Replay manifest")
    registry=z.assembly(z.core())
    require(registry["static_bytes"]==18476 and registry["symbols"]["g_v11_stage_snapshot"]==16384,
            "Snapshot changed")
    files=(Path(__file__),*(HERE/k for k in ("check_basis.json","basis_stage.json","run_basis.py",
          "check_live_phase.py","check_live_wide.py","phase_guest_plan.json","check_stage.py","stage_search.py")))
    return dict(legacy={k:layout(k) for k in g.CHECKED},registry=registry,groups=list(GROUPS),
                regression=CONTROL["boots"],focused=focus,cubes=repaired,invalid=invalid,nested=2,
                paired=len(read("phase_guest_plan")["inputs"]),sources={p.name:digest(p.read_bytes()) for p in files})


def link_all(run,base,folder,method,plan):
    reg=folder/"v11_core_registry.o"
    other=folder/"v11_legacy_ops.o"
    for src,obj,pin in ((z.core(),reg,plan["registry"]),(g.harden(z.source(method)),other,plan["legacy"][method])):
        require(digest(src.encode())==pin["source"],"Link input")
        build.compile_unit(src,obj)
    images={}
    for key in GROUPS:
        overrides=folder
        if key in ("inverse","suppress","contract"):
            overrides=folder/key
            overrides.mkdir()
            for existing in (run/key).glob("*.o"):
                os.link(existing,overrides/existing.name)
            os.link(other,overrides/other.name)
        images[key]=link(run,base["source_sha256"],reg,folder/(key+".elf"),
                         overrides=overrides,mixed=key=="ne15",compat=key=="compat")
    nm=subprocess.check_output(["nm","-S","--defined-only",images["native"]],text=True)
    values=re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [Bb] v16_store$",nm,re.M)
    require(len(values)==1 and int(values[0],16)==z.size(method),"Linked bank")
    return images


def additional(elf):
    rows=[]
    for i,(code,pkt,items,sha) in enumerate(cubes()):
        tag="basis_cube_"+str(i)
        result=h.run_kvm_raw_pkt(elf,pkt,tag)
        h.verify_receipt(result,pkt,code,struct.unpack_from("<I",pkt,56)[0],pkt[24:56].hex())
        msgs=result["stages"] if code in (18,44) else [result["data"]]
        for msg,(leaf,data,count) in zip(msgs,items,strict=True):
            g.check(leaf,data,op.seal.frame(msg,len(items)>1),True)
            require(msg["final_unsat"]==count,"Unexpected residual")
        actual=digest((h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes())
        require(sha is None or actual==sha,"Direct answer")
        rows.append([code,digest(pkt),actual])
    return rows


def execute(plan,method):
    require(plan==read("basis_guest_plan"),"Changed plan")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    target=Path(os.environ["TMPDIR"])
    require(target.is_absolute() and target.resolve(strict=True)==target and managed(status,str(target),os.environ),
            "Use this turn's managed temporary allocation")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Unexpected original "+name)
    folder=run/("basis_"+method)
    folder.mkdir()
    images=link_all(run,base,folder,method,plan)
    elf=images["native"]
    replay=gate.replay(run,folder/"replay",images)
    h.SCRATCH=folder/"guarded"
    bs.gf.exercise(elf)
    for name,pins in op.FOCUS["packet_serial"].items():
        require([digest((h.SCRATCH/"boots"/(name+x)).read_bytes()) for x in
                (".holo.bin",".serial.txt")]==pins,"Guarded packet changed")
    h.SCRATCH=folder/"paired"
    pair=base["elf_path"],elf
    paired=[prior.pair(pair,job) for job in (*prior.direct(),*prior.pipelines())]
    h.SCRATCH=folder/"extra"
    answers=additional(elf)
    refusals=[]
    for i,(code,bad) in enumerate(test.malformed()):
        msg,stages=gate.r.refused(elf,code,bad,"reject_"+str(i),preinit=True)
        require(not stages,"Bad packet reached stage")
        refusals.append([code,digest(bad),msg["error"]])
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        data=test.cube(0)[1]
        _,stages=gate.r.refused(elf,code,encode([(22,data),(22,data+b"\0")]),"blocked_"+str(code))
        require(not stages,"Late refusal")
    sizes=[list(map(int,subprocess.check_output(["size","-B",p],text=True).splitlines()[-1].split()[:3]))
           for p in pair]
    require(sizes[0][2]==19503264 and sizes[1][2]<sizes[0][2] and replay["matched"]==plan["regression"] and
            len(paired)==plan["paired"] and [x[:2] for x in refusals]==plan["invalid"] and
            [x[:2] for x in answers]==[x[:2] for x in plan["cubes"]],"Live coverage")
    report=dict(method=method,regression=replay,focused=plan["focused"],paired=paired,cubes=answers,
                refusals=refusals,nested=2,images={k:digest(v.read_bytes()) for k,v in images.items()},sizes=sizes,
                fields=["text","data","bss"],plan=digest((HERE/"basis_guest_plan.json").read_bytes()))
    record=folder/"basis_live.json"
    with record.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print("PASS",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",choices=g.CHECKED,metavar="METHOD",help="Replay one pinned layout")
    args=parser.parse_args()
    manifest=preflight()
    if args.live:
        execute(manifest,args.live)
    else:
        print(json.dumps(manifest,separators=(",",":"),sort_keys=True))
