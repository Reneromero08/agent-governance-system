"""Prepare 32-bit compiler receipts and a managed-only guest replay.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check three guest layouts with a matched seven-client completion registry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_cavity.py --preflight
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, QEMU/KVM only for --live
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import check_live_multiplicity as old
from check_live_multiplicity import prior,gate,bs,h,link,CONTROL,GROUPS,build,op,managed,read
import check_cavity as tests
import run_cavity as runner
from run_cavity import panel,cg,z,require,digest,HERE


def held():
    for i,row in enumerate(read("cavity_time")["rows"]):
        job,problem=panel.fixture(i)
        require(digest(job.pkt)==row["packet"],"Packet changed")
        yield job,problem,row


def preflight():
    require(__debug__ and old.preflight()==read("multiplicity_guest_plan"),"Parent preflight")
    record=runner.pins()
    mode=record["mode"]
    layouts={k:cg.layout(k,mode) for k in runner.LAYOUTS.values()}
    registry=z.assembly(cg.core())
    require(registry["symbols"]==read("basis_guest_plan")["registry"]["symbols"] and
            registry["symbols"]["g_v11_stage_snapshot"]==16384,"Stage recovery")
    bad=[digest(data) for data in tests.bad4()]
    require(bad==record["bad"],"Rejection set")
    pairs=[[j.code,digest(j.pkt),None if r["unseeded"] else r["answers"][0]] for j,_,r in held()]
    files=("check_live_cavity.py","check_cavity.json","cavity_time.json","run_cavity.py",
           "check_live_multiplicity.py","multiplicity_guest_plan.json","basis_guest_plan.json")
    return dict(mode=mode,layouts=layouts,registry=registry,pairs=pairs,bad=bad,
                sources={k:digest((HERE/k).read_bytes()) for k in files})


def new_pair(images,job,problem,row):
    # QEMU uses the public seed. Only seeded native images are expected
    # to have exactly the same serial binding as the actual guest.
    hashes=[]
    for i,elf in enumerate(images):
        tag=f"cv_{row['seed']}_{i}"
        response=h.run_kvm_raw_pkt(elf,job.pkt,tag)
        h.verify_receipt(response,job.pkt,job.code,row["seed"],job.pkt[24:56].hex())
        wire=op.seal.frame(response["data"])
        panel.verify(job,problem,wire,row["shape"][-1])
        hashes.append(digest((h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()))
    require(hashes[0]==hashes[1] and (row["unseeded"] or hashes[0]==row["answers"][0]),"Serial mismatch")
    return [digest(job.pkt),hashes[0]]


def link_all(run,base,folder,which,plan):
    reg=folder/"v11_core_registry.o"
    obj=folder/"v11_legacy_ops.o"
    for source,target,sha in ((cg.core(),reg,plan["registry"]["source"]),
            (cg.source(which,plan["mode"]),obj,plan["layouts"][which]["source"])):
        require(digest(source.encode())==sha,"Changed compiler input")
        build.compile_unit(source,target)
    images={}
    for key in GROUPS:
        overrides=folder
        if key in ("inverse","suppress","contract"):
            overrides=folder/key
            overrides.mkdir()
            for existing in (run/key).glob("*.o"):
                os.link(existing,overrides/existing.name)
            os.link(obj,overrides/obj.name)
        images[key]=link(run,base["source_sha256"],reg,folder/(key+".elf"),
                         overrides=overrides,mixed=key=="ne15",compat=key=="compat")
    nm=subprocess.check_output(["nm","-S","--defined-only",images["native"]],text=True)
    values=re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [Bb] v16_store$",nm,re.M)
    require(len(values)==1 and int(values[0],16)==plan["layouts"][which]["symbols"]["v16_store"],"Linked bank")
    return images


def execute(plan,layout):
    require(plan==read("cavity_guest_plan"),"Changed plan")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    target=Path(os.environ["TMPDIR"])
    require(target.is_absolute() and target.resolve(strict=True)==target and managed(status,str(target),os.environ),
            "Use this turn's managed temporary allocation")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Unexpected original "+name)
    folder=run/("cavity_"+layout)
    folder.mkdir()
    images=link_all(run,base,folder,runner.LAYOUTS[layout],plan)
    elf=images["native"]
    replay=gate.replay(run,folder/"replay",images)
    h.SCRATCH=folder/"guarded"
    bs.gf.exercise(elf)
    for name,pins in op.FOCUS["packet_serial"].items():
        require([digest((h.SCRATCH/"boots"/(name+x)).read_bytes()) for x in
                (".holo.bin",".serial.txt")]==pins,"Guarded packet changed")
    h.SCRATCH=folder/"paired"
    pair=base["elf_path"],elf
    phase=prior.prior
    paired=[phase.pair(pair,job) for job in (*phase.direct(),*phase.pipelines(),*old.extra())]
    fresh=[new_pair(pair,*args) for args in held()]
    h.SCRATCH=folder/"extra"
    cubes=prior.additional(elf)
    refusals=[]
    for i,(code,bad) in enumerate(prior.test.malformed()):
        msg,stages=gate.r.refused(elf,code,bad,"reject_"+str(i),preinit=True)
        require(not stages,"Malformed packet executed")
        refusals.append([code,digest(bad),msg["error"]])
    invalid=[]
    for i,bad in enumerate(tests.bad4()):
        msg,stages=gate.r.refused(elf,4,bad,"invalid_cv_"+str(i),preinit=True)
        require(not stages,"Invalid OP4 executed")
        invalid.append([digest(bad),msg["error"]])
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        data=prior.test.cube(0)[1]
        _,stages=gate.r.refused(elf,code,encode([(22,data),(22,data+b"\0")]),"blocked_"+str(code))
        require(not stages,"Late refusal")
    sizes=[list(map(int,subprocess.check_output(["size","-B",p],text=True).splitlines()[-1].split()[:3]))
           for p in pair]
    parent=read("basis_guest_plan")
    require(replay["matched"]==parent["regression"] and len(paired)==parent["paired"]+len(read("multiplicity_guest_plan")["pairs"])
            and len(fresh)==len(plan["pairs"]) and [x[0] for x in invalid]==plan["bad"]
            and sizes[0][2]==19503264 and sizes[1][2]<sizes[0][2] and
            [x[:2] for x in refusals]==parent["invalid"] and
            [x[:2] for x in cubes]==[x[:2] for x in parent["cubes"]],"Live coverage")
    rec=dict(layout=layout,regression=replay,focused=parent["focused"],paired=paired,cubes=cubes,
             refusals=refusals,fresh=fresh,invalid=invalid,nested=2,images={k:digest(v.read_bytes()) for k,v in images.items()},
             sizes=sizes,fields=["text","data","bss"],plan=digest((HERE/"cavity_guest_plan.json").read_bytes()))
    path=folder/"cavity_live.json"
    with path.open("x") as f:
        json.dump(rec,f,sort_keys=True,indent=2)
        f.write("\n")
    print("PASS",path)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",choices=runner.LAYOUTS)
    args=parser.parse_args()
    plan=preflight()
    if args.live:
        execute(plan,args.live)
    else:
        print(json.dumps(plan,separators=(",",":"),sort_keys=True))
