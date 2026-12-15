"""Verify the phase-shared workspace in all regression and control images.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve registered consumers under serial reuse and reject malformed cases
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite guest parity and space test
CARRIER: catalytic_tape
GEOMETRY: two original tapes, unchanged rollback and one 36-row shared basis
TAPE-NATIVE LOOP: compare each admitted stage and both routers with the guarded guest
REPRO: repository Python -B -W error v16/check_live_phase.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

import frontier
import phase_preflight
import check_phase as check
from check_phase import native,ritz,WINNER,HERE,digest,require
from check_live_ritz import gate,h,bs,link,CONTROL

build=native.b
TEST=json.loads((HERE/"check_phase.json").read_bytes())
LAYOUT=json.loads((HERE/"phase_preflight.json").read_bytes())
GROUPS=("native","ne15","compat","inverse","suppress","contract")


def direct():
    for job,row in zip(check.plan(),TEST["rows"],strict=True):
        _,code,seed,body,bus,arbitrary,hard=job
        if bus is not None or arbitrary:
            continue
        packet,hashed,header=h.pack_holo_pkt(code,body,seed,"phase"+str(seed))
        require(row["packet"]==hashed and header==packet[24:56].hex(),"Native packet changed")
        yield code,seed,packet,[(code,body,hard)],row["reply"]


def pipelines():
    steps=[(code,body,hard) for category,code,_,body,_,_,hard in check.plan() if category=="alternate"]
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        seed=0x4b42a000+code
        body=encode([(c,b) for c,b,_ in steps])
        packet,_,_=h.pack_holo_pkt(code,body,seed,"phase_mix"+str(code))
        yield code,seed,packet,steps,None


def preflight():
    require(__debug__ and TEST["winner"]==WINNER,"Optimized interpreter or different selection")
    for obj in (TEST,LAYOUT,check.STUDY):
        for name,sha in obj["sources"].items():
            frontier.pin(name,sha)
    phase_preflight.validate(LAYOUT["layouts"])
    require(build.compiler(WINNER)==LAYOUT["layouts"][WINNER],"Different 32-bit compiler output")
    require([[op,digest(body)] for op,body in check.bad_packets()]==TEST["malformed"],"Rejection plan")
    pins=[Path(__file__),HERE/"check_phase.json",HERE/"check_stage.py",HERE/"stage_search.py"]
    return dict(variant=WINNER,groups=list(GROUPS),malformed=len(TEST["malformed"]),
                inputs=[[op,digest(pkt),len(steps)] for op,_,pkt,steps,_ in (*direct(),*pipelines())],
                sources={p.name:digest(p.read_bytes()) for p in pins})


def link_all(run,base):
    folder=run/"phase"
    folder.mkdir()
    obj=folder/"v11_legacy_ops.o"
    build.ritz.compile_unit(build.source(WINNER),obj)
    images={}
    for key in GROUPS:
        overrides=folder
        if key in ("inverse","suppress","contract"):
            overrides=folder/key
            overrides.mkdir()
            for existing in (run/key).glob("*.o"):
                os.link(existing,overrides/existing.name)
            os.link(obj,overrides/obj.name)
        images[key]=link(run,base["source_sha256"],run/"v11_core_registry.o",folder/(key+".elf"),
                         overrides=overrides,mixed=key=="ne15",compat=key=="compat")
    return images


def pair(images,job):
    code,seed,pkt,steps,prior=job
    replies=[]
    for i,elf in enumerate(images):
        tag=f"phase_{seed}_{i}"
        response=h.run_kvm_raw_pkt(elf,pkt,tag)
        h.verify_receipt(response,pkt,code,seed,pkt[24:56].hex())
        msgs=response["stages"] if code in (18,44) else [response["data"]]
        for (c,body,hard),msg in zip(steps,msgs,strict=True):
            check.verify(c,body,native.op.seal.frame(msg,len(steps)>1),hard)
        replies.append(digest((h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()))
    require(replies[0]==replies[1],"Different guest results for "+str(seed))
    if prior:
        require(prior==replies[0],"Different native result for "+str(seed))
    return [digest(pkt),replies[0]]


def live(plan):
    require(plan==json.loads((HERE/"phase_guest_plan.json").read_bytes()),"Plan drift")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Unexpected original "+name)
    images=link_all(run,base)
    elf=images["native"]
    folder=elf.parent
    replay=gate.replay(run,folder/"replay",images)
    h.SCRATCH=folder/"guarded"
    bs.gf.exercise(elf)
    focus=native.op.FOCUS["packet_serial"]
    for name,pins in focus.items():
        require([digest((h.SCRATCH/"boots"/(name+x)).read_bytes()) for x in
                (".holo.bin",".serial.txt")]==pins,"Guarded packet changed")
    h.SCRATCH=folder/"paired"
    both=(base["elf_path"],elf)
    replies=[pair(both,job) for job in (*direct(),*pipelines())]
    refusals=[]
    for i,(code,bad) in enumerate(check.bad_packets()):
        msg,stages=gate.r.refused(elf,code,bad,f"reject_{i}",preinit=True)
        require(not stages,"Malformed packet reached stage")
        refusals.append([code,digest(bad),msg["error"]])
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        items=[(11,check.problem(11,11,40,1,True)),(14,check.problem(14,12,40,2,True)[:-1])]
        _,stages=gate.r.refused(elf,code,encode(items),"blocked_"+str(code))
        require(not stages,"Late refusal after earlier stage")
    sizes=[list(map(int,subprocess.check_output(["size","-B",p],text=True).splitlines()[-1].split()[:3]))
           for p in both]
    require(sizes[0][2]==19503264 and sizes[1][2]<sizes[0][2],"Linked memory")
    report=dict(regression=replay,focused=len(focus),paired=replies,refusals=refusals,container_refusals=2,
                images={k:digest(v.read_bytes()) for k,v in images.items()},sizes=sizes,
                fields=["text","data","bss"],sources={"phase_guest_plan.json":digest(
                    (HERE/"phase_guest_plan.json").read_bytes())})
    with (run/"phase_live.json").open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2)
        f.write("\n")
    print("PASS",run/"phase_live.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    args=parser.parse_args()
    plan=preflight()
    if args.live:
        live(plan)
    else:
        print(json.dumps(plan,sort_keys=True,indent=2))
