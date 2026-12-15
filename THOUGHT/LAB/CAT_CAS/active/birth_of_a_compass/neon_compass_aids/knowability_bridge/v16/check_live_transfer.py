"""Compile five guest layouts and preserve the entire matched replay plan.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: retain all regressions, include fresh packets and pair every build with the guarded registry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_transfer.py --preflight
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, QEMU/KVM only for --live
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import check_live_cavity as parent_gate
from check_live_cavity import old,prior,gate,bs,h,link,CONTROL,GROUPS,build,op,managed,read,tests,new_pair
import run_transfer as runner
from run_transfer import cg,z,require,digest,HERE,tune
import transfer_time as panel


def held():
    yield from parent_gate.held()
    for i,row in enumerate(read("transfer_time")["rows"]):
        job,problem=panel.fixture(i)
        require(digest(job.pkt)==row["packet"],"Transfer packet changed")
        yield job,problem,row


def preflight():
    require(__debug__,"Run without -O")
    prior.ownership_controls()
    parent=read("cavity_guest_plan")
    for k,v in parent["sources"].items():
        build.pin(HERE/k,v)
    record=runner.pins()
    layouts={key:tune.layout(*record["plans"][key]) for key in runner.LAYOUTS}
    registry=z.assembly(cg.core())
    require(registry==parent["registry"] and CONTROL["boots"]==222 and len(op.FOCUS["packet_serial"])==15,
            "Changed registry or reference set")
    pairs=[[j.code,digest(j.pkt),None if r["unseeded"] else r["answers"][0]] for j,_,r in held()]
    require(len(pairs)==28 and pairs[:15]==parent["pairs"] and parent["bad"]==record["bad"],"Coverage")
    files=("check_live_transfer.py","check_cavity.json","transfer_time.json","run_transfer.py",
           "check_live_cavity.py","cavity_guest_plan.json","check_transfer.json")
    return dict(plans=record["plans"],layouts=layouts,registry=registry,pairs=pairs,bad=parent["bad"],
                sources={k:digest((HERE/k).read_bytes()) for k in files})


def link_all(run,base,folder,which,plan):
    reg=folder/"v11_core_registry.o"
    obj=folder/"v11_legacy_ops.o"
    for source,target,sha in ((cg.core(),reg,plan["registry"]["source"]),
            (tune.source(*plan["plans"][which]),obj,plan["layouts"][which]["source"])):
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
    require(plan==read("transfer_guest_plan"),"Changed plan")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    target=Path(os.environ["TMPDIR"])
    require(target.is_absolute() and target.resolve(strict=True)==target and managed(status,str(target),os.environ),
            "Use this turn's managed temporary allocation")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Unexpected original "+name)
    folder=run/("transfer_"+layout)
    folder.mkdir()
    images=link_all(run,base,folder,layout,plan)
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
             sizes=sizes,fields=["text","data","bss"],plan=digest((HERE/"transfer_guest_plan.json").read_bytes()))
    path=folder/"transfer_live.json"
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
