"""Prepare matched guest replays for the selected multiplicity compiler.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve all guest regression groups and compare repeated and unstructured signed triples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_multiplicity.py --preflight
HARDWARE DEPENDENCY: GCC i386, QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import check_live_basis as prior
from check_live_basis import gate,bs,h,link,CONTROL,GROUPS,build,op,managed
import run_multiplicity as runner
from run_multiplicity import tests,panel,b,g,z,require,HERE,digest
from basis_build import read


def extra():
    for i,row in enumerate(read("multiplicity_time")["rows"]):
        job,data=panel.fixture(i)
        require(digest(job.pkt)==row["packet"],"Case changed")
        yield (job.code,panel.SEED+i,job.pkt,[(job.code,data,row["shape"][-1])],
               None if row["unseeded"] else row["answers"][0])


def preflight():
    require(__debug__ and prior.preflight()==read("basis_guest_plan"),"Preflight controls")
    record=runner.pins()
    route=record["route"]
    layouts={name:b.layout(*tests.method(name,route)) for name in tests.NAMES}
    require(layouts["dense"]["symbols"]==layouts["compiled"]["symbols"] and
            layouts["dense"]["static_bytes"]==10837754,"Moved storage")
    controls=read("basis_guest_plan")
    for k in g.CHECKED:
        require(layouts[k]["symbols"]==controls["legacy"][k]["symbols"],"Changed compressed storage")
    files=(Path(__file__),*(HERE/name for name in ("check_multiplicity.json","multiplicity_time.json",
        "run_multiplicity.py","basis_guest_plan.json","check_live_basis.py","check_multiplicity.py")))
    return dict(route=route,layouts=layouts,registry=controls["registry"]["source"],
                pairs=[[c,digest(p),answer] for c,_,p,_,answer in extra()],
                sources={f.name:digest(f.read_bytes()) for f in files})


def link_all(run,base,folder,which,plan):
    reg=folder/"v11_core_registry.o"
    obj=folder/"v11_legacy_ops.o"
    for source,target,sha in ((z.core(),reg,plan["registry"]),
            (b.source(*tests.method(which,plan["route"])),obj,plan["layouts"][which]["source"])):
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
    require(plan==read("multiplicity_guest_plan"),"Changed plan")
    status=json.loads(subprocess.check_output(["codex-scratch","status","--json"]))["turns"]
    target=Path(os.environ["TMPDIR"])
    require(target.is_absolute() and target.resolve(strict=True)==target and managed(status,str(target),os.environ),
            "Use this turn's managed temporary allocation")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Unexpected original "+name)
    folder=run/("multiplicity_"+layout)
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
    paired=[phase.pair(pair,job) for job in (*phase.direct(),*phase.pipelines(),*extra())]
    h.SCRATCH=folder/"extra"
    cubes=prior.additional(elf)
    refusals=[]
    for i,(code,bad) in enumerate(prior.test.malformed()):
        msg,stages=gate.r.refused(elf,code,bad,"reject_"+str(i),preinit=True)
        require(not stages,"Malformed packet executed")
        refusals.append([code,digest(bad),msg["error"]])
    for code,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        data=prior.test.cube(0)[1]
        _,stages=gate.r.refused(elf,code,encode([(22,data),(22,data+b"\0")]),"blocked_"+str(code))
        require(not stages,"Late refusal")
    sizes=[list(map(int,subprocess.check_output(["size","-B",p],text=True).splitlines()[-1].split()[:3]))
           for p in pair]
    parent=read("basis_guest_plan")
    require(replay["matched"]==parent["regression"] and len(paired)==parent["paired"]+len(plan["pairs"])
            and sizes[0][2]==19503264 and sizes[1][2]<sizes[0][2] and
            [x[:2] for x in refusals]==parent["invalid"] and
            [x[:2] for x in cubes]==[x[:2] for x in parent["cubes"]],"Live coverage")
    rec=dict(layout=layout,regression=replay,focused=parent["focused"],paired=paired,cubes=cubes,
             refusals=refusals,nested=2,images={k:digest(v.read_bytes()) for k,v in images.items()},
             sizes=sizes,fields=["text","data","bss"],plan=digest((HERE/"multiplicity_guest_plan.json").read_bytes()))
    path=folder/"multiplicity_live.json"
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
