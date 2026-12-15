"""Preflight the two generated units and replay them on the existing launcher.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_compact.py --preflight
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64, QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from time import perf_counter_ns as now

import compact_bench as bench
import run_compact as host
from compact_checked import b,d,HERE,require,digest
import check_live_scale as live
from check_live_scale import phase,tests,gate,h,CONTROL,link

STUDY=json.loads((HERE/"compact_bench.json").read_bytes())


def answers():
    for (r,_),job in zip(tests.samples(),d.PRIOR["cases"],strict=True):
        yield tests.packet(r),job["frame"],job["result"]
    for pkt,job in zip(bench.inputs(),STUDY["rows"],strict=True):
        require(digest(pkt)==job["packet"],"New packet")
        yield pkt,job["frame"],job["proof"]


def preflight():
    require(__debug__ and live.preflight()==json.loads((HERE/"scale_guest_plan.json").read_bytes()),"Old plan")
    test=host.pins()
    layout=host.checked.compiler()
    require(test["layout"]==layout and STUDY["images"]["checked"]==test["alternating"]["images"]["main"],
            "Different compact build")
    for name,sha in STUDY["sources"].items():
        phase.frontier.pin(name,sha)
    packets=[[digest(pkt),frame] for pkt,frame,_ in answers()]
    require(len(packets)==len(set(x[0] for x in packets))==28,"Answer set")
    files=(Path(__file__),HERE/"check_live_scale.py",HERE/"scale_guest_plan.json",HERE/"compact_bench.json",
           HERE/"run_compact.py",HERE/"run_scale.py",HERE/"check_compact.json")
    return dict(registry=layout["registry"]["source"],legacy=layout["legacy"]["source"],answers=packets,
                replay=237,legacy_pairs=len(list(phase.direct()))+len(list(phase.pipelines())),
                malformed=18,legacy_invalid=test["alternating"]["legacy_invalid"],nested=2,
                sources={f.name:digest(f.read_bytes()) for f in files})


def measure(elf):
    info=live.bounds(elf)
    nm=subprocess.check_output(["nm","-S","--defined-only",elf],text=True)
    shared=re.findall(r"^[0-9a-f]+ ([0-9a-f]+) [Bb] shared$",nm,re.M)
    require(len(shared)==1 and int(shared[0],16)==d.POOL and
            re.search(r"^[0-9a-f]+ 0*4 R cm_memory$",nm,re.M) and
            not re.search(r"\b(?:s63_terms|s63_cells|v16_store)$",nm,re.M),"Linked storage")
    return info


def images(run,base,folder,plan):
    core=folder/"v11_core_registry.o"
    other=folder/"v11_legacy_ops.o"
    for name,src,out in (("registry",host.checked.core(),core),("legacy",d.legacy(),other)):
        require(digest(src.encode())==plan[name],"Source changed before link")
        b.build.compile_unit(src,out)
    paths=dict(compat=run/"v11_4tu_backcompat.elf",ne15=run/"mixed.elf")
    for name in ("native",*live.MODES):
        override=folder
        if name in live.MODES:
            override=folder/name
            override.mkdir()
            for old in (run/name).glob("*.o"):
                os.link(old,override/old.name)
            os.link(other,override/other.name)
        paths[name]=link(run,base["source_sha256"],core,folder/(name+".elf"),overrides=override)
    sizes={k:(live.bounds(p) if k in ("ne15","compat") else measure(p)) for k,p in paths.items()}
    sizes["original"]=live.bounds(base["elf_path"])
    require(sizes["original"]["bss"]-sizes["native"]["bss"]>7500000,"Unexpected linked growth")
    return paths,sizes


def positive(elf):
    cases=[]
    for i,(pkt,frame,proof) in enumerate(answers()):
        tag=f"compact_{i}"
        seed=struct.unpack_from("<I",pkt,56)[0]
        start=now()
        msg=h.run_kvm_raw_pkt(elf,pkt,tag)
        raw=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        guest=now()
        h.verify_receipt(msg,pkt,63,seed,pkt[24:56].hex())
        actual=tests.proof.verify(pkt,raw)
        require(actual==proof and digest(raw)==frame,"Guest result "+tag)
        cases.append(dict(packet=digest(pkt),frame=frame,result=actual,read_ns=guest-start,check_ns=now()-guest))
    return cases


def negative(elf):
    valid=tests.packet(tests.search.PRIOR["rows"][2])
    invalid=[*tests.malformed(),("flags",valid[:16]+bytes(4)+valid[20:]),
             ("seed",valid[:56]+bytes(4)+valid[60:])]
    refused=[]
    for name,pkt in invalid:
        res=h.run_kvm_raw_pkt(elf,pkt,"bad_"+name,expect_exit_ok=False)
        require(res["rc"]==3 and res["data"].get("tape_initialized") is False and not res["stages"],name)
        refused.append([name,digest(pkt),res["data"]["error"]])
    for outer,encode in ((18,gate.r.pipeline),(44,gate.r.route)):
        body=encode([(63,valid[64:]),(42,b"")])
        msg,stages=gate.r.refused(elf,outer,body,"nested_"+str(outer))
        require(msg["leaf_refused"] and len(stages)==1 and stages[0]["error"]=="standalone_only","Nested OP63")
    bad=[]
    for i,(code,body) in enumerate(phase.check.bad_packets()):
        msg,stages=gate.r.refused(elf,code,body,f"legacy_{i}",preinit=True)
        require(not stages,"Malformed legacy job")
        bad.append([code,digest(body),msg["error"]])
    return refused,bad


def execute(plan):
    require(plan==json.loads((HERE/"compact_guest_plan.json").read_bytes()),"Unexpected live plan")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Original image "+name)
    folder=run/"compact"
    folder.mkdir()
    paths,sizes=images(run,base,folder,plan)
    replay=live.replay(run,folder,base["elf_path"],paths)
    h.SCRATCH=folder/"paired"
    pair=(base["elf_path"],paths["native"])
    compared=[phase.pair(pair,j) for j in (*phase.direct(),*phase.pipelines())]
    h.SCRATCH=folder/"solver"
    cases=positive(pair[1])
    invalid,legacy=negative(pair[1])
    require(len(invalid)==plan["malformed"] and len(legacy)==plan["legacy_invalid"]
            and len(compared)==plan["legacy_pairs"] and replay["matched"]==plan["replay"] and
            [[r["packet"],r["frame"]] for r in cases]==plan["answers"],"Live coverage")
    report=dict(images={k:digest(v.read_bytes()) for k,v in paths.items()},sizes=sizes,regression=replay,
                paired=compared,cases=cases,invalid=invalid,legacy_invalid=legacy,nested=2,
                plan=digest((HERE/"compact_guest_plan.json").read_bytes()))
    with (run/"compact_live.json").open("x") as fp:
        json.dump(report,fp,sort_keys=True,indent=2)
        fp.write("\n")
    print("PASS",run/"compact_live.json")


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
