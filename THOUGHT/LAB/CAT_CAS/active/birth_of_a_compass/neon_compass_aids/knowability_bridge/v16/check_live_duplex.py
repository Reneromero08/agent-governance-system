"""Link the frozen OP63 compiler choice and run the existing regression launcher.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_duplex.py --preflight
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64, QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import struct
from time import perf_counter_ns as now

import uniform_bench as bench
from uniform_bench import first,study,u,d,b,require,digest,HERE
import check_live_compact as prior
from check_live_compact import live,phase,h,gate,link,CONTROL,tests


def extras():
    new=json.loads((HERE/"uniform_bench.json").read_bytes())
    for gen,rows in ((first.jobs,study.REFERENCE["rows"]),(bench.jobs,new["rows"])):
        for pkt,known in zip(gen(),rows,strict=True):
            require(digest(pkt)==known["packet"],"Extra input")
            yield pkt,known["frame"],known["result"]


def preflight():
    require(__debug__ and prior.preflight()==json.loads((HERE/"compact_guest_plan.json").read_bytes()),"Prior build")
    mode,image=bench.choice()
    layout=u.compiler(mode)
    records=[]
    for k in ("check_uniform24","uniform_bench","uniform_search","check_duplex","duplex_search","duplex_bench"):
        obj=json.loads((HERE/(k+".json")).read_bytes())
        for name,sha in obj["sources"].items():
            phase.frontier.pin(name,sha)
        records.append(obj)
    require(records[0]["layout"]==layout and layout["legacy"]==digest(d.legacy().encode()) and
            records[0]["comparison"]["image"]==image==records[1]["images"]["selected"],"Compiler drift")
    packets=[[digest(pkt),frame] for pkt,frame,_ in (*prior.answers(),*extras())]
    require(len(packets)==len({p[0] for p in packets})==46,"Duplicated inputs")
    files=(Path(__file__),HERE/"check_live_compact.py",HERE/"compact_guest_plan.json",
           HERE/"uniform_bench.json",HERE/"check_uniform24.json")
    return dict(registry=layout["registry"]["source"],legacy=layout["legacy"],answers=packets,
                choice=mode,replay=237,legacy_pairs=len(list(phase.direct()))+len(list(phase.pipelines())),
                malformed=18,legacy_invalid=94,nested=2,sources={j.name:digest(j.read_bytes()) for j in files})


def images(run,base,folder,plan):
    reg=folder/"v11_core_registry.o"
    other=folder/"v11_legacy_ops.o"
    for name,src,obj in (("registry",u.core(plan["choice"]),reg),("legacy",d.legacy(),other)):
        require(digest(src.encode())==plan[name],"Changed link input")
        b.build.compile_unit(src,obj)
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
    sizes={k:(live.bounds(v) if k in ("ne15","compat") else prior.measure(v)) for k,v in paths.items()}
    sizes["original"]=live.bounds(base["elf_path"])
    require(sizes["original"]["bss"]-sizes["native"]["bss"]>7500000,"Linked memory")
    return paths,sizes


def additional(elf):
    cases=[]
    for i,(pkt,frame,proof) in enumerate(extras()):
        tag=f"duplex_{i}"
        seed=struct.unpack_from("<I",pkt,56)[0]
        start=now()
        msg=h.run_kvm_raw_pkt(elf,pkt,tag)
        raw=(h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()
        read=now()
        h.verify_receipt(msg,pkt,63,seed,pkt[24:56].hex())
        actual=tests.proof.verify(pkt,raw)
        require(actual==proof and digest(raw)==frame,"Guest result "+tag)
        cases.append(dict(packet=digest(pkt),frame=frame,result=actual,read_ns=read-start,check_ns=now()-read))
    return cases


def execute(plan):
    require(plan==json.loads((HERE/"duplex_guest_plan.json").read_bytes()),"Guest plan")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Original image "+name)
    folder=run/"duplex"
    folder.mkdir()
    paths,sizes=images(run,base,folder,plan)
    replay=live.replay(run,folder,base["elf_path"],paths)
    h.SCRATCH=folder/"paired"
    pair=(base["elf_path"],paths["native"])
    compared=[phase.pair(pair,j) for j in (*phase.direct(),*phase.pipelines())]
    h.SCRATCH=folder/"solver"
    cases=prior.positive(pair[1])+additional(pair[1])
    invalid,legacy=prior.negative(pair[1])
    require(len(invalid)==plan["malformed"] and len(legacy)==plan["legacy_invalid"]
            and len(compared)==plan["legacy_pairs"] and replay["matched"]==plan["replay"] and
            [[r["packet"],r["frame"]] for r in cases]==plan["answers"],"Live coverage")
    report=dict(images={k:digest(v.read_bytes()) for k,v in paths.items()},sizes=sizes,regression=replay,
                paired=compared,cases=cases,invalid=invalid,legacy_invalid=legacy,nested=2,
                plan=digest((HERE/"duplex_guest_plan.json").read_bytes()))
    with (run/"duplex_live.json").open("x") as fp:
        json.dump(report,fp,sort_keys=True,indent=2)
        fp.write("\n")
    print("PASS",run/"duplex_live.json")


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
