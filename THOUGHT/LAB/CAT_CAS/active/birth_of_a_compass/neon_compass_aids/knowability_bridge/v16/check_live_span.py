"""Replay the same guest checks for the OP63 cross-array representation.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check the span variant on original streams and 56 S631 answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_live_span.py --preflight
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64, QEMU/KVM for --live only
"""

import argparse
import json
import os
from pathlib import Path
import struct
from time import perf_counter_ns as now

import span_bench as panel
from span_bench import v,d,b,require,digest,HERE,read
import check_live_duplex as first
from check_live_duplex import prior,live,phase,h,gate,link,CONTROL,tests


def extras():
    for pkt,row in zip(panel.jobs(),read("span_bench")["rows"],strict=True):
        require(digest(pkt)==row["packet"],"Span packet")
        yield pkt,row["frame"],row["proof"]


def preflight():
    earlier=first.preflight()
    require(__debug__ and earlier==read("duplex_guest_plan"),"Guest control")
    layout=v.compiler()
    record=read("check_span24")
    timing=read("span_bench")
    for doc in (record,timing):
        for name,sha in doc["sources"].items():
            phase.frontier.pin(name,sha)
    require(record["layout"]==layout and layout["legacy"]==earlier["legacy"] and
            record["shared"]["image"]==timing["images"]["span"],"Drift")
    answers=earlier["answers"]+[[digest(pkt),frame] for pkt,frame,_ in extras()]
    require(len(answers)==len({p[0] for p in answers})==56 and
            answers==[[r["packet"],r["frame"]] for r in record["shared"]["rows"]],"Host targets")
    files=(Path(__file__),HERE/"check_span24.json",HERE/"duplex_guest_plan.json",HERE/"span_bench.json")
    return dict(registry=layout["registry"]["source"],legacy=layout["legacy"],answers=answers,
                sources={j.name:digest(j.read_bytes()) for j in files},
                **{k:earlier[k] for k in ("replay","legacy_pairs","malformed","legacy_invalid","nested")})


def images(run,base,folder,plan):
    reg=folder/"v11_core_registry.o"
    other=folder/"v11_legacy_ops.o"
    for name,src,obj in (("registry",v.core(),reg),("legacy",d.legacy(),other)):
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
        tag=f"span_{i}"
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
    require(plan==json.loads((HERE/"span_guest_plan.json").read_bytes()),"Guest plan")
    run,base,_=gate.r.run_suite()
    for name,sha in CONTROL["images"].items():
        require(digest((run/name).read_bytes())==sha,"Original image "+name)
    folder=run/"span"
    folder.mkdir()
    paths,sizes=images(run,base,folder,plan)
    replay=live.replay(run,folder,base["elf_path"],paths)
    h.SCRATCH=folder/"paired"
    pair=(base["elf_path"],paths["native"])
    compared=[phase.pair(pair,j) for j in (*phase.direct(),*phase.pipelines())]
    h.SCRATCH=folder/"solver"
    cases=prior.positive(pair[1])+first.additional(pair[1])+additional(pair[1])
    invalid,legacy=prior.negative(pair[1])
    require(len(invalid)==plan["malformed"] and len(legacy)==plan["legacy_invalid"]
            and len(compared)==plan["legacy_pairs"] and replay["matched"]==plan["replay"] and
            [[r["packet"],r["frame"]] for r in cases]==plan["answers"],"Live coverage")
    report=dict(images={k:digest(v.read_bytes()) for k,v in paths.items()},sizes=sizes,regression=replay,
                paired=compared,cases=cases,invalid=invalid,legacy_invalid=legacy,nested=2,
                plan=digest((HERE/"span_guest_plan.json").read_bytes()))
    with (run/"span_live.json").open("x") as fp:
        json.dump(report,fp,sort_keys=True,indent=2)
        fp.write("\n")
    print("PASS",run/"span_live.json")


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
