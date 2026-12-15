"""Select the smallest directory within 5% of the fastest median under 1 KiB.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reduce the cost of sparse addressing on occupied tape
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two immutable availability bitmaps, fixed address domain
CARRIER: catalytic_tape
GEOMETRY: up to 4000 dirty words and two density-specific rank strides
TAPE-NATIVE LOOP: verify addresses, restore each pair and compare the ordered physical and application traces
REPRO: repository Python -B -W error v16/adaptive_routes.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
from statistics import median

from native_math import HERE,PTR,MathUnit,U32,digest
import occupied_build as base
import occupied_search as search
from reversible import require
from seal_build import replace

CAPACITIES=(8,32,64,125,250)
SHAPES=("two","sparse","gap","asymmetric","disjoint","fragments","islands","crowded","full")


def inject(text,hints):
    require(hints in CAPACITIES,"Capacity")
    old=(HERE/"occupied.h").read_text()
    ones=old[old.index("static uint32_t r62_ones"):old.index("static int r62_build")]
    shared=old[old.index("static int r62_allowed"):old.rindex("#endif")]
    return replace(text,'#include "occupied.h"',f"#define R62_HINTS {hints}U\n"+
                   ones+(HERE/"rank_hint.h").read_text()+"\n"+shared)


def guest(hints):
    return inject(base.guest("sample"),hints)


def compile_host(group,hints,observer=False,fault=None):
    body=inject(base.source("sample",observer,fault),hints)
    unit=group.enter_context(MathUnit(body))
    fn=base.chain.function(unit)
    select=unit.function("enumerate_ranks",c.c_int,c.c_char_p,PTR)
    size=unit.function("policy_bytes",U32)()
    require(size==8+4*hints<=1024,"Index layout")
    return fn,select,dict(index_bytes=size,source=unit.source_sha256,assembly=unit.assembly_sha256)


def edge_checks(select,hints):
    counts=set()
    size=hints
    while size<=4000:
        counts.update(x for x in (size-1,size,size+1) if 2<=x<=4000)
        size*=2
    tests=0
    for n in sorted(counts):
        # The central gap can cover almost the entire address range.
        for where in (1,n//2,n-1):
            expected=[*range(where),*range(4000-(n-where),4000)]
            mask=search.bitset(expected)
            x=(U32*4001)()
            require(select(mask,x)==n and list(x[:n])==expected and not any(x[n:]),"Stride boundary")
            tests+=1
    return tests


def scores(rows,methods):
    return {k:median(r["times_ns"]["sample"]/r["times_ns"][k] for r in rows) for k in methods}


def select(scores,sizes):
    options=[m for m in scores if sizes[m]<=1024]
    top=max(scores[m] for m in options)
    return min((m for m in options if scores[m]>=top*0.95),key=sizes.get)


def comparison(rows,chosen,ref):
    ratios=[r["times_ns"][ref]/r["times_ns"][chosen] for r in rows]
    return dict(median=median(ratios),wins=sum(q>1 for q in ratios),pairs=len(rows),
                minimum=min(ratios),maximum=max(ratios))


def series(functions,methods,seed,steps):
    held=[]
    for i in range(18):
        shape=SHAPES[i%9]
        j=i%len(methods)
        order=methods[j:]+methods[:j]
        if i>=9:
            order=order[::-1]
        held.append(search.benchmark(functions,seed+i,3+7*i,steps,shape,order))
    return held


def main():
    old=json.loads((HERE/"occupied_search.json").read_bytes())
    images,functions,controls={},{},{}
    with ExitStack() as group:
        for m in base.METHODS:
            functions[m],_,images[m]=base.compile_host(group,m)
            require(images[m]==old["images"][m],"Original host changed")
        for cap in CAPACITIES:
            name="rank"+str(cap)
            functions[name],check,images[name]=compile_host(group,cap)
            obs=search.check_select(check)
            require(obs==old["checks"]["scan"],"Rank coverage")
            controls[name]=dict(**obs,boundary_maps=edge_checks(check,cap))
        sizes={k:v["index_bytes"] for k,v in images.items()}
        tuning=series(functions,tuple(images),0x620f00,8192)
        gains=scores(tuning,images)
        choice=select(gains,sizes)
        methods=tuple(dict.fromkeys(("sample","scan","table","prefix",choice)))
        held=series(functions,methods,0x622100,32768)
        metrics={m:comparison(held,choice,m) for m in methods if m!=choice}
        longrun=search.benchmark(functions,0x62197744,128,1_000_000,"asymmetric",methods)
        faults={}
        for mode in ("forbidden","alias","outside","swap"):
            if choice.startswith("rank"):
                injection,_,record=compile_host(group,int(choice[4:]),fault=mode)
            else:
                injection,_,record=base.compile_host(group,choice,fault=mode)
            p=search.make(9234,7,311,"two")
            answer,_=search.reference(p)
            search.trial(injection,p,base.chain.arbitrary(mode),answer if mode=="swap" else None,
                         wrong_route=mode=="swap")
            faults[mode]=record
        if choice.startswith("rank"):
            fn,_,obs=compile_host(group,int(choice[4:]),observer=True)
        else:
            fn,_,obs=base.compile_host(group,choice,observer=True)
        packet=search.make(longrun["seed"],longrun["length"],longrun["steps"],longrun["shape"])
        expected,report=search.reference(packet)
        require(all(longrun[k]==v for k,v in report.items()),"Wrong observer input")
        obs.update(ns=search.trial(fn,packet,base.chain.arbitrary(digest(packet)),expected))
        # Every malformed input must still fail on the selected implementation.
        invalid=search.confirm(group,{choice:functions[choice]})["invalid_per_build"]
        sources={p.name:digest(p.read_bytes()) for p in
                 (Path(__file__),HERE/"rank_hint.h",HERE/"occupied_search.json")}
        print(json.dumps(dict(scope="Native x86-64 arithmetic, adaptive directory, no guest",
                              images=images,selection=choice,sizes=sizes,controls=controls,
                              faults=faults,invalid=invalid,tuning=tuning,gains=gains,held=held,
                              summary=metrics,continuous=longrun,observer=obs,sources=sources),
                         sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
