"""Select on eight profiles and measure original-size OP56 on fresh matched pairs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: exceed tenfold native callback speed at the two original benchmark sizes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite SAT and parity workloads, no general solver complexity claim
CARRIER: catalytic_tape
GEOMETRY: two 4096-word arrays and up to 1980 occupied parity words
TAPE-NATIVE LOOP: time the complete OP56 callback, compare every word and check the original-clause proof
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/flip_search.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median,geometric_mean
import subprocess
import time
import tracemalloc

import flip_build as build
import flip_cases as cases
from native_math import MathUnit,HERE,U32,PTR,FLAGS,LIBRARY,digest
import native_op57 as op
from reversible import require

clock=time.perf_counter_ns
TRAIN=("parity","planted","wide","walk","limit","plain","small","repeated")
MAIN=("parity","planted")*6
OTHER=("small","wide","plain","limit","walk","repeated")*2


def compile_host(stack,k,observer=False,fault=None):
    unit=stack.enter_context(MathUnit(build.source(k,observer,fault)))
    reader=unit.function("metrics",None,PTR) if observer else None
    return op.function(unit),reader,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def observe(pair,pkt,ok=True):
    fn,read=pair
    out,_=op.Call(pkt).invoke(fn,ok)
    buf=(U32*10)()
    read(buf)
    return out,bytes(buf)[:32].hex(),buf[8],buf[9]


def observed(functions,pkt,expected):
    a=observe(functions["r2"],pkt)
    b=observe(functions["choice"],pkt)
    require(a[:3]==b[:3] and digest(a[0])==expected,"Changed solver walk")
    return dict(trace=b[1],steps=b[2],index=("unused","indexed","rescan")[b[3]])


def rate(row,control,method,metric):
    return median(a/b for a,b in zip(row["cost"][control][metric],row["cost"][method][metric],strict=True))


def score(tuning,methods):
    return {k:geometric_mean(rate(r,"r2",k,"kernel") for r in tuning) for k in methods}


def select(scores,layouts):
    # Keep the smallest eligible static layout within five percent of the
    # highest geometric-mean speed. Prefer speed if the builds tie on space.
    threshold=0.95*max(scores.values())
    return min((k for k,s in scores.items() if s>=threshold),
               key=lambda k:(layouts[k]["static_bytes"],-scores[k],k))


def summarize(rows,method):
    solved=[r for r in rows if r["answer"]["status"] in ("SAT","UNSAT")]
    stats=dict(pairs=len(rows),solved=len(solved))
    for metric in ("kernel","total"):
        def measurement(set_):
            xs=[rate(row,"r2",method,metric) for row in set_]
            return dict(median=median(xs),minimum=min(xs),maximum=max(xs),wins=sum(x>1 for x in xs),
                        tenfold=sum(x>=10 for x in xs),pairs=len(xs))
        stats[metric]=measurement(rows)
        if solved:
            stats[metric+"_solved"]=measurement(solved)
    if solved:
        stats["verified_per_second"]={k:len(solved)*1e9/sum(median(r["cost"][k]["total"]) for r in solved)
                                      for k in ("r2",method)}
    return stats


def run(functions,orders,kind,seed,observers=None):
    start=clock()
    payload=cases.fixture(seed,kind)
    pkt=op.packet(56,payload,seed^0x7a5619,kind+str(seed))
    generation=clock()-start
    costs={k:dict(kernel=[],total=[],prepare=[],verify=[]) for k in orders[0]}
    truth=None
    for order in orders:
        for k in order:
            begin=clock()
            call=op.Call(pkt)
            ready=clock()
            raw,elapsed=call.invoke(functions[k],True)
            invoked=clock()
            verdict=cases.verify(pkt,raw)
            end=clock()
            if truth is None:
                truth=raw
            require(truth==raw,"Changed result "+kind)
            c=costs[k]
            c["prepare"].append(ready-begin)
            c["kernel"].append(elapsed)
            c["verify"].append(end-invoked)
            c["total"].append(end-begin)
            del call
    trial=dict(packet=digest(pkt),reply=digest(truth),input_bytes=len(pkt),output_bytes=len(truth),profile=kind,
               seed=seed,answer=verdict,generate=generation,order=orders,cost=costs)
    if observers:
        trial.update(observed(observers,pkt,trial["reply"]))
    return trial


def held(functions,observers,method,kinds,start,repeats):
    rows=[]
    for i,kind in enumerate(kinds):
        pair=("r2",method)
        # Each shape starts on both sides across the collection.
        if (i^(i//(len(set(kinds)))))&1:
            pair=pair[::-1]
        orders=[pair if r%2==0 else pair[::-1] for r in range(repeats)]
        rows.append(run(functions,orders,kind,start+i,observers))
    return rows


def memory(fn):
    row={}
    for tag,pkt,ok,_ in cases.published():
        if not ok or tag.endswith("_B"):
            continue
        tracemalloc.start()
        try:
            q=op.Call(pkt)
            out,_=q.invoke(fn,True)
            cases.verify(pkt,out)
            row[tag]=tracemalloc.get_traced_memory()[1]
            del q
        finally:
            tracemalloc.stop()
    return row


def main():
    require(__debug__,"Do not run under -O")
    with ExitStack() as group:
        labels=("r2",*build.METHODS)
        functions,images,layouts={},{},{}
        start=clock()
        for k in labels:
            functions[k],_,images[k]=compile_host(group,k)
            layouts[k]=build.preflight(k)
        build_ns=clock()-start
        original={}
        for tag,pkt,ok,sha in cases.published():
            for k in labels:
                out,_=op.Call(pkt).invoke(functions[k],ok)
                require(digest(out)==sha,"Guest mismatch "+tag)
                if ok:
                    cases.verify(pkt,out)
            original[tag]=sha
        tuning=[]
        for i,kind in enumerate(TRAIN):
            j=i%len(labels)
            order=labels[j:]+labels[:j]
            tuning.append(run(functions,[order,order[::-1]],kind,0x560a3000+i))
        scores=score(tuning,labels[1:])
        method=select(scores,layouts)
        choice=(method,images[method]["source"])
        audit={}
        for name,k in (("r2","r2"),("choice",method)):
            runner,read,image=compile_host(group,k,True)
            audit[name]=runner,read
            images[k]["instrumented"]=image
        # Inputs below are disjoint from the tuning and boot controls.
        matched=held(functions,audit,method,MAIN,0x56bec000,4)
        stress=held(functions,audit,method,OTHER,0x56ed3000,2)
        require(choice==(method,images[method]["source"]),"Selection changed")
        memory_use=memory(functions[method])
    pinned=(Path(__file__),HERE/"flip_build.py",HERE/"flip_cases.py",HERE/"flip_index.h",
            HERE/"regression_manifest.json",HERE/"native_math.py",HERE/"native_op57.py",
            HERE/"seal.py",HERE/"seal_build.py",build.D/build.NAME,build.op.AUDIT/"hardening_receipt.json",
            build.op.AUDIT/"guarded_regression_receipt.json")
    record=dict(scope="Native x86-64 callbacks and independent CNF proof checks, no new QEMU boots",
                compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
                flags=FLAGS,library=LIBRARY,build_ns=build_ns,images=images,layouts=layouts,
                published=original,tuning=tuning,scores=scores,choice=method,matched=matched,
                stress=stress,summary=summarize(matched,method),extra=summarize(stress,method),
                peak_traced_bytes=memory_use,sources={p.name:digest(p.read_bytes()) for p in pinned})
    print(json.dumps(record,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
