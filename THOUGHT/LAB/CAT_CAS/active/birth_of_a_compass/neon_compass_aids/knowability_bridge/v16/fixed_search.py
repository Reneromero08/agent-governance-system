"""Select a fixed-model kernel using disjoint tuning and confirmation packets.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: improve the complete OP57 callback and measure the independent verification cost
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two occupied 4096-word arrays, one model and up to 16384 independent jobs
TAPE-NATIVE LOOP: begin from the same preimage, process, serialize, restore and verify all jobs
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/fixed_search.py
HARDWARE DEPENDENCY: x86-64 Linux and libLLVM 21.1 for native trials
"""

import ctypes as c
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import time

import fixed_build as build
import fixed_wire as wire
import native_op57 as op
from native_math import MathUnit, U32, U8, PTR, HERE, digest, FLAGS, LIBRARY
from reversible import require


class Queue(op.Call):
    def __init__(self,pkt):
        super().__init__(pkt)
        self.out=(U8*(36+49*wire.MAX_JOBS))()
        self.args=(self.t,self.d,self.data,len(pkt),self.bind,self.out,len(self.out),c.byref(self.count))


def compile_native(group,method,fault=None):
    code=build.source(method,fault,True)
    unit=group.enter_context(MathUnit(code))
    call=unit.function("host_queue",c.c_int,PTR,PTR,PTR,U32,c.c_char_p,PTR,U32,PTR)
    state=unit.function("state_bytes",U32)()
    return call,dict(source=unit.source_sha256,assembly=unit.assembly_sha256,state_bytes=state)


def trial(functions,order,seed,number,sparse):
    start=time.perf_counter_ns()
    pkt=wire.fixture(seed,number,sparse=sparse)
    made=time.perf_counter_ns()
    job=Queue(pkt)
    ready=time.perf_counter_ns()
    kernel,ffi,answers={},{},{}
    for method in order:
        before=time.perf_counter_ns()
        out,elapsed=job.invoke(functions[method],True)
        ffi[method]=time.perf_counter_ns()-before
        kernel[method]=elapsed
        answers[method]=out
    require(all(a==answers["control"] for k,a in answers.items() if k!="r2"),
            "Guarded serial disagreement")
    # No time from the joint revision 2 comparison is credited to the candidate.
    # Measure a separate standalone host verification in every pair.
    t=time.perf_counter_ns()
    counts=wire.verify(pkt,answers["control"],revision2=answers["r2"])
    common=time.perf_counter_ns()-t
    selected=order[-1] if order[-1] not in ("r2","control") else "control"
    t=time.perf_counter_ns()
    independent=wire.verify(pkt,answers[selected])
    verify=time.perf_counter_ns()-t
    require(independent==counts,"Reconstruction drift")
    return dict(seed=seed,jobs=number,sparse=sparse,input_bytes=len(pkt),packet=digest(pkt),
                output_bytes=len(answers["control"]),wire=digest(answers["control"]),
                revision2_wire=digest(answers["r2"]),masks=counts["masks"],transcript=counts["transcript"],
                order=list(order),kernel_ns=kernel,call_with_copy_and_compare_ns=ffi,
                generate_ns=made-start,prepare_ns=ready-made,combined_oracle_ns=common,verify_ns=verify)


def ratios(rows,ref,name):
    values=[row["kernel_ns"][ref]/row["kernel_ns"][name] for row in rows]
    return dict(median=statistics.median(values),wins=sum(v>1 for v in values),
                minimum=min(values),maximum=max(values))


def summary(rows,method):
    return {ref:ratios(rows,ref,method) for ref in ("r2","control")}


def score(rows,candidates):
    return {k:ratios(rows,"control",k)["median"] for k in candidates}


def main():
    labels=tuple(build.METHODS)
    compile_start=time.perf_counter_ns()
    with ExitStack() as stack:
        calls,images={},{}
        for key in labels:
            calls[key],images[key]=compile_native(stack,key)
            images[key]["guest_input_sha256"]=build.syntax(key)
        compile_ns=time.perf_counter_ns()-compile_start
        tuning=[trial(calls,labels[i:]+labels[:i],0x61170000+i,32,bool(i%2)) for i in range(len(labels))]
        scores=score(tuning,labels[1:])
        winner=max(scores,key=scores.get)
        require(winner!="control","No candidate beat the control")
        # Freeze the method before generating any confirmation input.
        selected=(winner,images[winner]["source"])
        orders=list(itertools.permutations(("control","r2",winner)))
        held=[]
        for size in (16,128):
            for i,order in enumerate(orders):
                held.append(trial(calls,order,0x61500000+size*256+i,size,bool(i%2)))
        stats=summary(held,winner)
        passed=all(row["median"]>=1.1 and row["wins"]>=10 for row in stats.values())
        scale=trial(calls,("r2",winner,"control"),0x611b611b,wire.MAX_JOBS,False)
        require((winner,images[winner]["source"])==selected,"Choice drift")
        record=dict(scope="Matched native x86-64 callbacks inside the same F611 test wrapper. No QEMU.",
                    compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
                    flags=FLAGS,library=LIBRARY,images=images,build_and_syntax_ns=compile_ns,
                    tuning=tuning,selection_scores=scores,selected=winner,held=held,statistics=stats,
                    native_selection_passed=passed,scale=scale,
                    sources={p.name:digest(p.read_bytes()) for p in
                             (Path(__file__),HERE/"native_math.py",HERE/"native_op57.py",
                              HERE/"fixed_model.h",HERE/"fixed_queue.c",HERE/"fixed_build.py",
                              HERE/"fixed_wire.py",HERE/"seal.py",HERE/"seal_guest.c",
                              HERE/"seal_stream.h",HERE/"seal_build.py",HERE/"native_op57.json")})
    print(json.dumps(record,separators=(",",":"),sort_keys=True))


if __name__=="__main__":
    main()
