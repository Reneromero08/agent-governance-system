"""Measure complete host-side verification and matched callback cost.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: charge verification to both guarded and revision 2 trials
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two 4096-word arrays per trial plus bounded temporary verification matrices
TAPE-NATIVE LOOP: compute, undo, compare complete arrays, independently recompute and bind each result
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_oracle.py
HARDWARE DEPENDENCY: x86-64 Linux, GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import resource
import statistics
import struct
import time
import tracemalloc

from check_fixed import changed,check_frame,expect_refusal,malformed,patterned,pivoted
import fixed_oracle as fast
import fixed_wire as wire
from fixed_search import HERE, Queue, compile_native, digest
import native_op57 as op
from reversible import require
import seal

clock=time.perf_counter_ns


def raw_overflow():
    jobs=[]
    for i,data in enumerate(wire.jobs(wire.fixture(0x611ace,7))):
        # Zero dense matrix. The selected recurrence goes to zero, while
        # the second unguarded factored projection exceeds int32.
        model=bytes(4096)+struct.pack("<384h",*([32767]*384))
        x=struct.pack("<32h",*([32767 if i%2==0 else 0]*32))
        jobs.append(data[:16]+model+x+data[4944:5952]+seal.digest(model[:2048]))
    cases=[seal.probes(job)["first_step_flip"]["feedback"]["valid"] for job in jobs]
    require(cases==[False,True,False,True,False,True,False],"Raw overflow control")
    return wire.pack(jobs,0x611ace,"mixed-range")


def domains(functions,inject):
    counts={}
    packets=[patterned(i,0xabca80+i,9) for i in range(16)]
    packets+=[pivoted(17,33),raw_overflow()]
    packets+=[wire.pack([pkt[64:]],152,label) for label,pkt,ok in op.focused() if ok]
    for pkt in packets:
        answers={k:Queue(pkt).invoke(functions[k],True)[0] for k in ("r2","both")}
        old,new=answers["r2"],answers["both"]
        truth=wire.verify(pkt,new,revision2=old)
        for b in (1,4,13,256):
            require(fast.verify(pkt,new,b)==truth,"Guarded reconstruction")
            require(fast.verify_revision2(pkt,old,b)["count"]==truth["count"],"Legacy reconstruction")
        counts[digest(pkt)]=truth["count"]
    pkt=pivoted(1337,17)
    good=Queue(pkt).invoke(functions["both"],True)[0]
    historical=Queue(pkt).invoke(functions["r2"],True)[0]
    defects=check_frame(pkt,good,fast.verify)
    for name,bad,_ in malformed(pkt):
        defects["input_"+name]=expect_refusal(fast.verify,bad,good,4)
    for b in (0,257,1.5,True):
        defects["size_"+str(b)]=expect_refusal(fast.verify,pkt,good,b)
    defects["mutable"]=expect_refusal(fast.verify,bytearray(pkt),good)
    defects["r2_as_guarded"]=expect_refusal(fast.verify,pkt,historical)
    defects["guarded_as_r2"]=expect_refusal(fast.verify_revision2,pkt,good)
    hidden=Queue(pkt).invoke(inject,True)[0]
    require(hidden[:-32]==good[:-32] and hidden[-32:]!=good[-32:],"Hidden field control")
    defects["feedback"]=expect_refusal(fast.verify,pkt,hidden)
    # Construct two singular systems for which the supplied witness still
    # satisfies every equation. Neither rank path may accept them.
    for name,p in (("lower",wire.fixture(14,8)),("pivots",pivoted(17,8))):
        resp=Queue(p).invoke(functions["both"],True)[0]
        at=64+wire.HEAD+wire.STRIDE*7+924
        p=changed(changed(p,at,bytes(16)),at+128,bytes(2))
        reason=expect_refusal(fast.verify,p,resp)
        require("Singular" in reason,"Need a rank failure")
        defects[name]=reason
    return dict(packets=counts,refusals=defects)


def measure(fn,pkt,answer,block=None):
    start=clock()
    report=fn(pkt,answer) if block is None else fn(pkt,answer,block)
    return report,clock()-start


def tune(fn):
    sizes=(8,32,64,128,256)
    rows=[]
    for i in range(len(sizes)):
        pkt=wire.fixture(0x5716000+i,257,sparse=i%2==1)
        answer=Queue(pkt).invoke(fn,True)[0]
        truth,base=measure(wire.verify,pkt,answer)
        record={}
        for b in sizes[i:]+sizes[:i]:
            result,dt=measure(fast.verify,pkt,answer,b)
            require(result==truth,"Tuning disagreement")
            record[b]=dt
        rows.append(dict(packet=digest(pkt),reference_ns=base,order=list(record),blocks_ns=record))
    medians={b:statistics.median(row["blocks_ns"][b] for row in rows) for b in sizes}
    return rows,medians,min(sizes,key=medians.get)


def trial(functions,order,block,seed,n,shape,scalar_first=False):
    start=clock()
    if shape=="pivots":
        pkt=pivoted(seed,n)
    elif shape=="mixed":
        pkt=patterned(seed%16,seed,n)
    else:
        pkt=wire.fixture(seed,n,sparse=shape=="sparse")
    prep=clock()-start
    measurements={}
    answers={}
    reports={}
    for method in order:
        begin=clock()
        q=Queue(pkt)
        ready=clock()
        response,kernel=q.invoke(functions[method],True)
        called=clock()
        oracle=fast.verify_revision2 if method=="r2" else fast.verify
        result,checked=measure(oracle,pkt,response,block)
        total=clock()-begin
        measurements[method]=dict(prepare_ns=ready-begin,kernel_ns=kernel,
                                  callback_with_checks_ns=called-ready,verify_ns=checked,total_ns=total)
        reports[method]=result
        answers[method]=response
        del q
    require(answers["control"]==answers["both"] and reports["control"]==reports["both"],"Wire mismatch")
    validators=[("scalar",wire.verify,None),("blocked",fast.verify,block)]
    proofs={}
    for key,fn,b in (validators if scalar_first else reversed(validators)):
        res,elapsed=measure(fn,pkt,answers["both"],b)
        require(reports["both"]==res,"Disagreement")
        proofs[key]=elapsed
    return dict(seed=seed,shape=shape,n=n,order=order,generate_ns=prep,packet=digest(pkt),
                output=digest(answers["both"]),r2=digest(answers["r2"]),masks=res["masks"],
                costs=measurements,scalar_first=scalar_first,comparison_ns=proofs)


def stats(rows):
    def summary(samples):
        return dict(median=statistics.median(samples),wins=sum(x>1 for x in samples),
                    pairs=len(samples),minimum=min(samples),maximum=max(samples))
    answer={"host_only":summary([r["comparison_ns"]["scalar"]/r["comparison_ns"]["blocked"] for r in rows])}
    for name in ("r2","control"):
        for metric in ("kernel_ns","total_ns"):
            answer[name+"_"+metric]=summary([r["costs"][name][metric]/r["costs"]["both"][metric] for r in rows])
    return answer


def memory(fn,block):
    pkt=wire.fixture(101,2*block+1)
    resp=Queue(pkt).invoke(fn,True)[0]
    peak={}
    for b in (None,1,8,32,64,128,256):
        tracemalloc.start()
        try:
            if b is None:
                wire.verify(pkt,resp)
            else:
                fast.verify(pkt,resp,b)
            peak[str(b or "scalar")]=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return dict(rows=2*block+1,peak_traced_bytes=peak)


def main():
    with ExitStack() as group:
        receipt=json.loads((HERE/"fixed_search.json").read_bytes())
        f={}
        for method in ("r2","control","both"):
            f[method],image=compile_native(group,method)
            require(all(receipt["images"][method][k]==v for k,v in image.items()),"Build drift")
        fault,_=compile_native(group,"both","feedback")
        controls=domains(f,fault)
        tuning,medians,b=tune(f["both"])
        held=[]
        for n in (16,257):
            for i,order in enumerate(itertools.permutations(f)):
                held.append(trial(f,order,b,0x611D00+n*16+i,n,
                                  ("dense","mixed","sparse","pivots","mixed","dense")[i],bool(i%2)))
        scale=trial(f,("both","r2","control"),b,receipt["scale"]["seed"],wire.MAX_JOBS,"dense",True)
        require(scale["packet"]==receipt["scale"]["packet"] and scale["output"]==receipt["scale"]["wire"]
                and scale["r2"]==receipt["scale"]["revision2_wire"],"Scale drift")
        memory_use=memory(f["both"],b)
        data=dict(scope="Matched native callback, complete independent host verification. No VM.",
                  tuning=tuning,median_ns=medians,block=b,controls=controls,held=held,statistics=stats(held),
                  scale=scale,memory=memory_use,peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  numpy=fast.np.__version__,sources={p.name:digest(p.read_bytes()) for p in
                  (Path(__file__),HERE/"check_fixed.json",HERE/"fixed_oracle.py")})
        print(json.dumps(data,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
