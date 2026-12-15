"""Falsify the direct-input F611 specialization and measure its cost.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare 32-bit storage and 64-bit computation with identical checks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed model with immutable external inputs
CARRIER: catalytic_tape
GEOMETRY: two full occupied arrays plus a pair of read-only views
TAPE-NATIVE LOOP: execute both paths and verify their closures and ordered result bytes
REPRO: repository Python -B -W error v16/check_direct.py
HARDWARE DEPENDENCY: x86-64 Linux, GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
from statistics import median
import time

import check_fixed as checks
import check_oracle
import direct_build as direct
import fixed_oracle
from fixed_search import compile_native,Queue,wire
from native_math import HERE,U8,U32,PTR,MathUnit,digest
import native_op57 as op
from reversible import require


def compile_view(stack,fault=None):
    unit=stack.enter_context(MathUnit(direct.source(fault,native=True)))
    fn=unit.function("host_queue",c.c_int,PTR,PTR,PTR,U32,c.c_char_p,PTR,U32,PTR)
    return fn,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def unaligned(fn,pkt,ok=True):
    # Keep input ownership and verify a guard on each side in addition
    # to the complete tape, diagnostic array and original input checks.
    job=Queue(pkt)
    framed=b"\xf2"+pkt+b"\xa7"
    data=(U8*len(framed)).from_buffer_copy(framed)
    require((c.addressof(data)+1)%4==1,"Unaligned control")
    job.args=(*job.args[:2],c.byref(data,1),*job.args[3:])
    out=job.invoke(fn,ok)[0]
    require(bytes(data)==framed,"Modified input or guard")
    return out


def controls(stack,functions):
    good=[checks.patterned(i,0xabc100+i) for i in range(16)]
    good.extend([check_oracle.raw_overflow(),checks.pivoted(0,17),wire.fixture(0xffffffff,18)])
    bad={}
    for name,raw,ok in op.focused():
        packet=wire.pack([raw[64:]]*2,151,name)
        if ok:
            good.append(packet)
        else:
            bad[name]=packet
    samples={}
    for pkt in good:
        a,b=(unaligned(fn,pkt) for fn in functions.values())
        require(a==b,"Changed positive wire")
        require(wire.verify(pkt,a)==fixed_oracle.verify(pkt,b),"Verification drift")
        samples[digest(pkt)]=digest(a)
    main=checks.pivoted(0x619bc,6)
    for name,pkt,_ in checks.malformed(main):
        bad[name]=pkt
    invalid={}
    for name,pkt in bad.items():
        a,b=(unaligned(fn,pkt,False) for fn in functions.values())
        require(a==b and b.endswith(b"FAIL"),"Changed refusal")
        invalid[name]=checks.expect_refusal(fixed_oracle.verify,pkt,b)
    for key,idx in (("t",0),("t",4095),("d",57),("d",4000)):
        q=Queue(main)
        getattr(q,key)[idx]^=1
        q.primary,q.diagnostic=bytes(q.t),bytes(q.d)
        require(q.invoke(functions["view"],False)[0]==b"C611FAIL","Wrong admission")
        invalid[key+str(idx)]="unknown preimage refused"
    correct=unaligned(functions["copy"],main)
    faults={}
    for defect in ("dirty","diagnostic","duplicate","missing","feedback"):
        fn,receipt=compile_view(stack,defect)
        altered=unaligned(fn,main,defect=="feedback")
        if defect=="feedback":
            require(altered[:-32]==correct[:-32] and altered!=correct,"Uncaptured change")
        else:
            require(len(altered)==57 and altered[-4:]==b"FAIL","Internal failure boundary")
        reason=checks.expect_refusal(fixed_oracle.verify,main,altered)
        one=wire.fixture(10,1)
        fixed_oracle.verify(one,unaligned(fn,one))
        faults[defect]=dict(**receipt,refused=reason)
    return dict(positive=samples,negative=invalid,faults=faults)


def compare(functions,pkt,order,block):
    costs={}
    for tag in order:
        begin=time.perf_counter_ns()
        q=Queue(pkt)
        response,kernel=q.invoke(functions[tag],True)
        before=time.perf_counter_ns()
        report=fixed_oracle.verify(pkt,response,block)
        end=time.perf_counter_ns()
        costs[tag]=dict(kernel_ns=kernel,verify_ns=end-before,total_ns=end-begin,frame=digest(response))
        del q
    require(costs["copy"]["frame"]==costs["view"]["frame"],"Copy mismatch")
    return dict(packet=digest(pkt),order=order,costs=costs,**report)


def main():
    old=json.loads((HERE/"fixed_preflight.json").read_bytes())
    compiler=direct.preflight()
    specs=json.loads((HERE/"fixed_search.json").read_bytes())
    block=json.loads((HERE/"check_oracle.json").read_bytes())["block"]
    baseline=old["object_bytes"]+old["frames"]["f61_leaf"]+old["frames"]["f61_queue"]
    trial=compiler["object_bytes"]+compiler["frames"]["f61_leaf"]+compiler["frames"]["run_op_factored_neural_patch"]
    with ExitStack() as group:
        copied,check=compile_native(group,"both")
        require(all(specs["images"]["both"][k]==v for k,v in check.items()),"Baseline")
        view,image=compile_view(group)
        f={"copy":copied,"view":view}
        validation=controls(group,f)
        held=[]
        for size in (16,257):
            for i in range(8):
                seed=0x6120a00+size*256+i
                if i in (0,3):
                    pkt=checks.patterned(seed%16,seed,size)
                elif i in (2,5):
                    pkt=checks.pivoted(seed,size)
                else:
                    pkt=wire.fixture(seed,size,sparse=i in (1,4))
                held.append(compare(f,pkt,list(f)[::(-1 if i%2 else 1)],block))
        stats={}
        for metric in ("kernel_ns","total_ns"):
            ratios=[r["costs"]["copy"][metric]/r["costs"]["view"][metric] for r in held]
            stats[metric]=dict(median=median(ratios),minimum=min(ratios),maximum=max(ratios),
                               wins=sum(x>1 for x in ratios),pairs=len(ratios))
        scale=compare(f,wire.fixture(specs["scale"]["seed"],wire.MAX_JOBS),["view","copy"],block)
        require(scale["packet"]==specs["scale"]["packet"] and
                scale["costs"]["view"]["frame"]==specs["scale"]["wire"],"Scale drift")
    sources={p.name:digest(p.read_bytes()) for p in (Path(__file__),HERE/"direct_build.py",HERE/"fixed_preflight.json")}
    report=dict(scope="32-bit compiler estimates, x86-64 kernel and host clocks, no guest",
                compiler=compiler,native=image,main_frames_and_static_bytes=dict(copy=baseline,view=trial),
                validation=validation,held=held,statistics=stats,scale=scale,sources=sources)
    print(json.dumps(report,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
