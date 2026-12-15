"""Audit field state under tape substitutions, traces and a narrow-code failure.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: distinguish indexed preimage recovery from clean arithmetic state in all generated schedules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_transfer_steps.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import hashlib
import json
import struct

import check_cavity_steps as prior
import transfer_leaf as leaf
from transfer_build import METHODS,HERE,require,digest,read,z

SEED=0x45fd1000
MASK=0xffffffff


def narrow():
    rows=prior.oracle.CUBE+[(-v,a,b) for v in (1,2,3) for a in (4,-4) for b in (5,-5)]*4
    return ([0]*5,rows),0,24,1


def inputs():
    yield from prior.fixtures()
    yield narrow()


def audit(stack):
    engines={k:leaf.Leaf(stack,k,"trace") for k in (leaf.OFFSET,*METHODS)}
    r2=leaf.Leaf(stack,leaf.R2)
    rows=[]
    for i,(problem,bethe,bp,temps) in enumerate(inputs()):
        raw=leaf.old.initial(SEED+i)
        n,m=map(len,problem)
        for corrupt,skip in ((False,False),(False,True),(True,False),(True,True)):
            args=(problem,raw,bethe,bp,temps,corrupt,skip)
            trace=[]
            ans=prior.oracle.solve(*args,trace=trace)
            oracle=prior.audit_trace(trace)
            job=leaf.old.Job(*args,trace=True)
            require(job.run(r2)[0]==ans,"Revision 2")
            for name,e in engines.items():
                reply,history,_=job.run(e)
                require(reply==ans and history==oracle,"Changed motion "+str((i,name,corrupt,skip)))
            rows.append(dict(input=digest(prior.oracle.pack(problem,bethe,bp)),seed=SEED+i,
                             params=[n,m,bethe,bp,temps,corrupt,skip],words=len(trace),
                             trace=digest(oracle),answer=leaf.old.signature(ans)))
    return rows,{k:e.info for k,e in engines.items()}


def substitutions():
    raw=leaf.old.initial(SEED+80)
    yield raw
    for bit in range(160):
        data=bytearray(raw)
        data[bit//8]^=1<<(bit%8)
        yield bytes(data)
    yield bytes(16384)
    yield b"\xff"*16384
    yield hashlib.shake_256(b"transfer_new_prefix").digest(16384)
    # Changes only the unborrowed tail. The first seven sentinel words
    # are identical across leaf.initial seeds.
    yield leaf.old.initial(SEED+81)


def exposure(stack):
    problem=prior.oracle.draw(SEED,5,21)
    records={}
    count=0
    for method in (leaf.OFFSET,*METHODS):
        e=leaf.Leaf(stack,method,"state")
        first=reference=None
        seen=set()
        inspected=0
        for i,tape in enumerate(substitutions()):
            (out,final),states=leaf.snapshot(e,problem,tape,3,4)
            if not i:
                first=states
                reference=out
            require(final==tape and out==reference,"Answer depends on the tape")
            inspected+=len(states)
            seen.add(digest(states))
            if method==leaf.OFFSET:
                # Original CVWork begins with 3*4096 signed halfwords, then
                # 600 fields, then the sums. Recover every word exactly.
                for step in range(7):
                    off=step*(e.size+4)+24576
                    f=struct.unpack_from("<5I",states,off)
                    s=struct.unpack_from("<5I",states,off+2400)
                    target=struct.pack("<5I",*((-x-y)&MASK for x,y in zip(f,s,strict=True)))
                    require(target==tape[:20],"Old preimage control")
                    count+=5
            else:
                require(first==states,"Clean arena leaked the starting word "+method)
        require(states==first and len(seen)==(164 if method==leaf.OFFSET else 1),"Control did not discriminate")
        records[method]=dict(images=e.info,first=digest(first),distinct=len(seen),bytes_checked=inspected,size=e.size)
    return dict(methods=records,recovered=count,initials=[digest(v) for v in substitutions()])


def widths():
    q=prior.oracle.nonlinearity
    # Maximum scale over all six temperatures and any step count. The
    # rounded products cannot increase the magnitude past the scale.
    x,y=q(1,22282+7864),q(2,22938+9502)
    require(x==6508 and y==9470 and x<8192 and y<16384,"Packing bound")
    problem,a,b,t=narrow()
    trace=[]
    prior.oracle.solve(problem,leaf.old.initial(45),a,b,t,trace=trace)
    stride=3+3*len(problem[1])+6*len(problem[0])
    peak,s,j=max((abs(trace[i*stride+3+j]),i,j) for i in range(b) for j in range(3*len(problem[1])))
    require(8191<peak<=y,"Need an actual 13-bit counterexample")
    return dict(bethe=x,bp=y,peak=peak,step=s,slot=j,wrong=peak&8191,
                input=digest(prior.oracle.pack(problem,a,b)))


def run():
    with ExitStack() as stack:
        rows,images=audit(stack)
        comparison=exposure(stack)
    pins=("transfer.h","transfer_build.py","transfer_leaf.py","check_transfer_steps.py",
          "check_cavity_steps.py","cavity_oracle.py","cavity_leaf.py","cavity_frontier.json")
    return dict(images=images,rows=rows,exposure=comparison,widths=widths(),
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
