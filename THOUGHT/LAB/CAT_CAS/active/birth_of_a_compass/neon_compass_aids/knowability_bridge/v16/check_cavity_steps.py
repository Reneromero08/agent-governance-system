"""Compare every stage with exact integer recalculation and the prior C leaf.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: catch message, tie, intermediate tape and independent inverse faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity_steps.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
import struct

import cavity_oracle as oracle
import cavity_leaf as leaf
from cavity_build import MODES,HERE,require,digest,read

NAMES=tuple((k,occ) for k in MODES for occ in (True,False))
SEED=0x754a0000


def fixtures():
    yield ([0],[(1,1,1)]),0,0,4
    yield ([-32768,32767,0,1],[]),7,9,6
    yield ([-32768,32767,0],oracle.CUBE),1,0,1
    yield ([0,0,0],oracle.CUBE),0,9,4
    yield ([1,-1,32767],[(1,2,3)]),16,16,4
    yield ([-1234],[(1,1,1),(-1,-1,-1)]*8),7,9,6
    yield ([0,0,0],[(1,2,3)]),1,13,4
    for i,(n,m,bethe,bp,t) in enumerate(((3,13,1,1,1),(5,15,6,6,2),(9,29,7,8,6),
            (15,69,11,13,4),(49,191,9,16,2),(7,48,8,0,5),(8,36,0,8,1),
            (11,26,7,17,4),(17,28,12,19,4),(19,77,0,1,4),(3,8,6,4,0))):
        yield oracle.draw(SEED+i,n,m,i not in (7,8),i%3!=0),bethe,bp,t
    yield ([-32768],[(1,1,1)]*4095+[(-1,-1,-1)]),3,2,1
    yield oracle.draw(SEED+55,600,4096,True,False),2,3,1


def audit_trace(values):
    return struct.pack("<%dI"%len(values),*(v&oracle.MASK for v in values))


def exercise(stack):
    engines={(k,occ):leaf.Leaf(stack,k,occ,True) for k,occ in NAMES}
    ref=leaf.Leaf(stack,"r2")
    rows=[]
    for i,(problem,bethe,bp,temps) in enumerate(fixtures()):
        tape=leaf.initial(SEED+i+77)
        for corrupt,skip in ((False,False),(True,False),(False,True),(True,True)):
            args=(problem,tape,bethe,bp,temps,corrupt,skip)
            traces={}
            for occupied in (True,False):
                trace=[]
                answer=oracle.solve(*args,trace=trace,occupied=occupied)
                traces[occupied]=audit_trace(trace)
            job=leaf.Job(*args,trace=True)
            require(job.run(ref)[0]==answer,"Historical oracle "+str((i,corrupt,skip)))
            for key,engine in engines.items():
                reply,trace,_=job.run(engine)
                require(trace==traces[key[1]] and reply==answer,"Changed step "+str((i,key,corrupt,skip)))
            n,m=map(len,problem)
            rows.append(dict(shape=[n,m,bethe,bp,temps,corrupt,skip],seed=SEED+i+77,
                             problem=digest(oracle.pack(problem,bethe,bp)),answer=leaf.signature(answer),
                             counts=answer[0][:3],restored=answer[1]==tape,
                             observed_words=len(traces[True])//4,
                             traces=[digest(traces[occ]) for occ in (True,False)]))
    return rows,{"r2":ref.info,**{k+str(int(o)):engines[k,o].info for k,o in NAMES}}


def faults(stack):
    res={}
    for kind in ("omit","paired"):
        broken=leaf.Leaf(stack,"positive",True,True,kind)
        for seed in range(SEED+800,SEED+864):
            args=(oracle.draw(seed,9,39),leaf.initial(seed),7,9,1)
            trace=[]
            normal=oracle.solve(*args,trace=trace)
            observed,snapshot,_=leaf.Job(*args,trace=True).run(broken)
            changed=observed[0]!=normal[0]
            sealed=observed[1]==normal[1]
            if snapshot!=audit_trace(trace) and (sealed and changed if kind=="paired" else not sealed):
                res[kind]=dict(seed=seed,restored=sealed,changed=changed,
                        model=leaf.signature(normal),mutant=leaf.signature(observed),
                        counts=[normal[0][:3],observed[0][:3]],image=broken.info,
                        traces=[digest(audit_trace(trace)),digest(snapshot)])
                break
    require(len(res)==2,"Ineffective control")
    return res


def run():
    with ExitStack() as stack:
        rows,images=exercise(stack)
        failed=faults(stack)
    files=("cavity_build.py","cavity_engine.h","cavity_leaf.py","cavity_oracle.py","check_cavity_steps.py")
    return dict(rows=rows,images=images,faults=failed,words=sum(r["observed_words"] for r in rows),
                sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
