"""Round-by-round controls for the compact solver and the wide-row fallback.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_compact.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
from time import perf_counter_ns as now

import compact_build as d
import compact_checked as checked
from compact_build import b,p,digest,require,HERE,U32,PTR
from power_pairs import np

STREAM=(0,0,1,1,2)
PROBE=(HERE/"compact_probe.h").read_text()


def wide():
    # Index 1 has 200 partners and 4000 crossed neighbors. The first
    # window sees more terms than can fit in the local inverse program.
    rows=[]
    for i in range(200):
        a=2+2*i
        rows.append((1,-a,a+1))
        for k in range(10):
            u=402+20*i+2*k
            rows.append((a,u,-u-1))
    return np.asarray(rows,dtype="<i2")


def formulas():
    yield "spill",8,np.asarray([(1,2,3),(1,4,5)],dtype="<i2")
    yield "empty",3,np.zeros((0,3),dtype="<i2")
    yield "degree",20,p.fixture(20,255,0x991,"overlap")
    yield "multiple",13,np.asarray([(1,-2,3),(3,1,-2),(-1,-4,5),(-1,4,5),(5,3,8)],dtype="<i2")
    yield "dense",520,p.fixture(520,3200,0x9912,"random")
    yield "wide",4401,wide()
    yield "fallback",16641,p.fixture(16641,33282,0x9913,"regular")
    yield "two_banks",32767,p.fixture(32767,32767,0x9914,"random")


class Probe:
    def __init__(self,stack,config,build=checked.Native):
        self.job=build(stack,config,probe=PROBE)
        f=self.job.unit.function
        self.plan=f("probe_plan",c.c_int,PTR,U32,PTR)
        self.dump=f("probe_dump",c.c_int,U32,U32,PTR,U32)
        self.step=f("probe_step",c.c_int,U32,PTR,U32)
        self.extreme=f("probe_extreme",c.c_int,U32,U32,PTR,PTR,PTR)
        self.fail=f("probe_fail",c.c_int,U32)
        require(f("probe_spills",c.c_int)()==1,"Spill limits")
        self.job.guard.verify()


def expand(n,keys,kept):
    # Fill omitted cells with zeros at the independently enumerated
    # coordinates. The reference computes each weight again and checks all.
    out=np.zeros((len(keys),3),dtype="<i4")
    out[:,0]=keys
    start=np.cumsum(np.arange(n,-1,-1,dtype=np.int64))-n
    i=np.searchsorted(start,keys,side="right")-1
    out[:,2]=(i<<16)+(keys-start[i]+i+1)
    pos=np.searchsorted(keys,kept[:,0])
    require(np.all(pos<len(keys)) and np.all(pos[1:]>pos[:-1])
            and np.all(kept[:,1]!=0) and np.array_equal(kept[:,(0,2)],out[pos][:,(0,2)]),"Kept columns")
    out[pos,1]=kept[:,1]
    return out


def formula(test,stream,label,n,rows):
    begin=now()
    body=b.packet(n,rows,0x9911)[64:]
    meta=(U32*4)()
    require(test.plan(body,len(body),meta)==1,"Plan")
    counters=test.job.stats()
    used,count,bound,width=meta
    oracle=p.Oracle(stream,n,rows)
    require(count==len(oracle.keys)==counters[0] and used==2*len(oracle.p) and
            used<=bound<=1500000 and count<=2*bound//3+3*len(rows),"Support")
    mat=p.Guard(12*count)
    matrix=np.ctypeslib.as_array((c.c_int32*(3*count)).from_address(mat.addr)).reshape(count,3)
    tape=p.Guard(16384)
    salt=hashlib.shake_256(body).digest(16384)
    c.memmove(tape.addr,salt,len(salt))
    rounds=[]
    for k in range(13):
        if k:
            require(test.step(n,tape.addr,k-1)==1,"Premature failure")
            oracle.step()
        spills=test.dump(n,count,mat.addr,k==0)
        require(spills==int(np.count_nonzero(np.abs(oracle.x)>32767)) and 0<=spills<=32,"Escape table")
        rounds.append([oracle.check(matrix),spills])
        require(c.string_at(tape.addr,len(salt))==salt,"Tape bytes")
        for buf in (mat,tape,test.job.guard):
            buf.verify()
    trace=p.Guard(192*n)
    view=np.ctypeslib.as_array((c.c_int32*(n*48)).from_address(trace.addr)).reshape(48,n)
    out=(U32*8)()
    retained=test.extreme(n,len(rows),mat.addr,trace.addr,out)
    require(0<=retained<=count,"Edge count")
    weights=expand(n,oracle.keys,matrix[:retained])
    results,diag=b.solver.sp.extremes(n,rows,oracle,stream,weights,view)
    scores=[r[0] for r in results]
    require(list(out[:3])==scores+[min(scores)] and out[7]==diag&0xffffffff,"Oriented scores")
    for buf in (trace,mat,test.job.guard):
        buf.verify()
    return dict(label=label,n=n,m=len(rows),body=digest(body),tape=digest(salt),meta=list(meta),
                counters=counters,states=rounds,weights=digest(weights.tobytes()),kept=retained,
                trace=trace.sha(),scores=scores,oracle_bytes=oracle.allocated(),elapsed_ns=now()-begin)


def attacks(test,stream,protected):
    rows=p.fixture(95,259,0x9817,"random")
    pkt=b.packet(95,rows,0x9817)[64:]
    tape=p.Guard(16384)
    before=tape.sha()
    oracle=p.Oracle(stream,95,rows)
    oracle.step()
    n=len(oracle.x)
    data=np.empty((n,3),dtype="<i4")
    records=[]
    for i in range(4):
        require(test.plan(pkt,len(pkt),(U32*4)())==1 and test.fail(i),"Fault insertion")
        ok=test.step(95,tape.addr,0)
        require(tape.sha()==before and ok==int(i==3 and not protected),"Closure or wrong refusal")
        if ok:
            require(test.dump(95,n,data.ctypes.data,0)>=0 and
                    not np.array_equal(oracle.y,data[:,2]),"Expected paired error")
        records.append("independent arithmetic" if ok else "kernel")
        tape.verify()
        test.job.guard.verify()
    return records


def run():
    with ExitStack() as stack:
        stream,image=p.build(stack,"stream")
        full=Probe(stack,d.DEFAULT)
        short=Probe(stack,STREAM)
        old=Probe(stack,d.DEFAULT,d.Native)
        results=[]
        for label,n,rows in formulas():
            row=formula(full,stream,label,n,rows)
            if label in ("spill","multiple","dense","wide"):
                check=formula(short,stream,label,n,rows)
                for k in ("meta","states","weights","trace","scores","tape"):
                    require(check[k]==row[k],"Stream changed "+k)
                require(check["counters"][1:]==[0]*4,"Forced scan")
                row["uncached_ns"]=check["elapsed_ns"]
            results.append(row)
        require(any(r[1] for r in results[0]["states"]) and results[5]["meta"][3]==4200
                and results[6]["counters"][2]<16641 and results[7]["counters"][4]>0,"Boundary coverage")
        return dict(images=dict(reference=image,full=full.job.image,stream=short.job.image),
                    rows=results,faults=attacks(full,stream,True),prior_faults=attacks(old,stream,False),
                    prior_image=old.job.image)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
