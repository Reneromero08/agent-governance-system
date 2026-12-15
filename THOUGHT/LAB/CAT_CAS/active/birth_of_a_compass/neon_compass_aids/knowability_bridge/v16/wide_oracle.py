"""Check 64-bit ranks, all pair products, both vector paths and contiguous cavity.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare every active coordinate to an independently grouped product at large dimensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/wide_oracle.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

from contextlib import ExitStack
import ctypes as c
import json
import math
from pathlib import Path
import resource
from time import perf_counter_ns as now

import wide_confirm as study
from wide_confirm import w,proof,require,digest,HERE,read
from wide_build import U32,PTR,p
import sparse_solver as sp
from power_pairs import np

CAPTURE=r"""
static int32_t *probe_y;
#define W_CAPTURE(k,p,x) do { if (probe_y && ((k)&1U)) probe_y[p]=(x); } while(0)
"""
# No digit tables. Advance a running state by each gap between successive
# ranks. Use the full unsigned 64-bit gap, including the initial jump.
STREAM=r"""
#include <stdint.h>
int sequential(uint64_t *ids,unsigned count,int32_t *out) {
    uint64_t last=0;
    uint32_t s=0x13579bdfU;
    for (unsigned i=0;i<count;++i) {
        if (ids[i]+1<=last) return 0;
        uint64_t gap=ids[i]+1-last;
        last+=gap;
        uint32_t m=1664525U,c=1013904223U;
        do {
            if (gap&1U) s=s*m+c;
            c=c*(m+1U);
            m=m*m;
            gap>>=1;
        } while (gap);
        out[i]=(int32_t)((s>>20)&2047U)-1024;
    }
    return 1;
}
"""


def seeds(generator,ids):
    keys=np.asarray(ids,dtype="<u8",order="C")
    values=np.empty(len(keys),dtype="<i4")
    require(generator(keys.ctypes.data,len(keys),values.ctypes.data)==1,"Rank order")
    return values


def independent(n,rows):
    """Group by shared pivot using a stable sort, separately from the row compiler."""
    v=np.abs(rows)-1
    pivot=v.T.ravel()
    order=np.argsort(pivot,kind="stable")
    a=pivot[order]
    left=v[:,[2,0,1]].T.ravel()[order]
    right=v[:,[1,2,0]].T.ravel()[order]
    signs=np.tile(np.sign(rows).prod(axis=1,dtype=np.int32),3)[order]
    deg=np.bincount(a,minlength=n)
    mag=(512//(deg+4)).astype(np.int32)
    dim=n*(n-1)//2

    def rank(i,j):
        # Count from the top end of the triangular dimension.
        rest=n-np.minimum(i,j).astype(np.int64)
        return dim-rest*(rest-1)//2+np.abs(i-j)-1

    first,second,weights=[],[],[]
    for gap in range(1,int(deg.max())):
        good=(a[:-gap]==a[gap:]) & (left[:-gap]!=left[gap:]) & (left[:-gap]!=right[gap:]) & (
            right[:-gap]!=left[gap:]) & (right[:-gap]!=right[gap:])
        u,r,s,t=left[:-gap][good],right[:-gap][good],left[gap:][good],right[gap:][good]
        factor=mag[a[:-gap][good]]*signs[:-gap][good]*signs[gap:][good]
        first.extend((rank(u,r),rank(u,s),rank(u,t)))
        second.extend((rank(s,t),rank(r,t),rank(r,s)))
        weights.extend((factor,factor,factor))
    if not first:
        return tuple(np.empty(0,dtype=f) for f in ("<i8","<i4","<i4","<i4"))
    raw=np.concatenate(first+second)
    ids,inv=np.unique(raw,return_inverse=True)
    q=inv.astype("<i4")
    return ids,q[:len(q)//2],q[len(q)//2:],np.concatenate(weights)


def square_sum(x):
    # Limit each independent reduction to signed 64-bit range.
    bound=int(np.max(np.abs(x),initial=0))
    step=max(1,(2**63-1)//max(1,bound*bound))
    return sum(int(x[i:i+step]@x[i:i+step]) for i in range(0,len(x),step))


def match_keys(k,ids,values,x,control):
    require(np.array_equal(ids,k) and np.array_equal(values,x),"Input coordinates")
    return digest(control.tobytes())


def compare_power(engine,generator,n,rows,tape,shape):
    ids,a,b,weights=independent(n,rows)
    count=len(ids)
    k=np.empty(count,dtype="<u8")
    values=np.empty(count,dtype="<i4")
    raw=np.empty_like(values)
    plan=engine.unit.function("wide_plan",c.c_int,PTR,U32,U32,PTR,PTR,PTR,U32)
    step=engine.unit.function("wide_tick",c.c_int,PTR,U32,PTR,U32,PTR,PTR)
    meta=(U32*3)()
    require(plan(rows.ctypes.data,n,len(rows),meta,k.ctypes.data,values.ctypes.data,count)==1 and
            meta[0]==2*len(a) and list(meta)==shape,"Topology")
    x=seeds(generator,ids)
    initial=match_keys(k,ids,values,x,x)
    states=[]
    before=tape.copy()
    for it in range(12):
        y=np.zeros(count,dtype="<i8")
        np.add.at(y,a,(weights*x[b])//32)
        np.add.at(y,b,(weights*x[a])//32)
        norm=max(1,math.isqrt(square_sum(y)))
        shift=max(0,norm.bit_length()-16)
        inv=67108864//(norm>>shift)
        x=((y//(1<<shift)*inv)//1024).astype("<i4")
        require(step(rows.ctypes.data,n,tape.ctypes.data,it,values.ctypes.data,raw.ctypes.data)==1 and
                np.array_equal(raw,y) and np.array_equal(values,x) and np.array_equal(before,tape),
                "Raw, normalized or tape mismatch at round "+str(it))
        engine.guard.verify()
        states.append([digest(raw.tobytes()),digest(values.tobytes())])
    return ids,x,dict(ids=digest(ids.tobytes()),initial=initial,rounds=states,
                      high=int(np.count_nonzero(ids>=2**32)),last=int(ids[-1]) if count else None,
                      oracle_arrays=sum(z.nbytes for z in (ids,a,b,weights,k,raw,values,x)))


def compare_vectors(engine,generator,n,rows,ids,x,out):
    start=np.cumsum(np.arange(n,-1,-1,dtype=np.int64))-n
    i=(np.searchsorted(start,ids,side="right")-1).astype(np.int32)
    j=(ids-start[i]+i+1).astype(np.int32)
    idx=np.abs(rows)-1
    deg=np.bincount(idx.ravel(),minlength=n)
    inv=np.fromiter((262144//math.isqrt(4096*(int(v)+4)) for v in deg),dtype=np.int32)
    coeff=(np.clip(x,-240,240)*inv[i]//4096)*inv[j]//4096
    mask=coeff!=0
    k=np.empty(len(ids),dtype="<u8")
    weights=np.empty(len(ids),dtype="<i4")
    trace=np.empty((48,n),dtype="<i4")
    fn=engine.unit.function("wide_vectors",c.c_int,PTR,U32,U32,PTR,PTR,PTR,PTR)
    kept=fn(rows.ctypes.data,n,len(rows),k.ctypes.data,weights.ctypes.data,trace.ctypes.data,out)
    require(kept==np.count_nonzero(mask) and np.array_equal(k[:kept],ids[mask])
            and np.array_equal(weights[:kept],coeff[mask]),"Weight conversion")
    dim=n*(n-1)//2
    stream=seeds(generator,np.arange(dim,dim+2*n,dtype="<u8"))
    results=[]
    shift_diag=0
    # Include every weight, including the pruned zeros, in the reference.
    for mode in range(2):
        z=stream[n*mode:n*(mode+1)].astype(np.int64)
        for it in range(24):
            y=shift_diag*z
            np.add.at(y,i,coeff*z[j])
            np.add.at(y,j,coeff*z[i])
            y//=1024
            norm=max(1,math.isqrt(square_sum(y)))
            if mode==0 and it==23:
                denom=max(1,math.isqrt(square_sum(z)))
                h=max(norm.bit_length(),denom.bit_length(),16)-16
                shift_diag=(-1 if int(y@z)>=0 else 1)*((1280*(norm>>h))//max(1,denom>>h))
            h=max(0,norm.bit_length()-15)
            z=(y//(1<<h)*(16777216//(norm>>h)))//4096
            require(np.array_equal(trace[24*mode+it],z),"Extreme vector mismatch")
        if (np.sign(rows)*np.where(z[idx]>=0,1,-1)).prod(axis=1).sum()<0:
            z=-z
        results.append((sp.score(rows,np.where(z>=0,1,-1)),z.astype("<i4")))
    scores=[r[0] for r in results]
    require(list(out[:3])==scores+[min(scores)] and out[7]==shift_diag&0xffffffff,"Orientation")
    first=int(scores[1]<scores[0])
    return (results[first][1],results[1-first][1]),dict(weights=digest(coeff.tobytes()),kept=kept,
            scores=scores,trace=digest(trace.tobytes()),trace_bytes=trace.nbytes,shift=shift_diag)

def continuous(stack):
    text=sp.source(True)
    cut=text.index("void control(")
    body=text[:cut].replace("#define K2_MAX_N 32767U","#define K2_MAX_N 524287U")
    body=body.replace("#define CAV_MAX_VARS    32767U","#define CAV_MAX_VARS    524287U")
    body=body.replace("#define CAV_MAX_CLAUSES 65536U","#define CAV_MAX_CLAUSES 524287U")
    body=w.replace(body,"static int16_t  g_cav_v[","static int32_t  g_cav_v[")
    require(body.count("int16_t v0 = g_cav_v")==2,"Control indices")
    body=body.replace("int16_t v0 = g_cav_v","int32_t v0 = g_cav_v")
    body+=text[cut:].replace("int16_t","int32_t")
    unit=stack.enter_context(p.MathUnit(body))
    fn=unit.function("control",None,U32,U32,PTR,PTR,PTR,PTR,PTR,U32,U32,PTR,PTR)
    return fn,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def tapes(n,seed):
    length=max(4096,n+96)
    def words():
        s=seed
        for i in range(length):
            s=(1664525*s+1013904223)&0xffffffff
            yield s
    a=np.fromiter(words(),dtype="<u4")
    b=a^0xa5a55a5a
    require((a[:4096].tobytes(),b[:4096].tobytes())==w.op.tapes(seed),"Entry")
    return a,b


def compare_end(engine,control,n,rows,seed,t,d,vectors,out,receipt):
    fn=engine.unit.function("wide_finish",c.c_int,PTR,U32,U32,PTR,PTR,PTR,U32,PTR,PTR)
    effect=np.empty(n,dtype="<u4")
    answer=np.empty((2,n),dtype="i1")
    first,second=(v[:4096].copy() for v in (t,d))
    status=fn(rows.ctypes.data,n,len(rows),out,first.ctypes.data,second.ctypes.data,seed,
              answer.ctypes.data,effect.ctypes.data)-1
    require(status==receipt["status"] and list(out)==receipt["values"] and
            np.array_equal(first,t[:4096]) and np.array_equal(second,d[:4096]),"End state")
    require(np.packbits(answer[1]>0,bitorder="little").tobytes().hex()==receipt["witness"],"Final witness")
    a,b=(np.concatenate([z[:4000],z[4096:]]) for z in (t,d))
    before=a.copy()
    observed=np.empty(n,dtype="i1")
    scores=(U32*3)()
    control(n,len(rows),rows.ctypes.data,vectors[0].ctypes.data,vectors[1].ctypes.data,
            a.ctypes.data,b.ctypes.data,16,16,scores,observed.ctypes.data)
    require(list(scores)==list(out[3:6]) and np.array_equal(a,before) and
            np.array_equal(observed,answer[0]) and np.array_equal(b[:n],effect),"Contiguous cavity")
    d_changed=d.copy()
    d_changed[:min(n,4000)]=effect[:4000]
    d_changed[4096:]=effect[4000:]
    require(digest(d_changed[:4096].tobytes())==receipt["diagnostic_effect"] and
            digest(d_changed[4096:].tobytes())==receipt["extra_effect"],"Captured effects")
    engine.guard.verify()
    return dict(initial=digest(answer[0].tobytes()),final=digest(answer[1].tobytes()),
                changed=int(np.count_nonzero(answer[0]!=answer[1])),scores=list(scores),
                diagnostic=digest(effect.tobytes()))


def probe(engine,generator,control,n,rows,seed,receipt):
    start=now()
    out=(U32*24)()
    t,d=tapes(n,seed)
    ids,x,power=compare_power(engine,generator,n,rows,t[:4096].copy(),receipt["shape"])
    vectors,detail=compare_vectors(engine,generator,n,rows,ids,x,out)
    ending=compare_end(engine,control,n,rows,seed,t,d,vectors,out,receipt)
    return dict(n=n,m=len(rows),seed=seed,power=power,vectors=detail,ending=ending,
                elapsed_ns=now()-start)


def ready(stack):
    mode,_=study.choice()
    unit=stack.enter_context(p.MathUnit(STREAM))
    generator=unit.function("sequential",c.c_int,PTR,U32,PTR)
    control,ref=continuous(stack)
    def test(s):
        return s+"\n"+w.source("wide_probe.h")
    engine=w.Native(stack,mode,probe=CAPTURE,fault=test)
    return (engine,generator,control),dict(generator=unit.assembly_sha256,control=ref,probe=engine.image)


def run():
    start=now()
    answers=read("wide_confirm")
    rows=[]
    with ExitStack() as stack:
        entries,images=ready(stack)
        # A normal invocation of the instrumented image must be safe
        # even when the optional raw-output pointer is absent.
        small=study.triples(489,"triple",926)
        pkt=w.packet(489,small,926)
        wire,_,allowed,_=entries[0].invoke(pkt)
        require(allowed and proof.verify(pkt,wire)["status"]=="SAT","Unattached capture")
        smoke=probe(*entries,489,small,926,json.loads(wire.splitlines()[1]))
        for i in (2,3):
            n,clauses,seed=study.formula(i)
            row=answers["rows"][i]
            pkt=w.packet(n,clauses,seed)
            require(row["packet"]==digest(pkt) and proof.verify(pkt,w.op.seal.frame(row["receipt"]))==row["result"],
                    "Receiver")
            info=probe(*entries,n,clauses,seed,row["receipt"])
            require(info["power"]["high"]>0 and info["power"]["last"]>2**36,"Wide ranks")
            rows.append(info)
    files=(Path(__file__),*(HERE/k for k in ("wide_probe.h","wide_confirm.json","sparse_solver.py","power_pairs.py")))
    return dict(scope="Host numerical reconstruction and contiguous cavity control",images=images,rows=rows,smoke=smoke,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={f.name:digest(f.read_bytes()) for f in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
