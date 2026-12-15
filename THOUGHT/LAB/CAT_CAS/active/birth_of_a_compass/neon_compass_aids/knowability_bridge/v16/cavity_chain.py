"""Carry one million solver answers forward on a continuous occupied tape.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare every small solver call with revision 2 and inspect all borrowed words before each handoff
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_chain.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import hashlib
import json
import resource
import struct
from time import perf_counter_ns as now

import cavity_guard as cg
import cavity_leaf as leaf
import cavity_oracle as oracle
from cavity_build import HERE,require,digest,read,z,MathUnit,U32,PTR,DENSE
from cavity_search import chosen

TOTAL=1_000_000
SEED=0x871c89d1
OBS=r"""
static const uint32_t *base_words;
static unsigned live_steps,closed,invalid;
#define CV_OBSERVE(t,b,s,n,m,w,p) do { \
    unsigned any=0; \
    for (unsigned a=0;a<n;++a) { \
        if (p[a]!=base_words[a]+(uint32_t)w->sum[a]) invalid=1; \
        any|=(p[a]!=base_words[a]); \
    } \
    live_steps+=any; \
} while (0)
#define CV_CLOSED(t,b,n,p) do { \
    for (unsigned a=0;a<n;++a) if (p[a]!=base_words[a]) invalid=1; \
    ++closed; \
} while (0)
"""
CHAIN=r"""
static CVWork check_work;
static inline CVWork *cv_work(void) { return &check_work; }
static inline uint32_t advance(uint32_t a) { return a*1664525U+1013904223U; }

uint32_t run_chain(volatile uint32_t *tape,volatile uint32_t *ref,
                   const uint32_t *initial,uint32_t *out,uint32_t first,
                   uint32_t count,uint32_t state,uint32_t fault) {
    old_ntemps=g_cav_ntemps=1;
    for (uint32_t k=0;k<count;++k) {
        uint32_t step=first+k;
        uint32_t value=advance(state^step),off=value%3992U;
        for (unsigned j=0;j<9;++j) {
            value=advance(value);
            g_cav_soft[j]=(int16_t)(value>>16);
        }
        for (unsigned j=0;j<18;++j) {
            int sign=1;
            for (unsigned i=0;i<3;++i) {
                value=advance(value);
                int s=j<8?((j>>i)&1U?1:-1):(value>>31?1:-1);
                g_cav_v[j][i]=(int16_t)(j<8?i:(value>>8)%9U);
                g_cav_s[j][i]=(int8_t)s;
                sign*=s;
            }
            g_cav_bc[j]=(int8_t)sign;
        }
        uint32_t a,b,f,aa,bb,ff;
        base_words=initial+off;
        live_steps=closed=invalid=cv_error=0;
        old_run(ref+off,9,18,3,9,0,0,&aa,&bb,&ff);
        cav_run_on_dirty_tape(tape+off,9,18,3,9,0,0,&a,&b,&f);
        if (fault==1 && k+1U==count) tape[off]^=1U;
        if (fault==2 && k+1U==count) g_cav_best[8]*=-1;
        uint32_t spins=0;
        for (unsigned i=0;i<9;++i) {
            if (old_best[i]!=g_cav_best[i]) invalid=1;
            spins|=(uint32_t)(g_cav_best[i]>0)<<i;
        }
        if (!f || a!=aa || b!=bb || f!=ff || cv_error || closed!=2U) invalid=1;
        for (unsigned i=0;i<4096;++i) {
            if (tape[i]!=initial[i] || ref[i]!=initial[i]) invalid=1;
        }
        if (invalid) {
            for (unsigned i=0;i<4096;++i) { tape[i]=initial[i]; ref[i]=initial[i]; }
            return k;
        }
        uint32_t row=spins|(a<<9)|(b<<14)|(f<<19);
        state=advance(value^row^state);
        out[4U*k]=off;
        out[4U*k+1U]=row;
        out[4U*k+2U]=live_steps;
        out[4U*k+3U]=state;
    }
    return count;
}
"""


def source():
    raw=cg.cb.math_source()
    for name,new in (("g_cav_best","old_best"),("g_cav_ntemps","old_ntemps"),
                     ("cav_count_unsat","old_count"),("cav_run_on_dirty_tape","old_run")):
        raw=raw.replace(name,new)
    selected=cg.source(DENSE,chosen(),True)
    require(digest(selected.encode())==read("check_cavity")["images"][DENSE]["source"],"Solver")
    start=selected.index("#define CV_OCCUPIED 1")
    end=selected.index("#undef CV_READ",start)+len("#undef CV_READ")
    return "#include <stdint.h>\n"+raw+OBS+selected[start:end]+"\n"+CHAIN


def independent(step,state,initial):
    def advance(x):
        return (x*1664525+1013904223)&oracle.MASK
    v=advance(state^step)
    off=v%3992
    soft=[]
    for _ in range(9):
        v=advance(v)
        soft.append(((v>>16)+32768)%65536-32768)
    rows=[]
    for j in range(18):
        clause=[]
        for i in range(3):
            v=advance(v)
            pos=i+1 if j<8 else 1+(v>>8)%9
            positive=((j>>i)&1) if j<8 else v>>31
            clause.append(pos if positive else -pos)
        rows.append(clause)
    rotated=initial[4*off:]+initial[:4*off]
    trace=[]
    ans,back=oracle.solve((soft,rows),rotated,3,9,1,trace=trace)
    require(back==rotated,"Independent closure")
    bits=sum((x>0)<<j for j,x in enumerate(ans[3:]))
    result=bits+(ans[0]<<9)+(ans[1]<<14)+(ans[2]<<19)
    live=pos=0
    for _ in range(2):
        while trace[pos+2]!=-1:
            live+=any(trace[pos+3+54+6*i+2] for i in range(9))
            pos+=3+54+54
        pos+=3+9
    require(pos==len(trace),"Trace framing")
    return off,result,live,advance(v^result^state)


def run():
    start=now()
    initial=leaf.initial(SEED)
    guard=b"\xc7"*32
    raw=guard+initial+guard
    with ExitStack() as stack:
        u=stack.enter_context(MathUnit(source()))
        run_chain=u.function("run_chain",U32,PTR,PTR,PTR,PTR,U32,U32,U32,U32)
        build=now()-start
        t,r,baseline=((U32*4112).from_buffer_copy(raw) for _ in range(3))
        ptrs=tuple(c.byref(v,32) for v in (t,r,baseline))
        block=4096
        result=(U32*(4*block))()
        live=changes=0
        state=SEED
        previous=None
        offsets=set()
        trace=hashlib.sha256()
        elapsed=reject_ns=0
        samples=0
        for first in range(0,TOTAL,block):
            n=min(block,TOTAL-first)
            tick=now()
            accepted=run_chain(*ptrs,result,first,n,state,0)
            elapsed+=now()-tick
            require(accepted==n and bytes(t)==bytes(r)==bytes(baseline)==raw,"Broken chain")
            buf=bytes(result)[:n*16]
            trace.update(buf)
            for j,row in enumerate(struct.iter_unpack("<4I",buf)):
                step=first+j
                if step<16 or step%8191==0 or step+1==TOTAL:
                    require(independent(step,state,initial)==row,"Python sample")
                    samples+=1
                last_state=state
                off,msg,occupied,state=row
                offsets.add(off)
                live+=occupied
                if previous is not None:
                    changes+=int(previous!=msg)
                previous=msg
        # The two refusals are after the full uninterrupted chain. Retry
        # the final transition with the same predecessor and compare it.
        for fault in (1,2):
            c.memset(result,0xa9,c.sizeof(result))
            tick=now()
            accepted=run_chain(*ptrs,result,TOTAL-1,1,last_state,fault)
            reject_ns+=now()-tick
            require(accepted==0 and bytes(result)[:16]==b"\xa9"*16 and
                    bytes(t)==bytes(r)==bytes(baseline)==raw,"Fault publication")
            require(run_chain(*ptrs,result,TOTAL-1,1,last_state,0)==1 and
                    tuple(result[:4])==row and bytes(t)==bytes(r)==bytes(baseline)==raw,"Final retry")
        require(live>0 and len(offsets)==3992 and changes>TOTAL//2,"Degenerate chain")
        return dict(calls=TOTAL,seed=SEED,stages=2*TOTAL,sweeps=12*TOTAL,live=live,changes=changes,
                    matched_samples=samples,offsets=len(offsets),state=state,trace=trace.hexdigest(),tape=digest(initial),
                    image=dict(source=u.source_sha256,assembly=u.assembly_sha256),build_ns=build,
                    native_pair_ns=elapsed,negative_block_ns=reject_ns,elapsed_ns=now()-start,
                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sources={k:digest((HERE/k).read_bytes()) for k in
                             ("cavity_chain.py","cavity_oracle.py","cavity_leaf.py","check_cavity.json")})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
