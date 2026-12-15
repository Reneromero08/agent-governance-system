"""Compile isolated numerical leaves, with optional audit-only stage observers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: exercise occupied and clean schedules under identical arithmetic and work limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity_steps.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import hashlib
import struct
from time import perf_counter_ns as now

import cavity_build as b
from cavity_build import U32,PTR,MathUnit,require,digest

OBSERVE=r"""
#define CV_OBSERVE(t,b,s,n,m,w,p) do { \
    PUT(t); PUT(b); PUT(s); \
    for (unsigned a=0;a<3U*m;++a) PUT(w->u[a]); \
    for (unsigned a=0;a<n;++a) { \
        PUT(w->field[a]); PUT(w->hard[a]); PUT(w->sum[a]); \
        PUT(w->prior[a]); PUT(w->reinf[a]); PUT(p[a]); \
    } \
} while (0)
#define CV_CLOSED(t,b,n,p) do { \
    PUT(t); PUT(b); PUT(-1); \
    for (unsigned a=0;a<n;++a) PUT(p[a]); \
} while (0)
"""
ADAPTER=r"""
uint32_t run(volatile uint32_t *tape,const int16_t *soft,const int16_t *row,
             uint32_t n,uint32_t m,uint32_t bethe,uint32_t bp,uint32_t temps,
             uint32_t corrupt,uint32_t skip,int32_t *out,uint32_t *buf,uint32_t limit) {
    if (n>600U || m>4096U || temps>6U) return 0xffffffffU;
    obs=buf; cap=limit; pos=0;
    for (uint32_t i=0;i<n;++i) g_cav_soft[i]=soft[i];
    for (uint32_t j=0;j<m;++j) {
        int sign=1;
        for (unsigned a=0;a<3U;++a) {
            int32_t x=row[3U*j+a];
            if (!x || x< -(int32_t)n || x>(int32_t)n) return 0xffffffffU;
            g_cav_v[j][a]=(int16_t)((x<0?-x:x)-1);
            g_cav_s[j][a]=x<0?-1:1;
            sign*=g_cav_s[j][a];
        }
        g_cav_bc[j]=(int8_t)sign;
    }
    g_cav_ntemps=temps;
    uint32_t i,u,v;
    cav_run_on_dirty_tape(tape,n,m,bethe,bp,corrupt,skip,&i,&u,&v);
    out[0]=(int32_t)i; out[1]=(int32_t)u; out[2]=(int32_t)v;
    for (uint32_t j=0;j<n;++j) out[3+j]=g_cav_best[j];
    return pos;
}
"""
AUDIT=r"""
uint32_t exhaustive(void) {
    for (int32_t x=-32767;x<=32767;++x) {
        if (q_atanh(x)!=cv_atanh(x)) return 1;
        if (q_tanh(x)!=cv_tanh(x)) return 2;
        if (x>=0 && q_nhalf_ln(x)!=cv_log(x)) return 3;
    }
    if (cv_tanh(420000000)!=32767 || cv_tanh(-420000000)!=-32767) return 4;
    return 0;
}
"""


def unit(mode,occupied=True,trace=False,fault=""):
    s="""#include <stdint.h>
static uint32_t *obs,cap,pos;
#define PUT(x) do { if (pos<cap) obs[pos]=(uint32_t)(x); ++pos; } while (0)
"""
    if mode=="r2":
        require(not trace and not fault,"Frozen reference")
        return s+b.math_source()+ADAPTER
    body=b.engine(mode,occupied)
    if fault:
        require(occupied and trace,"Audit only")
        if fault=="omit":
            body=b.replace(body,"tape[g_cav_v[j][a]]-=","if (j || a) tape[g_cav_v[j][a]]-=")
        elif fault=="paired":
            body=b.replace(body,"CV_ADD(v[0],p-a);","if (j) CV_ADD(v[0],p-a);")
            body=b.replace(body,"tape[g_cav_v[j][a]]-=","if (j || a) tape[g_cav_v[j][a]]-=")
        else:
            raise ValueError(fault)
    return (s+(OBSERVE if trace else "")+b.math_source().split(b.BEFORE)[0]+body+
            "static CVWork work;\nstatic inline CVWork *cv_work(void) { return &work; }\n"+ADAPTER+AUDIT)


class Leaf:
    def __init__(self,stack,mode,occupied=True,trace=False,fault=""):
        u=stack.enter_context(MathUnit(unit(mode,occupied,trace,fault)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.fn=u.function("run",U32,PTR,PTR,PTR,*([U32]*7),PTR,PTR,U32)
        if mode!="r2":
            require(u.function("exhaustive",U32)()==0,"Nonlinear mismatch")


def initial(seed):
    first=(0,1,0xffffffff,0x7fffffff,0x80000000,0x40000000,0xc0000000)
    return struct.pack("<7I",*first)+hashlib.shake_256(struct.pack("<I",seed)).digest(16384-28)


class Job:
    def __init__(self,problem,raw,bethe,bp,temps,corrupt=False,skip=False,trace=False):
        soft,rows=problem
        n,m=len(soft),len(rows)
        require(n<=600 and m<=4096 and len(raw)==16384 and 0<=temps<=6 and
                0<=bethe<=256 and 0<=bp<=256,"Test envelope")
        self.raw=raw
        self.pad=b"\x91"*32
        self.t=(U32*4112)()
        self.a=(c.c_int16*n)(*soft)
        self.b=(c.c_int16*(3*m))(*(v for row in rows for v in row))
        self.out=(c.c_int32*(n+3))()
        cap=temps*((bethe+bp)*(3+3*m+6*n)+2*(3+n)) if trace else 0
        self.buf=(U32*cap)()
        self.args=(c.byref(self.t,32),self.a,self.b,n,m,bethe,bp,temps,corrupt,skip,self.out,self.buf,cap)
        self.inputs=(bytes(self.a),bytes(self.b))

    def run(self,leaf):
        c.memmove(self.t,self.pad+self.raw+self.pad,16448)
        start=now()
        size=leaf.fn(*self.args)
        elapsed=now()-start
        raw=bytes(self.t)
        require(size<=len(self.buf) and raw[:32]==raw[-32:]==self.pad and
                self.inputs==(bytes(self.a),bytes(self.b)),"Bounds")
        return (tuple(self.out),raw[32:-32]),bytes(self.buf)[:4*size],elapsed


def signature(answer):
    vec,tape=answer
    return [digest(struct.pack("<%di"%len(vec),*vec)),digest(tape)]
