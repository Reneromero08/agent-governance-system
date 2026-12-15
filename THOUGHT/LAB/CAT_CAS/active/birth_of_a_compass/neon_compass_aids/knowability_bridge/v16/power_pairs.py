"""Compact the structural support of OP11's first stage and verify every round.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: keep the original dense initial values at the expanded pair dimension
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a fixed-point power iteration, before witness search
CARRIER: catalytic_tape
GEOMETRY: 4000 occupied working words in 4096 with one retained word per active row
TAPE-NATIVE LOOP: sum each row on tape, read the difference, reverse its terms and check the preimage
REPRO: repository Python -B -W error v16/check_power.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import ctypes as c
import math

import numpy as np

from native_math import MathUnit,HERE,digest,PTR,U32,U8
import phase_search as dense
from phase_build import ritz,require,section


def source(fault=0):
    require(fault in range(5),"Unknown mutation")
    body=ritz.original()
    sqrt=section(body,"static uint32_t k2_isqrt64(","static void k2_matvec_int(")
    return ("#include <stdint.h>\n"+sqrt+f"#define POWER_TEST {fault}\n"+
            (HERE/"power_pairs.h").read_text())


def original():
    body=ritz.original()
    sqrt=section(body,"static uint32_t k2_isqrt64(","static void k2_matvec_int(")
    stage=section(body,"    /* Stage A: Pure-integer Matrix-Free 3-Partition Kikuchi",
                  "    /* Stage B: Build Huber-clamped")
    require(stage.count("k2_matvec_int(")==1,"Dense OP11 control")
    begin=stage.index("    for (uint32_t it = 0U; it < k2_iters; it++)")
    return (dense.source("r2")+"\nstatic int32_t g_k2_y[K2_MAX_NP];\n"+sqrt+"void initialize(uint32_t n_vars) {\n"+stage[:begin]+
            "}\nvoid advance(uint32_t n_vars) {\n"
            "    uint32_t Np=n_vars*(n_vars-1U)/2U, k2_iters=1;\n"+stage[begin:]+
            "}\nint32_t *state(unsigned y) { return y ? g_k2_y : g_k2_x; }\n")


# Sequential reference. Iterate the original generator through every position.
# 'keys' is supplied by the independent host formula, never by the candidate.
STREAM=r"""
#include <stdint.h>
unsigned extract(unsigned size,unsigned used,const uint32_t *keys,int32_t *x) {
    uint32_t s=0x13579bdfU, j=0;
    for (unsigned i=0;i<size;++i) {
        s=1664525U*s+1013904223U;
        if (j<used && keys[j]==i) x[j++]=(int32_t)((s>>20)&2047U)-1024;
    }
    return j;
}
"""


def build(stack,name):
    code=original() if name=="r2" else STREAM if name=="stream" else source(name)
    unit=stack.enter_context(MathUnit(code))
    if name=="r2":
        entry=(unit.function("setup",c.c_int,U32,U32,PTR),unit.function("initialize",None,U32),
               unit.function("advance",None,U32),unit.function("state",PTR,U32))
    elif name=="stream":
        entry=unit.function("extract",U32,U32,U32,PTR,PTR)
    else:
        entry=(unit.function("pp_size",c.c_int,U32,U32,PTR,U32,PTR,U32),
               unit.function("pp_plan",c.c_int,U32,U32,PTR,U32,PTR,U32,PTR,PTR,U32,PTR),
               unit.function("pp_step",c.c_int,PTR,PTR,PTR,PTR,U32,PTR))
    return entry,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def fixture(n,m,seed,kind):
    rng=np.random.default_rng(seed)
    if kind=="regular":
        require(n%3==0 and (3*m)%n==0,"Regular shape")
        rows=np.concatenate([rng.permutation(n).reshape(-1,3)+1 for _ in range(3*m//n)],axis=0)
    elif kind=="overlap":
        rows=np.tile([[1,2,3]],(m,1))
    elif kind=="random":
        rows=np.empty((m,3),dtype=np.int32)
        for i in range(m):
            rows[i]=rng.choice(n,size=3,replace=False)+1
    else:
        raise ValueError(kind)
    return (rows*rng.choice([-1,1],size=rows.shape)).astype("<i2",order="C")


class Guard:
    def __init__(self,size):
        self.size=size
        self.mem=(U8*(size+64))()
        self.addr=c.addressof(self.mem)+32
        c.memset(self.addr-32,0x4d,size+64)

    def verify(self):
        require(c.string_at(self.addr-32,32)==c.string_at(self.addr+self.size,32)==b"M"*32,"Guard")

    def sha(self):
        return digest(memoryview(self.mem).cast("B")[32:-32])


class Compact:
    def __init__(self,entry,n,rows,tape,capacity=None):
        self.entry=entry
        self.n=n
        self.m=len(rows)
        self.words=2*n+1+9*self.m
        self.lit=Guard(rows.nbytes)
        c.memmove(self.lit.addr,rows.ctypes.data,rows.nbytes)
        self.work=Guard(4*self.words)
        self.args=(n,self.m,self.lit.addr,rows.nbytes,self.work.addr,self.words)
        self.cap=entry[0](*self.args) if capacity is None else capacity
        require(0<=self.cap<=2400000 and len(tape)==16384,"Unadmitted plan")
        self.meta=(U32*3)()
        self.stats=(U32*3)()
        self.terms=Guard(12*self.cap)
        self.cells=Guard(12*self.cap)
        self.tape=Guard(16384)
        c.memmove(self.tape.addr,tape,16384)
        self.buffers=[self.lit,self.work,self.terms,self.cells,self.tape]

    def plan(self):
        return self.entry[1](*self.args,self.terms.addr,self.cells.addr,self.cap,self.meta)

    def step(self,i):
        return self.entry[2](self.terms.addr,self.cells.addr,self.meta,self.tape.addr,i,self.stats)

    def state(self):
        used,count,limit=self.meta
        require(count<=used<=limit==self.cap,"Shape")
        return np.ctypeslib.as_array((c.c_int32*(3*count)).from_address(self.cells.addr)).reshape(-1,3)

    def verify(self,rows,tape):
        for g in self.buffers:
            g.verify()
        require(c.string_at(self.tape.addr,16384)==tape and c.string_at(self.lit.addr,rows.nbytes)==rows.tobytes(),
                "Tape or input divergence")

    def costs(self):
        return dict(input=self.lit.size,pivot=self.work.size,terms=self.terms.size,cells=self.cells.size,
                    tape=self.tape.size,meta=24,guards=64*len(self.buffers))


def array(ptr,n):
    return np.ctypeslib.as_array((c.c_int32*(n*(n-1)//2)).from_address(ptr))


class Original:
    def __init__(self,entry,n,rows):
        require(n<=520 and len(rows)<=3200,"r2 dimensions")
        self.entry=entry
        self.n=n
        self.m=len(rows)
        self.packed=np.concatenate([(np.abs(rows)-1).ravel(),np.sign(rows).prod(axis=1)]).astype("<i2")
        self.x,self.y=(array(entry[3](i),n) for i in (0,1))

    def plan(self):
        require(self.entry[0](self.n,self.m,self.packed.ctypes.data)==1,"Dense setup")
        self.entry[1](self.n)

    def step(self):
        self.entry[2](self.n)


def independent(n,rows):
    """Vectorized pivot grouping, independent rank formula and unordered edge lists."""
    v=np.abs(rows).astype(np.int64)-1
    signs=np.sign(rows).prod(axis=1)
    pivot=v.T.ravel()
    left=v[:,[2,0,1]].T.ravel()
    right=v[:,[1,2,0]].T.ravel()
    order=np.argsort(pivot,kind="stable")
    a,b,c_,sg=(x[order] for x in (pivot,left,right,np.tile(signs,3)))
    degrees=np.bincount(a,minlength=n)
    weights=np.maximum(1,512//(degrees+4))
    dims=n*(n-1)//2

    def rank(i,j):
        lo,hi=np.minimum(i,j),np.maximum(i,j)
        return dims-(n-lo)*(n-lo-1)//2+(hi-lo-1)

    first,second,coef=[np.empty(0,dtype=np.int64)],[np.empty(0,dtype=np.int64)],[np.empty(0,dtype=np.int64)]
    for d in range(1,int(degrees.max())):
        # Group by the distance between two rows in a stable pivot order.
        ok=(a[:-d]==a[d:]) & (b[:-d]!=b[d:]) & (b[:-d]!=c_[d:]) & (c_[:-d]!=b[d:]) & (c_[:-d]!=c_[d:])
        u,r,s,t=b[:-d][ok],c_[:-d][ok],b[d:][ok],c_[d:][ok]
        w=weights[a[:-d][ok]]*sg[:-d][ok]*sg[d:][ok]
        first.extend((rank(u,r),rank(u,s),rank(u,t)))
        second.extend((rank(s,t),rank(r,t),rank(r,s)))
        coef.extend((w,w,w))
    p,q,w=map(np.concatenate,(first,second,coef))
    keys=np.union1d(p,q).astype("<u4")
    return keys,np.searchsorted(keys,p),np.searchsorted(keys,q),w


class Oracle:
    def __init__(self,stream,n,rows):
        self.size=n*(n-1)//2
        self.keys,self.p,self.q,self.w=independent(n,rows)
        self.x=np.empty(len(self.keys),dtype="<i4")
        require(stream(self.size,len(self.keys),self.keys.ctypes.data,self.x.ctypes.data)==len(self.keys),
                "Unreachable key")
        self.y=np.zeros_like(self.x)
        self.largest=0

    def step(self):
        x=self.x
        y=np.zeros(len(x),dtype=np.int64)
        np.add.at(y,self.p,(self.w*x[self.q])//32)
        np.add.at(y,self.q,(self.w*x[self.p])//32)
        bound=int(np.max(np.abs(y),initial=0))
        require(bound<2**31 and len(y)*bound*bound<2**64,"Independent norm range")
        total=int(np.sum(y*y,dtype=np.uint64))
        norm=max(1,math.isqrt(total))
        shift=max(0,norm.bit_length()-16)
        inv=(65536*1024)//(norm>>shift)
        self.y=y.astype("<i4")
        self.x=((y//(1<<shift)*inv)//1024).astype("<i4")
        self.largest=max(self.largest,bound)
        return total,int(np.count_nonzero(y))

    def check(self,mat,original=None,initial=False):
        require(np.array_equal(mat[:,0],self.keys) and np.array_equal(mat[:,1],self.x)
                and np.array_equal(mat[:,2],self.y),"Independent formula")
        if original is not None:
            require(np.array_equal(original.x[self.keys],self.x),"Original normalized state")
            if not initial:
                require(np.array_equal(original.y[self.keys],self.y) and
                        np.count_nonzero(original.x)==np.count_nonzero(self.x) and
                        np.count_nonzero(original.y)==np.count_nonzero(self.y),"Structural zeros")
        return digest(mat.tobytes())

    def allocated(self):
        return sum(v.nbytes for v in (self.keys,self.p,self.q,self.w,self.x,self.y))
